# -*- coding: utf-8 -*-
"""REESCRITA por sujeito via GLM flash (experimento v4 — hipótese do dono:
treinar em frases de sujeito único elimina o contágio de contexto negativo).

Para cada comentário MISTO (≥2 menções com classe de jogadores distintos),
o GLM flash recebe o comentário + a lista de sujeitos e devolve UMA FRASE
por sujeito — apenas o que é dito sobre ELE. A frase vira o texto de treino/
inferência daquela menção (marca [ENT] inserida no nome do jogador).

Falha na reescrita → fallback seguro: frase = comentário original marcado
(degrada para o comportamento v3, nunca perde a menção).

--todos: reescreve TODOS os comentários com classe (não só os mistos) e é
RETOMÁVEL — comentários já presentes nos parquets não são re-cobrados; na
retomada o arquivo final = linhas existentes + novas. Falha TOTAL de um
comentário (rate limit/JSON após 4 tentativas) também grava o fallback,
garantindo cobertura 100% do alvo.

Saídas:
  - data/processed/reescritas-treino.parquet (pool de treino)
  - data/processed/reescritas-gold.parquet   (gold — só para inferência v4)
Colunas: mention_id, comment_id, player_slug, frase, match_id, origem

Execução: uv run python scripts/d44_reescrita_glm.py
"""

import glob
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from termometro.annotate.client import build_client  # noqa: E402
from termometro.annotate.prompt import _spans_normais  # noqa: E402
from termometro.annotate.silver import HELD_OUT_MATCH_IDS  # noqa: E402
from termometro.config import get_paths, get_settings  # noqa: E402

MODEL_ID = "z-ai/glm-5.3-flash"
MAX_WORKERS = 6
CAP_USD = 0.50
PRECO_IN = 0.00000015
PRECO_OUT = 0.0000005

INSTRUCAO = (
    "Você reescreve comentários de torcida de futebol. O comentário fala de "
    "vários jogadores. Para CADA jogador da lista, escreva UMA frase curta "
    "capture APENAS o que o comentário diz sobre ELE (elogio, crítica ou "
    "fato), sem misturar com os outros. Mantenha as palavras do torcedor "
    "sempre que possível (gíria e ofensa incluídas). Responda APENAS com JSON: "
    '{"reescritas": [{"slug": "<slug>", "frase": "<frase marcando o jogador '
    'como [ENT]nome[/ENT]"}]}. Uma frase por slug da lista, sem texto fora do JSON.'
)

paths = get_paths()
LEDGER = paths.root / "logs" / "cost" / "annotator-runs-glm-flash.jsonl"
SAIDA_TREINO = paths.data_processed / "reescritas-treino.parquet"
SAIDA_GOLD = paths.data_processed / "reescritas-gold.parquet"
lock = threading.Lock()


def _custo(usage):
    if usage.get("cost") is not None:
        return float(usage["cost"])
    return (usage.get("input_tokens") or 0) * PRECO_IN + (usage.get("output_tokens") or 0) * PRECO_OUT


def _marcar(texto, spans, slug_names):
    marcado = texto
    for start, end in sorted(spans, reverse=True):
        frag = marcado[start:end]
        alvo = next((n for n in slug_names if n.lower() in frag.lower()), None)
        marcado = marcado[:start] + "[ENT]" + frag + "[/ENT]" + marcado[end:]
    return marcado[:400]


def _extrair_json(texto):
    ini = texto.find("{")
    fim = texto.rfind("}")
    if ini < 0 or fim <= ini:
        return None
    try:
        return json.loads(texto[ini:fim + 1])
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    settings = get_settings()
    client = build_client(settings)

    silver = pd.read_parquet(paths.data_gold / "silver" / "silver_labels-glm-flash@zero-shot.parquet")
    men = pd.concat(
        [pd.read_parquet(f, columns=["mention_id", "comment_id", "player_slug", "spans", "text_original"])
         for f in glob.glob(str(paths.data_interim / "mentions_*.parquet"))]
    ).drop_duplicates("mention_id")
    treino = silver[~silver.match_id.isin(HELD_OUT_MATCH_IDS) & silver.label.isin(
        ["positivo", "neutro", "negativo"])].merge(men, on="mention_id", how="inner")

    gold = pd.read_parquet(paths.data_gold / "gold_set.parquet")
    gold = gold[gold.label.isin(["positivo", "neutro", "negativo"])]

    TODOS = "--todos" in sys.argv
    if TODOS:
        # reescreve TODOS os comentarios com classe (uniformiza o formato treino/inferencia)
        alvo_treino = treino
        alvo_gold = gold
        print("modo --todos: reescrevendo TODOS os comentarios com classe")
    else:
        def _mixed_ids(df):
            g = df.groupby("comment_id").player_slug.nunique()
            return set(g[g >= 2].index)
        alvo_treino = treino[treino.comment_id.isin(_mixed_ids(treino))]
        alvo_gold = gold[gold.comment_id.isin(_mixed_ids(gold))]
    print(f"treino: {len(alvo_treino)} menções em {alvo_treino.comment_id.nunique()} mistos | "
          f"gold: {len(alvo_gold)} menções em {alvo_gold.comment_id.nunique()} mistos")

    # agrupa por comentário (treino + gold juntos — um call por comentário)
    grupos: dict[str, list] = {}
    for df_part, origem in ((alvo_treino, "treino"), (alvo_gold, "gold")):
        for cid, grp in df_part.groupby("comment_id"):
            grupos[cid] = {"origem": origem, "menções": grp}

    # retomada (--todos re-executável): comentários já presentes nos parquets
    # não são re-cobrados; arquivo final = existentes + novos (o save
    # periódico escreve o conjunto inteiro, existentes incluídos)
    existentes: list[dict] = []
    feitas: set[str] = set()
    for saida in (SAIDA_TREINO, SAIDA_GOLD):
        if saida.exists():
            df_ex = pd.read_parquet(saida)
            existentes.extend(df_ex.to_dict("records"))
            feitas.update(df_ex.comment_id.astype(str).unique().tolist())
    pendentes = {cid: info for cid, info in grupos.items() if str(cid) not in feitas}
    print(f"retomada: {len(feitas)} comentários já prontos | faltam {len(pendentes)} comentários "
          f"({sum(len(i['menções']) for i in pendentes.values())} menções)")

    custo_total = 0.0
    saidas: list[dict] = list(existentes)  # semeado: saves gravam existentes + novas
    falhas = 0
    inicio = time.time()

    def _fallback_linhas(cid: str, info: dict) -> list[dict]:
        """Comentário original marcado — garante que a menção nunca se perde."""
        linhas = []
        for r in info["menções"].itertuples(index=False):
            m2 = str(r.text_original or "")
            for s0, s1 in sorted(_spans_normais(r.spans), reverse=True):
                m2 = m2[:s0] + "[ENT]" + m2[s0:s1] + "[/ENT]" + m2[s1:]
            linhas.append({"mention_id": r.mention_id, "comment_id": cid,
                           "player_slug": r.player_slug, "frase": m2[:400],
                           "match_id": r.match_id, "origem": info["origem"],
                           "reescrito": False})
        return linhas

    def _processar(cid: str, info: dict):
        nonlocal custo_total, falhas
        grp = info["menções"]
        texto0 = str(grp.iloc[0].text_original or "")
        spans0 = _spans_normais(grp.iloc[0].spans) if len(grp) else []
        marcado = texto0
        for start, end in sorted(spans0, reverse=True):
            marcado = marcado[:start] + "[ENT]" + marcado[start:end] + "[/ENT]" + marcado[end:]
        marcado = marcado[:500]
        slugs = grp.player_slug.unique().tolist()
        state = (
            f"Comentário: {marcado}\n\nJogadores citados (um JSON por cada): "
            + ", ".join(slugs)
        )
        ultimo = None
        for tentativa in range(4):
            try:
                resp = client.chat.completions.create(
                    model=MODEL_ID, temperature=0, max_tokens=1500,
                    messages=[{"role": "system", "content": INSTRUCAO},
                              {"role": "user", "content": state}],
                    extra_body={"provider": {"require_parameters": True, "data_collection": "deny"}},
                )
                usage = getattr(resp, "usage", None)
                u = {"input_tokens": getattr(usage, "prompt_tokens", None),
                     "output_tokens": getattr(usage, "completion_tokens", None),
                     "cost": getattr(usage, "cost", None)}
                custo = _custo(u)
                dados = _extrair_json(resp.choices[0].message.content or "")
                pares = {}
                if dados and "reescritas" in dados:
                    for item in dados["reescritas"]:
                        sl = str(item.get("slug", "")).strip().lower()
                        fr = str(item.get("frase", "")).strip()
                        if sl and fr:
                            pares[sl] = fr
                with lock:
                    custo_total += custo
                    LEDGER.parent.mkdir(parents=True, exist_ok=True)
                    with open(LEDGER, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"comment_id": cid, "model_id": MODEL_ID,
                                            "origem": info["origem"], "custo_usd": round(custo, 8),
                                            "ts": datetime.now(timezone.utc).isoformat()}) + "\n")
                    if custo_total > CAP_USD:
                        raise ValueError(f"cap estourado: {custo_total:.4f}")
                saidas_linhas = []
                for r in grp.itertuples(index=False):
                    slug_l = r.player_slug.lower()
                    frase = pares.get(slug_l)
                    if frase and r.player_slug.split("-")[0].lower() in frase.lower():
                        marca = f"[ENT]{r.player_slug}[/ENT]"
                        frase_m = frase
                        if r.player_slug.lower() not in frase.lower():
                            frase_m = frase.replace("[ENT]", "").replace("[/ENT]", "")
                            import re
                            frase_m = re.sub(
                                r"\b" + r.player_slug.split("-")[0].lower() + r"\b",
                                marca, frase_m, count=1, flags=re.IGNORECASE)
                        else:
                            # normaliza a marca para o slug canônico
                            import re
                            frase_m = re.sub(
                                r"\[ENT\][^\[]*[/ENT\]]",
                                marca, frase, count=1, flags=re.IGNORECASE)
                        saidas_linhas.append({
                            "mention_id": r.mention_id, "comment_id": cid,
                            "player_slug": r.player_slug, "frase": frase_m,
                            "match_id": r.match_id, "origem": info["origem"],
                            "reescrito": True,
                        })
                    else:
                        # fallback: comentário original marcado
                        m2 = str(r.text_original or "")
                        for s0, s1 in sorted(_spans_normais(r.spans), reverse=True):
                            m2 = m2[:s0] + "[ENT]" + m2[s0:s1] + "[/ENT]" + m2[s1:]
                        saidas_linhas.append({
                            "mention_id": r.mention_id, "comment_id": cid,
                            "player_slug": r.player_slug, "frase": m2[:400],
                            "match_id": r.match_id, "origem": info["origem"],
                            "reescrito": False,
                        })
                with lock:
                    saidas.extend(saidas_linhas)
                return
            except Exception as e:  # noqa: BLE001
                if "cap estourado" in str(e):
                    raise
                if type(e).__name__ != "RateLimitError":
                    # erro de conteúdo/JSON: sai do loop e cai no fallback abaixo
                    break
                ultimo = e
                if tentativa < 3:
                    time.sleep(min(10 * (2**tentativa), 60))
        # falha total (rate limit esgotado ou JSON inválido): fallback garante
        # que a menção entra no arquivo com o texto original
        with lock:
            falhas += 1
            saidas.extend(_fallback_linhas(cid, info))

    cids = list(pendentes.items())
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_processar, cid, info): cid for cid, info in cids}
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                falhas += 1
                print(f"ERRO {futs[fut]}: {str(e)[:120]}", flush=True)
            if done % 40 == 0:
                print(f"[{done}/{len(cids)}] US$ {custo_total:.4f} | falhas {falhas} "
                      f"| reescritas {len(saidas)}", flush=True)
                with lock:
                    for saida, origem in ((SAIDA_TREINO, "treino"), (SAIDA_GOLD, "gold")):
                        parte = [r for r in saidas if r["origem"] == origem]
                        if parte:
                            part = saida.with_suffix(".parquet.part")
                            pd.DataFrame(parte).to_parquet(part, index=False)
                            import os
                            os.replace(part, saida)

    with lock:
        for saida, origem in ((SAIDA_TREINO, "treino"), (SAIDA_GOLD, "gold")):
            parte = [r for r in saidas if r["origem"] == origem]
            if parte:
                part = saida.with_suffix(".parquet.part")
                pd.DataFrame(parte).to_parquet(part, index=False)
                import os
                os.replace(part, saida)

    print(json.dumps({
        "comentarios_reescritos": len(cids) - falhas,
        "falhas_com_fallback": falhas,
        "menções_reescritas": sum(1 for r in saidas if r["reescrito"]),
        "menções_fallback": sum(1 for r in saidas if not r["reescrito"]),
        "custo_total_usd": round(custo_total, 6),
        "duracao_min": round((time.time() - inicio) / 60, 1),
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
