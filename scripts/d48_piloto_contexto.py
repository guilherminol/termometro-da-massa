# -*- coding: utf-8 -*-
"""PILOTO D-48 — contexto de partida no professor (hipóteses do dono):
placar APENAS em comentário pós-jogo (pré-jogo não sabia o placar — sem
vazamento temporal), autores dos gols e posição do jogador como contexto
para interpretar ironia/deboche.

Ablação LIMPA contra o piloto zero-shot (κ 0.6202 / macro-F1 0.7403 na régua
gold v1 — logs/audit/kappa-piloto-z-ai-glm-5.3-flash@zero-shot.json): MESMO
modelo (z-ai/glm-5.3-flash), MESMA instrução mínima + UMA frase sobre ironia
via contexto + bloco de contexto na entrada. Nada mais muda (D-35: mudanças
de instrução reprovaram 2x sem gate).

Fontes de contexto:
  - configs/matches.yaml (kickoff, adversário, casa/fora, resultado, placar)
  - configs/gols.yaml   (autores dos gols — worldfootball.net, 2026-11-25)
  - configs/jogadores.yaml (posição — worldfootball.net, 2026-11-25)
  - created_at do comentário (data/interim/comments_*.parquet) vs kickoff
    +2h20 → pós-jogo ganha placar/gols; pré-jogo NÃO ganha placar.

Saídas (anti-clobber, nunca tocam silver/pilotos congelados):
  - data/gold/silver/silver_pilot-z-ai-glm-5.3-flash@zero-shot+contexto.parquet
  - logs/audit/kappa-piloto-z-ai-glm-5.3-flash@zero-shot+contexto.json
  - logs/cost/annotator-runs-glm-flash.jsonl

Execução: uv run python scripts/d48_piloto_contexto.py
"""

import glob
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from termometro.annotate.client import build_client  # noqa: E402
from termometro.annotate.kappa import kappa_global, kappa_por_classe  # noqa: E402
from termometro.annotate.prompt import _spans_normais  # noqa: E402
from termometro.config import get_paths, get_settings  # noqa: E402

MODEL_ID = "z-ai/glm-5.3-flash"
PROMPT_VERSION = "zero-shot+contexto"
CAP_USD = 0.50
PRECO_IN = 0.00000015
PRECO_OUT = 0.0000005
LABELS = ("positivo", "neutro", "negativo")
MAX_WORKERS = 6
FIM_JOGO = timedelta(hours=2, minutes=20)  # kickoff + 90min + acréscimos + intervalo

INSTRUCAO = (
    "Você classifica o sentimento expressado TOWARD a entidade marcada entre "
    "[ENT] e [/ENT] em comentários de torcida de futebol. Responda com UMA "
    "palavra: positivo (elogio/defesa da entidade marcada), negativo (crítica/"
    "ataque à entidade marcada) ou neutro (menção sem juízo claro sobre ela). "
    "Considere a frase inteira e o CONTEXTO DA PARTIDA fornecido. Use o "
    "contexto para interpretar ironia e deboche pelo significado PRETENDIDO "
    "(ex.: 'obrigado' sarcástico pós-derrota = negativo; kkk/🤡 = deboche → "
    "negativo). Quem marcou gol tende a receber elogio genuíno; julgue apenas "
    "o que é dito SOBRE a entidade marcada."
)

POSICAO_PT = {"goleiro": "goleiro", "defesa": "defesa (zagueiro/lateral)",
              "meio": "meio-campo", "ataque": "atacante"}

paths = get_paths()
LEDGER = paths.root / "logs" / "cost" / "annotator-runs-glm-flash.jsonl"
SAIDA = paths.data_gold / "silver" / f"silver_pilot-{MODEL_ID.replace('/', '-')}@{PROMPT_VERSION}.parquet"
RELATORIO = paths.root / "logs" / "audit" / f"kappa-piloto-{MODEL_ID.replace('/', '-')}@{PROMPT_VERSION}.json"
BASELINE = paths.root / "logs" / "audit" / f"kappa-piloto-{MODEL_ID.replace('/', '-')}@zero-shot.json"

lock = threading.Lock()


def _custo(usage):
    if usage.get("cost") is not None:
        return float(usage["cost"])
    return (usage.get("input_tokens") or 0) * PRECO_IN + (usage.get("output_tokens") or 0) * PRECO_OUT


def _chamar_1(client, state):
    ultimo = None
    for tentativa in range(6):
        try:
            resp = client.chat.completions.create(
                model=MODEL_ID,
                temperature=0,
                max_tokens=3000,  # modelo de raciocinio — pensamento + resposta (fix do piloto silver)
                messages=[
                    {"role": "system", "content": INSTRUCAO},
                    {"role": "user", "content": state},
                ],
                extra_body={"provider": {"require_parameters": True, "data_collection": "deny"}},
            )
            usage = getattr(resp, "usage", None)
            u = {"input_tokens": getattr(usage, "prompt_tokens", None),
                 "output_tokens": getattr(usage, "completion_tokens", None),
                 "cost": getattr(usage, "cost", None)}
            custo = _custo(u)
            texto = (resp.choices[0].message.content or "").strip().upper()
            ultimo = texto
            # ÚLTIMA ocorrência de um dos rótulos — o raciocínio pode citar as
            # classes antes de decidir (mesmo parsing do silver GLM)
            achados = [(texto.rfind(p.upper()), p) for p in LABELS]
            achados = [(i, p) for i, p in achados if i >= 0]
            if achados:
                return max(achados)[1], u, custo
            return None, u, custo
        except Exception as e:  # noqa: BLE001
            ultimo = str(e)
            time.sleep(min(5 * (2 ** tentativa), 40))
    print(f"falhou: {ultimo[:120]}", flush=True)
    return None, None, 0.0


def _marcar_spans(texto, spans):
    marcado = texto
    for start, end in sorted(spans, reverse=True):
        marcado = marcado[:start] + "[ENT]" + marcado[start:end] + "[/ENT]" + marcado[end:]
    return marcado[:260]


def _carregar_contexto():
    """(metas por match_id, gols por match_id, posição por slug, criado_em por comment_id)"""
    ms = yaml.safe_load((paths.root / "configs" / "matches.yaml").read_text(encoding="utf-8"))["matches"]
    metas = {m["match_id"]: m for m in ms}
    gols = yaml.safe_load((paths.root / "configs" / "gols.yaml").read_text(encoding="utf-8"))["partidas"]
    jog = yaml.safe_load((paths.root / "configs" / "jogadores.yaml").read_text(encoding="utf-8"))["jogadores"]

    def _parse(s):
        try:
            return pd.to_datetime(s, utc=True)
        except Exception:
            return pd.NaT

    criado_em = {}
    for f in glob.glob(str(paths.data_interim / "comments_*.parquet")):
        df = pd.read_parquet(f, columns=["comment_id", "created_at"])
        for cid, dt in zip(df.comment_id, df.created_at.map(_parse)):
            criado_em[str(cid)] = dt
    return metas, gols, jog, criado_em


def _bloco_contexto(row, metas, gols, jog, criado_em):
    m = metas.get(row.match_id, {})
    linhas = []
    competicao = m.get("competition", "?")
    adversario = m.get("opponent", "?")
    local = "em casa" if m.get("venue") == "casa" else "fora de casa"
    kickoff = pd.to_datetime(m.get("kickoff_local"), utc=True) if m.get("kickoff_local") else pd.NaT
    criado = criado_em.get(str(row.comment_id))
    pos_jogo = bool(pd.notna(criado) and pd.notna(kickoff) and criado > kickoff + FIM_JOGO)

    linhas.append(f"Partida: {competicao}, Galo {local} vs {adversario}")
    if pos_jogo:
        resultado = m.get("result", "?")
        placar = m.get("score", "?").replace("x", ":")
        linhas.append(f"Resultado final: {resultado} ({placar}) — comentário escrito DEPOIS do jogo")
        gs = gols.get(row.match_id, [])
        if gs:
            galo = "; ".join(f"{g['autor']} {g['minuto']}'" +
                             (" (gol contra)" if g.get("contra") else (" (pênalti)" if g.get("pen") else ""))
                             for g in gs if g["time"] == "atletico")
            rival = "; ".join(f"{g['autor']} {g['minuto']}'" +
                              (" (gol contra)" if g.get("contra") else (" (pênalti)" if g.get("pen") else ""))
                              for g in gs if g["time"] == "adversario")
            if galo:
                linhas.append(f"Gols do Galo: {galo}")
            if rival:
                linhas.append(f"Gols do {adversario}: {rival}")
    else:
        linhas.append("Comentário escrito ANTES do jogo — resultado ainda desconhecido; NÃO use placar para julgar")

    info = jog.get(row.player_slug, {})
    if info.get("posicao"):
        linhas.append(f"Entidade: {row.player_slug} — posição: {POSICAO_PT[info['posicao']]}")
    elif info.get("categoria") == "tecnico":
        linhas.append(f"Entidade: {row.player_slug} — posição: técnico do Galo")
    else:
        linhas.append(f"Entidade: {row.player_slug}")
    return "\n".join(linhas)


def main() -> int:
    settings = get_settings()
    client = build_client(settings)
    gold = pd.read_parquet(paths.data_gold / "gold_set.parquet")
    gold_v2 = pd.read_parquet(paths.data_gold / "gold_set_v2.parquet")
    metas, gols, jog, criado_em = _carregar_contexto()

    registros: list[dict] = []
    ja = set()
    if SAIDA.exists():
        registros = [r for r in pd.read_parquet(SAIDA).to_dict("records") if r.get("label") in LABELS]
        ja = {r["mention_id"] for r in registros}
        print(f"resume: {len(ja)} já julgados (rows com label None são re-julgadas)")

    pend = [r for r in gold.itertuples(index=False) if r.mention_id not in ja]
    print(f"gold: {len(gold)} | pendentes: {len(pend)}")

    custo_total = 0.0
    falhas: list[dict] = []
    inicio = time.time()

    def _registrar(row, label, usage, custo):
        nonlocal custo_total
        with lock:
            registros.append({
                "mention_id": row.mention_id, "match_id": row.match_id,
                "source": row.source, "model_id": MODEL_ID,
                "prompt_version": PROMPT_VERSION, "label": label,
                "confidence": None, "justificativa": "",
                "custo_usd": round(custo, 8),
                "ts": datetime.now(timezone.utc).isoformat(), "truncado": False,
            })
            custo_total += custo
            LEDGER.parent.mkdir(parents=True, exist_ok=True)
            with open(LEDGER, "a", encoding="utf-8") as f:
                f.write(json.dumps({"mention_id": row.mention_id, "model_id": MODEL_ID,
                                    "prompt_version": PROMPT_VERSION,
                                    "custo_usd": round(custo, 8), "ts": registros[-1]["ts"]}) + "\n")
            if custo_total > CAP_USD:
                raise ValueError(f"cap US$ {CAP_USD} estourado: {custo_total:.4f}")

    if pend:
        r0 = pend[0]
        ctx0 = _bloco_contexto(r0, metas, gols, jog, criado_em)
        marcado0 = _marcar_spans(str(r0.text_original or ""), _spans_normais(r0.spans))
        print("probe state:\n" + ctx0 + "\nComentário: " + marcado0[:120], flush=True)
        label0, u0, c0 = _chamar_1(client, ctx0 + "\nComentário: " + marcado0)
        _registrar(r0, label0, u0, c0)
        print(f"probe: {label0} | custo {c0:.6f}", flush=True)
        pend = pend[1:]

        def _work(row):
            ctx = _bloco_contexto(row, metas, gols, jog, criado_em)
            marcado = _marcar_spans(str(row.text_original or ""), _spans_normais(row.spans))
            return _chamar_1(client, ctx + "\nComentário: " + marcado)

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {ex.submit(_work, row): row for row in pend}
            for i, fut in enumerate(as_completed(futs), start=1):
                row = futs[fut]
                try:
                    label, u, c = fut.result()
                    if label is None:
                        falhas.append({"mention_id": row.mention_id, "erro": "label não reconhecido"})
                        continue
                    _registrar(row, label, u, c)
                except Exception as e:  # noqa: BLE001
                    falhas.append({"mention_id": row.mention_id, "erro": type(e).__name__ + ": " + str(e)[:200]})
                if i % 100 == 0:
                    print(f"[{i}/{len(pend)}] US$ {custo_total:.4f} | falhas {len(falhas)}", flush=True)

    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    part = SAIDA.with_suffix(".parquet.part")
    pd.DataFrame(registros).to_parquet(part, index=False)
    import os
    os.replace(part, SAIDA)

    df = pd.read_parquet(SAIDA)
    com_classe = df[df.label.isin(LABELS)].merge(
        gold[["mention_id", "label", "dificil"]], on="mention_id", suffixes=("", "_gold"))
    y_g, y_p = com_classe.label_gold.tolist(), com_classe.label.tolist()
    from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
    f1s = precision_recall_fscore_support(y_g, y_p, labels=list(LABELS), zero_division=0)
    fatia = com_classe[com_classe.dificil == True]  # noqa: E712 — flag D-31
    f1_fatia = float(f1_score(fatia.label_gold, fatia.label, labels=list(LABELS), average="macro", zero_division=0)) if len(fatia) else None

    # régua gold v2 (o juiz atual) para comparar com a tabela v4/v5b/v5c
    cc2 = df[df.label.isin(LABELS)].merge(
        gold_v2[gold_v2.label_v2.isin(LABELS)][["mention_id", "label_v2"]], on="mention_id")
    f1_v2 = float(f1_score(cc2.label_v2, cc2.label, labels=list(LABELS), average="macro", zero_division=0)) if len(cc2) else None

    baseline = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    rel = {
        "piloto": f"{MODEL_ID}@{PROMPT_VERSION}",
        "data": datetime.now(timezone.utc).isoformat(),
        "n_com_classe": len(com_classe),
        "kappa_global": kappa_global(y_g, y_p),
        "kappa_por_classe": kappa_por_classe(y_g, y_p),
        "macro_f1_v1": float(f1_score(y_g, y_p, labels=list(LABELS), average="macro", zero_division=0)),
        "f1_por_classe_v1": {l: float(f) for l, f in zip(LABELS, f1s[2])},
        "macro_f1_fatia_dificil_v1": f1_fatia,
        "n_fatia_dificil": int(len(fatia)),
        "macro_f1_v2": f1_v2,
        "matriz_v1": confusion_matrix(y_g, y_p, labels=list(LABELS)).tolist(),
        "baseline_zero_shot": {k: baseline.get(k) for k in ("macro_f1", "kappa_global", "f1_por_classe", "macro_f1_fatia_dificil_v1")},
        "delta_macro_f1_v1_vs_baseline": (float(f1_score(y_g, y_p, labels=list(LABELS), average="macro", zero_division=0)) - baseline["macro_f1"]) if baseline.get("macro_f1") else None,
        "custo_total_usd": round(custo_total, 6),
        "falhas": len(falhas),
        "detalhes_falhas": falhas[:10],
        "duracao_min": round((time.time() - inicio) / 60, 1),
        "ablação": "instrução mínima idêntica ao zero-shot + 1 frase ironia-via-contexto + bloco de contexto (placar só pós-jogo, gols, posição)",
    }
    RELATORIO.parent.mkdir(parents=True, exist_ok=True)
    part_r = RELATORIO.with_suffix(".json.part")
    part_r.write_text(json.dumps(rel, ensure_ascii=False, indent=1), encoding="utf-8")
    import os
    os.replace(part_r, RELATORIO)
    print(json.dumps(rel, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
