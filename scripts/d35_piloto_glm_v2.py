# -*- coding: utf-8 -*-
"""PILOTO D-35 v2: z-ai/glm-5.3-flash com PROMPT v2 (diretrizes destiladas dos
desacordos medidos entre o dono e os modelos — análise 2026-11-18):

  REGRA 1: crítica de ESCALAÇÃO/CONVOCAÇÃO = NEUTRO para os jogadores citados
           (a crítica é ao técnico; mesmo com palavrão). Julgamento de
           CAPACIDADE/ATUAÇÃO ("foi horrível", "joga demais") = sentimento.
  REGRA 2: SUBSTITUIÇÃO EM JOGO — reclamação da ENTRADA = negativo para quem
           entrou; reclamação da SAÍDA de quem vinha bem = positivo para quem
           saiu (D-38).
  REGRA 3: IRONIA exige sinal claro (kkk, 🤡, "brincadeira", contradição);
           sem sinal, julgar o conteúdo literal.
  REGRA 4: o sentimento é sobre A ENTIDADE MARCADA — ignorar o que dizem dos
           outros citados (anti-contágio).

Gate D-35: kappa por classe >= 0.75 contra o gold v2 (proveniência mista p1/p3).

Execução: uv run python scripts/d35_piloto_glm_v2.py
Saídas anti-clobber:
  - data/gold/silver/silver_pilot-z-ai-glm-5.3-flash@v2.parquet
  - logs/cost/annotator-runs-glm-flash.jsonl (mesmo ledger)
  - logs/audit/kappa-piloto-z-ai-glm-5.3-flash@v2-vs-gold-v2.json
"""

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
from termometro.annotate.kappa import kappa_global, kappa_por_classe  # noqa: E402
from termometro.annotate.prompt import _spans_normais  # noqa: E402
from termometro.config import get_paths, get_settings  # noqa: E402

MODEL_ID = "z-ai/glm-5.3-flash"
PROMPT_VERSION = "v2"
CAP_USD = 0.50
PRECO_IN = 0.00000015
PRECO_OUT = 0.0000005
LABELS = ("positivo", "neutro", "negativo")
MAX_WORKERS = 6

INSTRUCAO_V2 = (
    "Você classifica o sentimento expressado SOBRE a entidade marcada entre "
    "[ENT] e [/ENT] em comentários de torcida de futebol. Responda com UMA "
    "palavra: positivo, negativo ou neutro.\n\n"
    "SIGNIFICADO:\n"
    "- positivo: elogio, defesa ou desejo de que a entidade marcada jogue/volte.\n"
    "- negativo: crítica à CAPACIDADE ou ATUAÇÃO da entidade marcada (ex.: "
    '"jogou mal", "lixo", "não sabe jogar", erro que custou gol).\n'
    "- neutro: menção sem juízo sobre a capacidade/atuação da entidade marcada.\n\n"
    "REGRAS OBRIGATÓRIAS:\n"
    "1. CRÍTICA DE ESCALAÇÃO/CONVOCAÇÃO: se a reclamação é sobre QUEM FOI "
    "ESCALADO ou CONVOCADO (a escolha do técnico), o rótulo é NEUTRO para os "
    "jogadores citados — mesmo com palavrão e maiúsculas. Ex.: 'escalou o X, "
    "que burrice' = NEUTRO para X.\n"
    "2. CAPACIDADE/ATUAÇÃO: julgamento de como o jogador joga ou jogou ('foi "
    "horrível', 'joga demais', 'melhor que o Y', 'não marca nada') = positivo "
    "ou negativo.\n"
    "3. SUBSTITUIÇÃO EM JOGO: reclamar da ENTRADA de alguém = negativo para "
    "quem entrou; reclamar da SAÍDA de quem vinha jogando bem = positivo para "
    "quem saiu.\n"
    "4. IRONIA exige sinal claro (kkk, 🤡, 'brincadeira', contradição "
    "explícita). Sem sinal forte, julgue o conteúdo literal.\n"
    "5. O sentimento é sobre A ENTIDADE MARCADA — ignore o que o comentário "
    "diz sobre outros jogadores citados na mesma frase (cada um tem "
    "julgamento próprio)."
)

paths = get_paths()
LEDGER = paths.root / "logs" / "cost" / "annotator-runs-glm-flash.jsonl"
SAIDA = paths.data_gold / "silver" / f"silver_pilot-{MODEL_ID.replace('/', '-')}@v2.parquet"
RELATORIO = paths.root / "logs" / "audit" / f"kappa-piloto-{MODEL_ID.replace('/', '-')}@v2-vs-gold-v2.json"
lock = threading.Lock()


def _custo(usage):
    if usage.get("cost") is not None:
        return float(usage["cost"])
    return (usage.get("input_tokens") or 0) * PRECO_IN + (usage.get("output_tokens") or 0) * PRECO_OUT


def _chamar_1(client, state):
    ultimo = None
    for tentativa in range(5):
        try:
            resp = client.chat.completions.create(
                model=MODEL_ID,
                temperature=0,
                max_tokens=3000,
                messages=[
                    {"role": "system", "content": INSTRUCAO_V2},
                    {"role": "user", "content": state},
                ],
                extra_body={"provider": {"require_parameters": True, "data_collection": "deny"}},
            )
            texto = (resp.choices[0].message.content or "").strip().lower()
            pos = [(texto.rfind(l), l) for l in LABELS if l in texto]
            label = max(pos)[1] if pos else None
            usage = getattr(resp, "usage", None)
            u = {
                "input_tokens": getattr(usage, "prompt_tokens", None),
                "output_tokens": getattr(usage, "completion_tokens", None),
                "cost": getattr(usage, "cost", None),
            }
            return label, u, _custo(u)
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ != "RateLimitError":
                raise
            ultimo = e
            if tentativa < 4:
                time.sleep(min(15 * (2**tentativa), 120))
    raise ultimo  # type: ignore[misc]


def _montar_state(row):
    texto = str(row.get("text_original") or "")[:240]
    spans = [par for par in _spans_normais(row.get("spans")) if par[0] < 238]
    marcado = texto
    for start, end in sorted(spans, reverse=True):
        marcado = marcado[:start] + "[ENT]" + marcado[start:end] + "[/ENT]" + marcado[end:]
    return f"Entidade: {row.get('player_slug')}\nComentário: {marcado}"[:300]


def main() -> int:
    settings = get_settings()
    client = build_client(settings)
    gold = pd.read_parquet(paths.data_gold / "gold_set_v2.parquet")
    # juiz: gold v2 (rotulo de registro = passada mais recente disponivel)
    gold = gold[gold.label_v2.isin(LABELS)]

    registros: list[dict] = []
    ja = set()
    if SAIDA.exists():
        registros = pd.read_parquet(SAIDA).to_dict("records")
        ja = {r["mention_id"] for r in registros}
        print(f"resume: {len(ja)} já julgados")

    pend = [r for r in gold.itertuples(index=False) if r.mention_id not in ja]
    print(f"gold v2: {len(gold)} | pendentes: {len(pend)}")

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

    pend_dicts = [dict(r._asdict()) for r in pend]
    if pend_dicts:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {}
            for d in pend_dicts:
                state = _montar_state(d)
                futs[ex.submit(_chamar_1, client, state)] = d
            for i, fut in enumerate(as_completed(futs), start=1):
                d = futs[fut]
                row = type("R", (), d)()
                try:
                    label, u, c = fut.result()
                    if label is None:
                        falhas.append({"mention_id": d["mention_id"], "erro": "label não reconhecido"})
                        continue
                    _registrar(row, label, u, c)
                except Exception as e:  # noqa: BLE001
                    falhas.append({"mention_id": d["mention_id"], "erro": type(e).__name__ + ": " + str(e)[:200]})
                if i % 100 == 0:
                    print(f"[{i}/{len(pend)}] US$ {custo_total:.4f} | falhas {len(falhas)}", flush=True)
                    with lock:
                        part = SAIDA.with_suffix(".parquet.part")
                        pd.DataFrame(registros).to_parquet(part, index=False)
                        import os
                        os.replace(part, SAIDA)

    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    part = SAIDA.with_suffix(".parquet.part")
    pd.DataFrame(registros).to_parquet(part, index=False)
    import os
    os.replace(part, SAIDA)

    df = pd.read_parquet(SAIDA)
    com_classe = df[df.label.isin(LABELS)].merge(
        gold[["mention_id", "label_v2"]], on="mention_id")
    y_g, y_p = com_classe.label_v2.tolist(), com_classe.label.tolist()
    from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
    f1s = precision_recall_fscore_support(y_g, y_p, labels=list(LABELS), zero_division=0)
    rel = {
        "piloto": f"{MODEL_ID}@{PROMPT_VERSION} (diretrizes destiladas dos desacordos)",
        "juiz": "gold v2 (proveniência mista p1/p3)",
        "data": datetime.now(timezone.utc).isoformat(),
        "n_com_classe": len(com_classe),
        "kappa_global": kappa_global(y_g, y_p),
        "kappa_por_classe": kappa_por_classe(y_g, y_p),
        "macro_f1": float(f1_score(y_g, y_p, labels=list(LABELS), average="macro", zero_division=0)),
        "f1_por_classe": {l: float(f) for l, f in zip(LABELS, f1s[2])},
        "matriz": confusion_matrix(y_g, y_p, labels=list(LABELS)).tolist(),
        "gate": "κ por classe >= 0.75 (D-35)",
        "custo_total_usd": round(custo_total, 6),
        "falhas": len(falhas),
        "detalhes_falhas": falhas[:10],
        "duracao_min": round((time.time() - inicio) / 60, 1),
    }
    RELATORIO.parent.mkdir(parents=True, exist_ok=True)
    part_r = RELATORIO.with_suffix(".json.part")
    with open(part_r, "w", encoding="utf-8") as f:
        json.dump(rel, f, ensure_ascii=False, indent=1, default=str)
    import os
    os.replace(part_r, RELATORIO)
    resumo = {k: v for k, v in rel.items() if k != "detalhes_falhas"}
    print(json.dumps(resumo, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
