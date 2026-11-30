# -*- coding: utf-8 -*-
"""SILVER v2 — re-rotulacao do pool de TREINO com z-ai/glm-5.3-flash (zero-shot).

Decisao do dono (2026-11-04): trocar o professor do silver de treino para o
GLM flash — melhor anotador medido contra o gold (kappa global 0.6202 > gemini
v4 0.5414; macro-F1 0.6987 > 0.6576), gate estrito 0.75/classe NAO atingido
(ressalva D-35 + camada humana de auditoria, precedent v4).

Escopo: SOMENTE as menções de TREINO (held-out Santos recusada loudly). As 707
linhas de pilotagem sobre o gold NAO sao re-rotuladas aqui (sao o juiz).

Saída anti-clobber: data/gold/silver/silver_labels-glm-flash@zero-shot.parquet
(mesmo schema do silver_labels; nunca toca em silver_labels.parquet).
Ledger: logs/cost/annotator-runs-glm-flash.jsonl (mesmo arquivo do piloto).

Execução: uv run python scripts/d35_silver_glm_flash.py  (idempotente, resume)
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
from termometro.annotate.prompt import _spans_normais  # noqa: E402
from termometro.annotate.silver import HELD_OUT_MATCH_IDS  # noqa: E402
import glob  # noqa: E402
from termometro.config import get_paths, get_settings  # noqa: E402

MODEL_ID = "z-ai/glm-5.3-flash"
PROMPT_VERSION = "zero-shot"
CAP_USD = 1.00
PRECO_IN = 0.00000015
PRECO_OUT = 0.0000005
LABELS = ("positivo", "neutro", "negativo")
MAX_WORKERS = 6

INSTRUCAO = (
    "Você classifica o sentimento expressado TOWARD a entidade marcada entre "
    "[ENT] e [/ENT] em comentários de torcida de futebol. Responda com UMA "
    "palavra: positivo (elogio/defesa da entidade marcada), negativo (crítica/"
    "ataque à entidade marcada) ou neutro (menção sem juízo claro sobre ela). "
    "Considere a frase inteira como contexto, mas julgue apenas o que é dito "
    "SOBRE a entidade marcada."
)

paths = get_paths()
LEDGER = paths.root / "logs" / "cost" / "annotator-runs-glm-flash.jsonl"
SAIDA = paths.data_gold / "silver" / "silver_labels-glm-flash@zero-shot.parquet"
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
                max_tokens=3000,  # raciocinio + resposta (falha 48% com 1000 em textos longos)
                messages=[
                    {"role": "system", "content": INSTRUCAO},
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
            if tentativa < 5:
                time.sleep(min(15 * (2**tentativa), 120))
    raise ultimo  # type: ignore[misc]


def _montar_state(row):
    texto = str(row.get("text_original") or "")[:240]
    spans = [par for par in _spans_normais(row.get("spans")) if par[0] < 238]
    marcado = _aplicar(spans, texto)
    return f"Entidade: {row.get('player_slug')}\nComentário: {marcado}"[:300]


def _aplicar(spans, texto):
    marcado = texto
    for start, end in sorted(spans, reverse=True):
        marcado = marcado[:start] + "[ENT]" + marcado[start:end] + "[/ENT]" + marcado[end:]
    return marcado[:260]


def main() -> int:
    settings = get_settings()
    client = build_client(settings)

    silver = pd.read_parquet(paths.data_gold / "silver" / "silver_labels.parquet")
    men = pd.concat(
        [pd.read_parquet(f, columns=["mention_id", "player_slug", "spans", "text_original"])
         for f in glob.glob(str(paths.data_interim / "mentions_*.parquet"))]
    ).drop_duplicates("mention_id")
    treino = silver[~silver.match_id.isin(HELD_OUT_MATCH_IDS) & silver.label.isin(LABELS)].merge(
        men, on="mention_id", how="inner")
    assert len(treino) == int(silver[~silver.match_id.isin(HELD_OUT_MATCH_IDS) & silver.label.isin(LABELS)].shape[0]), "join com mentions perdeu linhas"
    print(f"silver de treino com classe: {len(treino)} (held-out recusado)")

    registros: list[dict] = []
    ja = set()
    if SAIDA.exists():
        registros = pd.read_parquet(SAIDA).to_dict("records")
        ja = {r["mention_id"] for r in registros}
        print(f"resume: {len(ja)} já rotuladas")

    pend = [r for r in treino.itertuples(index=False) if r.mention_id not in ja]
    print(f"pendentes: {len(pend)}")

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
                row = type("R", (), d)()  # acesso por atributo p/ _registrar
                try:
                    label, u, c = fut.result()
                    if label is None:
                        falhas.append({"mention_id": d["mention_id"], "erro": "label não reconhecido"})
                        continue
                    _registrar(row, label, u, c)
                except Exception as e:  # noqa: BLE001
                    falhas.append({"mention_id": d["mention_id"], "erro": type(e).__name__ + ": " + str(e)[:200]})
                if i % 200 == 0:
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
    print(json.dumps({
        "rotuladas": len(df),
        "distribuicao": df.label.value_counts().to_dict(),
        "custo_total_usd": round(custo_total, 6),
        "falhas": len(falhas),
        "duracao_min": round((time.time() - inicio) / 60, 1),
    }, ensure_ascii=False, indent=1))
    if falhas:
        print(f"FALHAS ({len(falhas)}): re-executar o script faz resume das faltantes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
