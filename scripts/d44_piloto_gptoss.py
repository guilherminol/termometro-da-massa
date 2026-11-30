# -*- coding: utf-8 -*-
"""PILOTO D-44-adjacente: gpt-oss-120b como anotador TRIAL vs o gemini v4 congelado.

Pedidos do dono (2026-11-04): testar "usar o gpt-oss ao invés do gemini" como
anotador. Este piloto roda a tupla `openai/gpt-oss-120b @ prompt v4` sobre as
MESMAS 707 menções do gold (o juiz cego), com:

  - prompt v4 BYTE-IDENTICO (instructions_for("v4") — comparacao de MODELO,
    nao de prompt);
  - envelope chat AI-SPEC §3 adaptado (desvio declarado): max_tokens=1500 e
    reasoning effort=low — o gpt-oss e modelo de raciocinio e o envelope
    congelado (max_tokens=200) truncaria o JSON apos o raciocinio;
  - privacidade D-33 preservada: provider require_parameters + data_collection
    deny em 100% das chamadas;
  - NUNCA toca em silver_labels.parquet nem em annotator.yaml — saida em
    silver_pilot-gpt-oss-120b@v4.parquet, ledger proprio
    logs/cost/annotator-runs-gpt-oss.jsonl, relatorio anti-clobber
    logs/audit/kappa-piloto-openai_gpt-oss-120b@v4.json;
  - cap de custo US$ 0.50 (mesmo teto do anotador congelado).

Execucao a partir da raiz:  uv run python scripts/d44_piloto_gptoss.py
Idempotente: re-execucao pula mention_ids ja no parquet de saida.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from termometro.annotate.client import build_client  # noqa: E402
from termometro.annotate.kappa import (  # noqa: E402
    kappa_global,
    kappa_por_classe,
)
from termometro.annotate.prompt import (  # noqa: E402
    build_mention_prompt,
    instructions_for,
)
from termometro.annotate.schema import MentionJudgment  # noqa: E402
from termometro.config import get_paths, get_settings  # noqa: E402

MODEL_ID = "openai/gpt-oss-120b"
PROMPT_VERSION = "v4"
CAP_USD = 0.50
PRECO_IN = 0.00000015   # US$ 0.15/M — tabela OpenRouter 2026-11-04
PRECO_OUT = 0.0000006   # US$ 0.60/M
LABELS = ("positivo", "neutro", "negativo")
MAX_WORKERS = 6

paths = get_paths()
LEDGER = paths.root / "logs" / "cost" / "annotator-runs-gpt-oss.jsonl"
SAIDA = paths.data_gold / "silver" / "silver_pilot-gpt-oss-120b@v4.parquet"
RELATORIO = paths.root / "logs" / "audit" / "kappa-piloto-openai_gpt-oss-120b@v4.json"


def _custo_estimado(usage: dict) -> float:
    if usage.get("cost") is not None:
        return float(usage["cost"])
    return (
        (usage.get("input_tokens") or 0) * PRECO_IN
        + (usage.get("output_tokens") or 0) * PRECO_OUT
    )


class _CapEstourado(Exception):
    pass


def _chamar(client, model_version_pin, instructions, state, row_id):
    """1 chamada chat com o envelope do piloto (ver docstring). 429 com backoff."""
    ultimo_429 = None
    for tentativa in range(6):
        try:
            response = client.chat.completions.create(
                model=MODEL_ID,
                temperature=0,
                max_tokens=1500,  # raciocinio + JSON — o congelado (200) truncaria
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": state},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "mention_judgment",
                        "strict": True,
                        "schema": MentionJudgment.model_json_schema(),
                    },
                },
                extra_body={
                    "provider": {"require_parameters": True, "data_collection": "deny"},
                    "reasoning": {"effort": "low"},
                },
            )
            model_resp = getattr(response, "model", None)
            if model_version_pin[0] is None:
                model_version_pin[0] = model_resp
                print(f"[pin] model_version affirma: {model_resp!r}")
            elif model_resp != model_version_pin[0]:
                raise RuntimeError(
                    f"drift: resposta model={model_resp!r} != pin {model_version_pin[0]!r}"
                )
            raw = response.choices[0].message.content
            julg = MentionJudgment.model_validate_json(raw)
            usage_resp = getattr(response, "usage", None)
            usage = {
                "input_tokens": getattr(usage_resp, "prompt_tokens", None),
                "output_tokens": getattr(usage_resp, "completion_tokens", None),
                "cost": getattr(usage_resp, "cost", None),
            }
            custo = _custo_estimado(usage)
            return row_id, julg, usage, custo, None
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ != "RateLimitError":
                raise
            ultimo_429 = e
            if tentativa < 5:
                time.sleep(min(15 * (2**tentativa), 120))
    raise ultimo_429  # type: ignore[misc]


def main() -> int:
    settings = get_settings()
    client = build_client(settings)
    instructions = instructions_for(PROMPT_VERSION)

    gold = pd.read_parquet(paths.data_gold / "gold_set.parquet")
    ja_feitos: set[str] = set()
    registros: list[dict] = []
    if SAIDA.exists():
        anteriores = pd.read_parquet(SAIDA)
        registros = anteriores.to_dict("records")
        ja_feitos = set(anteriores["mention_id"])
        print(f"resume: {len(ja_feitos)} julgamentos ja no parquet de saida")

    pendentes = gold[~gold.mention_id.isin(ja_feitos)]
    total = len(pendentes)
    print(f"gold: {len(gold)} linhas | pendentes: {total}")

    model_version_pin: list[str | None] = [None]
    custo_total = 0.0
    falhas: list[dict] = []
    lock_ts = __import__("threading").Lock()

    def _registrar(row, julg, usage, custo, erro_raw=None):
        nonlocal custo_total
        with lock_ts:
            registros.append(
                {
                    "mention_id": row.mention_id,
                    "match_id": row.match_id,
                    "source": row.source,
                    "model_id": MODEL_ID,
                    "prompt_version": PROMPT_VERSION,
                    "label": julg.label if julg else None,
                    "confidence": julg.confidence if julg else None,
                    "justificativa": (julg.justificativa or "")[:200] if julg else None,
                    "custo_usd": round(custo, 8),
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "truncado": bool(
                        "TRUNCADO" in (erro_raw or "") if erro_raw else False
                    ),
                }
            )
            custo_total += custo
            if LEDGER.parent.exists():
                with open(LEDGER, "a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "mention_id": row.mention_id,
                                "model_id": MODEL_ID,
                                "prompt_version": PROMPT_VERSION,
                                "custo_usd": round(custo, 8),
                                "input_tokens": usage.get("input_tokens"),
                                "output_tokens": usage.get("output_tokens"),
                                "ts": registros[-1]["ts"],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            if custo_total > CAP_USD:
                raise _CapEstourado(
                    f"cap US$ {CAP_USD} estourado (acumulado US$ {custo_total:.4f})"
                )

    inicio = time.time()
    rows = list(pendentes.itertuples(index=False))
    if rows:
        # probe: 1 chamada antes da maratona — afirma o model_version do provedor
        r0 = rows[0]
        instr0, state0 = build_mention_prompt(r0._asdict() | {}, PROMPT_VERSION) if False else build_mention_prompt(dict(r0._asdict()), PROMPT_VERSION)
        _, julg0, usage0, custo0, _ = _chamar(
            client, model_version_pin, instr0, state0, r0.mention_id
        )
        _registrar(r0, julg0, usage0, custo0)
        ja_feitos.add(r0.mention_id)
        rows = rows[1:]
        print(
            f"probe OK: {julg0.label} (conf {julg0.confidence}) | custo {custo0:.6f}"
        )

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futuros = {}
            for row in rows:
                d = dict(row._asdict())
                instr, state = build_mention_prompt(d, PROMPT_VERSION)
                futuros[
                    ex.submit(
                        _chamar, client, model_version_pin, instr, state, row.mention_id
                    )
                ] = (row, d)
            for i, fut in enumerate(as_completed(futuros), start=1):
                row, d = futuros[fut]
                try:
                    rid, julg, usage, custo, _ = fut.result()
                    _registrar(row, julg, usage, custo)
                except Exception as e:  # noqa: BLE001
                    falhas.append(
                        {"mention_id": row.mention_id, "erro": type(e).__name__ + ": " + str(e)[:300]}
                    )
                if i % 50 == 0:
                    print(
                        f"[{i}/{len(rows)}] custo acumulado US$ {custo_total:.4f} | falhas {len(falhas)}",
                        flush=True,
                    )
                if i % 100 == 0:
                    # persistencia incremental — morrer no meio não perde a maratona
                    with lock_ts:
                        part = SAIDA.with_suffix(".parquet.part")
                        pd.DataFrame(registros).to_parquet(part, index=False)
                        os.replace(part, SAIDA)

    # persiste o que temos (mesmo com falhas parciais — idempotente)
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    part = SAIDA.with_suffix(".parquet.part")
    pd.DataFrame(registros).to_parquet(part, index=False)
    os.replace(part, SAIDA)

    # ---- metricas vs o juiz cego ----
    df = pd.read_parquet(SAIDA)
    com_classe = df[df.label.isin(LABELS)].merge(
        gold[["mention_id", "label"]], on="mention_id", suffixes=("", "_gold")
    )
    y_gold = com_classe["label_gold"].tolist()
    y_pred = com_classe["label"].tolist()

    from sklearn.metrics import (
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )

    f1s = precision_recall_fscore_support(
        y_gold, y_pred, labels=list(LABELS), zero_division=0
    )
    matriz = confusion_matrix(y_gold, y_pred, labels=list(LABELS)).tolist()
    kappa_glob = kappa_global(y_gold, y_pred)
    kappa_cls = kappa_por_classe(y_gold, y_pred)
    macro_f1 = float(
        f1_score(y_gold, y_pred, labels=list(LABELS), average="macro", zero_division=0)
    )
    relatorio = {
        "piloto": f"{MODEL_ID}@{PROMPT_VERSION}",
        "data": datetime.now(timezone.utc).isoformat(),
        "model_version_afirmado": model_version_pin[0],
        "n_julgados": len(df),
        "n_com_classe": len(com_classe),
        "kappa_global": kappa_glob,
        "kappa_por_classe": kappa_cls,
        "macro_f1": macro_f1,
        "f1_por_classe": {l: float(f) for l, f in zip(LABELS, f1s[2])},
        "precisao_por_classe": {l: float(p) for l, p in zip(LABELS, f1s[0])},
        "revocacao_por_classe": {l: float(r) for l, r in zip(LABELS, f1s[1])},
        "matriz": matriz,
        "ordem_matriz": list(LABELS),
        "n_pred_sem_classe": int((~df.label.isin(LABELS)).sum()),
        "distribuicao_pred": df.label.value_counts().to_dict(),
        "custo_total_usd": round(custo_total, 6),
        "n_falhas": len(falhas),
        "detalhes_falhas": falhas[:20],
        "duracao_min": round((time.time() - inicio) / 60, 1),
        "envelope_desvio": (
            "max_tokens=1500 + reasoning effort=low (raciocinio do gpt-oss); "
            "provider require_parameters+deny preservado (D-33)"
        ),
    }

    # acordo com o professor congelado (v4) nas mesmas mencoes
    v4 = pd.read_parquet(paths.data_gold / "silver" / "silver_labels.parquet")
    v4_santos = v4[v4.match_id.isin(set(gold.match_id))][["mention_id", "label"]]
    comp = df[["mention_id", "label"]].merge(
        v4_santos, on="mention_id", suffixes=("_gptoss", "_v4")
    )
    conc = (comp.label_gptoss == comp.label_v4).mean() if len(comp) else None
    relatorio["acordo_com_v4"] = None if conc is None else round(float(conc), 4)
    relatorio["n_vs_v4"] = len(comp)

    RELATORIO.parent.mkdir(parents=True, exist_ok=True)
    part_r = RELATORIO.with_suffix(".json.part")
    with open(part_r, "w", encoding="utf-8") as f:
        json.dump(relatorio, f, ensure_ascii=False, indent=1)
    os.replace(part_r, RELATORIO)

    resumo = {k: v for k, v in relatorio.items() if k != "detalhes_falhas"}
    print(json.dumps(resumo, ensure_ascii=False, indent=1, default=str))
    if falhas:
        print("FALHAS (%d):" % len(falhas), json.dumps(falhas[:3], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
