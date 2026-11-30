# -*- coding: utf-8 -*-
"""PILOTO D-35 (reabertura com evidência): z-ai/glm-5.3-flash como anotador,
instrução mínima zero-shot (a configuração que mediu 0.7403 no gold — ver
logs/audit/kappa-piloto-agente-zeroshot.json).

Diferença do piloto gpt-oss: SEM o prompt v4 (as diretrizes afinadas para o
gemini) — o teste mediu que a instrução mínima supera o professor na mesma
régua. Gate D-35: κ por classe >= 0.75.

Saídas (anti-clobber, nunca tocam o silver congelado):
  - data/gold/silver/silver_pilot-z-ai-glm-5.3-flash@zero-shot.parquet
  - logs/cost/annotator-runs-glm-flash.jsonl
  - logs/audit/kappa-piloto-z-ai-glm-5.3-flash@zero-shot.json

Execução: uv run python scripts/d35_piloto_glm_flash.py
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
from termometro.annotate.schema import MentionJudgment  # noqa: E402
from termometro.config import get_paths, get_settings  # noqa: E402

MODEL_ID = sys.argv[1] if len(sys.argv) > 1 else "z-ai/glm-5.3-flash"
PROMPT_VERSION = "zero-shot"
CAP_USD = 0.50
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
SAIDA = paths.data_gold / "silver" / f"silver_pilot-{MODEL_ID.replace('/', '-')}@zero-shot.parquet"
RELATORIO = paths.root / "logs" / "audit" / f"kappa-piloto-{MODEL_ID.replace('/', '-')}@zero-shot.json"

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
                max_tokens=1000,  # modelo de raciocinio — o orcamento tem que caber o pensamento + a resposta
                messages=[
                    {"role": "system", "content": INSTRUCAO},
                    {"role": "user", "content": state},
                ],
                extra_body={"provider": {"require_parameters": True, "data_collection": "deny"}},
            )
            texto = (resp.choices[0].message.content or "").strip().lower()
            # ultima ocorrencia: o raciocinio pode citar as tres classes antes da resposta final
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


def _marcar_spans(texto, spans):
    marcado = texto
    for start, end in sorted(spans, reverse=True):
        marcado = marcado[:start] + "[ENT]" + marcado[start:end] + "[/ENT]" + marcado[end:]
    return marcado[:260]


def main() -> int:
    settings = get_settings()
    client = build_client(settings)
    gold = pd.read_parquet(paths.data_gold / "gold_set.parquet")

    registros: list[dict] = []
    ja = set()
    if SAIDA.exists():
        registros = pd.read_parquet(SAIDA).to_dict("records")
        ja = {r["mention_id"] for r in registros}
        print(f"resume: {len(ja)} já julgados")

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
                                    "custo_usd": round(custo, 8), "ts": registros[-1]["ts"]}) + "\n")
            if custo_total > CAP_USD:
                raise ValueError(f"cap US$ {CAP_USD} estourado: {custo_total:.4f}")

    if pend:
        r0 = pend[0]
        marcado0 = _marcar_spans(str(r0.text_original or ""), _spans_normais(r0.spans))
        label0, u0, c0 = _chamar_1(client, f"Entidade: {r0.player_slug}\nComentário: {marcado0}")
        _registrar(r0, label0, u0, c0)
        print(f"probe: {label0} | custo {c0:.6f}", flush=True)
        pend = pend[1:]

        def _work(row):
            d = row._asdict()
            marcado = _marcar_spans(str(d.get("text_original") or ""), _spans_normais(d.get("spans")))
            return _chamar_1(client, f"Entidade: {row.player_slug}\nComentário: {marcado}")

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
        gold[["mention_id", "label"]], on="mention_id", suffixes=("", "_gold"))
    y_g, y_p = com_classe.label_gold.tolist(), com_classe.label.tolist()
    from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
    f1s = precision_recall_fscore_support(y_g, y_p, labels=list(LABELS), zero_division=0)
    rel = {
        "piloto": f"{MODEL_ID}@{PROMPT_VERSION}",
        "data": datetime.now(timezone.utc).isoformat(),
        "n_com_classe": len(com_classe),
        "kappa_global": kappa_global(y_g, y_p),
        "kappa_por_classe": kappa_por_classe(y_g, y_p),
        "macro_f1": float(f1_score(y_g, y_p, labels=list(LABELS), average="macro", zero_division=0)),
        "f1_por_classe": {l: float(f) for l, f in zip(LABELS, f1s[2])},
        "matriz": confusion_matrix(y_g, y_p, labels=list(LABELS)).tolist(),
        "custo_total_usd": round(custo_total, 6),
        "falhas": len(falhas),
        "detalhes_falhas": falhas[:10],
        "duracao_min": round((time.time() - inicio) / 60, 1),
        "gate": "κ por classe >= 0.75 (D-35)",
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
