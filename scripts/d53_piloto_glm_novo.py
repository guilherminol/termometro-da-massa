# -*- coding: utf-8 -*-
"""PILOTO D-53 — professor GLM mais novo (dono pediu 'glm 5.4': não existe no
OpenRouter; testamos os dois candidatos mais novos da família 5.3):
  z-ai/glm-5.3-flashx  (evolução direta do flash do congelado)
  z-ai/glm-5.3         (flagship)

Zero-shot SEM contexto (mesma instrução mínima do baseline d35_piloto —
comparação limpa), parser robusto (última ocorrência + max_tokens 3000, fix
do piloto silver/d48).

Saídas anti-clobber (nome por modelo):
  - data/gold/silver/silver_pilot-<model>@zero-shot.parquet
  - logs/audit/kappa-piloto-<model>@zero-shot.json

Execução: uv run python scripts/d53_piloto_glm_novo.py z-ai/glm-5.3-flashx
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

MODEL_ID = sys.argv[1] if len(sys.argv) > 1 else "z-ai/glm-5.3-flashx"
PROMPT_VERSION = "zero-shot"
CAP_USD = 0.75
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
custo_total = 0.0


def _custo(usage):
    if usage.get("cost") is not None:
        return float(usage["cost"])
    in_ = usage.get("input_tokens") or 0
    out_ = usage.get("output_tokens") or 0
    # preço por token lido do OpenRouter no dia; fallback flash
    PRECO = {
        "z-ai/glm-5.3-flashx": (0.00000037, 0.00000125),
        "z-ai/glm-5.3": (0.0000000699, 0.0000014),
    }
    pin, pout = PRECO.get(MODEL_ID, (0.00000015, 0.0000005))
    return in_ * pin + out_ * pout


def _chamar_1(client, state):
    ultimo = None
    for tentativa in range(6):
        try:
            resp = client.chat.completions.create(
                model=MODEL_ID,
                temperature=0,
                max_tokens=3000,  # modelo de raciocinio — pensamento + resposta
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


def main() -> int:
    global custo_total
    settings = get_settings()
    client = build_client(settings)
    gold = pd.read_parquet(paths.data_gold / "gold_set.parquet")
    gold_v2 = pd.read_parquet(paths.data_gold / "gold_set_v2.parquet")

    registros: list[dict] = []
    ja = set()
    if SAIDA.exists():
        registros = [r for r in pd.read_parquet(SAIDA).to_dict("records") if r.get("label") in LABELS]
        ja = {r["mention_id"] for r in registros}
        print(f"resume: {len(ja)} já julgados")

    pend = [r for r in gold.itertuples(index=False) if r.mention_id not in ja]
    print(f"modelo: {MODEL_ID} | gold: {len(gold)} | pendentes: {len(pend)}", flush=True)

    falhas: list[dict] = []
    inicio = time.time()

    def _registrar(row, label, usage, custo):
        global custo_total
        custo_total += custo
        with lock:
            registros.append({
                "mention_id": row.mention_id, "match_id": row.match_id,
                "source": row.source, "model_id": MODEL_ID,
                "prompt_version": PROMPT_VERSION, "label": label,
                "confidence": None, "justificativa": "",
                "custo_usd": round(custo, 8),
                "ts": datetime.now(timezone.utc).isoformat(), "truncado": False,
            })
            LEDGER.parent.mkdir(parents=True, exist_ok=True)
            with open(LEDGER, "a", encoding="utf-8") as f:
                f.write(json.dumps({"mention_id": row.mention_id, "model_id": MODEL_ID,
                                    "prompt_version": PROMPT_VERSION,
                                    "custo_usd": round(custo, 8), "ts": registros[-1]["ts"]}) + "\n")
            if custo_total > CAP_USD:
                raise ValueError(f"cap US$ {CAP_USD} estourado: {custo_total:.4f}")

    if pend:
        def _work(row):
            marcado = _marcar_spans(str(row.text_original or ""), _spans_normais(row.spans))
            return row, _chamar_1(client, f"Entidade: {row.player_slug}\nComentário: {marcado}")

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {ex.submit(_work, row): row for row in pend}
            for i, fut in enumerate(as_completed(futs), start=1):
                row = futs[fut]
                try:
                    _, (label, u, c) = fut.result()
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
    fatia = com_classe[com_classe.dificil == True]  # noqa: E712
    cc2 = df[df.label.isin(LABELS)].merge(
        gold_v2[gold_v2.label_v2.isin(LABELS)][["mention_id", "label_v2"]], on="mention_id")

    rel = {
        "piloto": f"{MODEL_ID}@{PROMPT_VERSION}",
        "data": datetime.now(timezone.utc).isoformat(),
        "n_com_classe": len(com_classe),
        "kappa_global": kappa_global(y_g, y_p),
        "kappa_por_classe": kappa_por_classe(y_g, y_p),
        "macro_f1_v1": float(f1_score(y_g, y_p, labels=list(LABELS), average="macro", zero_division=0)),
        "f1_por_classe_v1": {l: float(f) for l, f in zip(LABELS, f1s[2])},
        "macro_f1_fatia_dificil_v1": float(f1_score(fatia.label_gold, fatia.label, labels=list(LABELS), average="macro", zero_division=0)) if len(fatia) else None,
        "macro_f1_v2": float(f1_score(cc2.label_v2, cc2.label, labels=list(LABELS), average="macro", zero_division=0)),
        "matriz_v1": confusion_matrix(y_g, y_p, labels=list(LABELS)).tolist(),
        "custo_total_usd": round(custo_total, 6),
        "falhas": len(falhas),
        "duracao_min": round((time.time() - inicio) / 60, 1),
        "baseline_glm_5_3_flash": {"macro_f1_v1": 0.6987, "kappa_global": 0.6202, "macro_f1_v2": 0.7271},
    }
    part_r = RELATORIO.with_suffix(".json.part")
    part_r.write_text(json.dumps(rel, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(part_r, RELATORIO)
    print(json.dumps(rel, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
