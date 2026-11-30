"""Ledger de custo por run (Pattern 5) — JSONL append-only em logs/cost/runs.jsonl.

Uma linha por run de Apify, HIT OU MISS (o hit também registra que NÃO houve
cobrança). Chaves fixas em LEDGER_KEYS.

Segurança (T-01-01): este módulo NUNCA recebe nem imprime o objeto Settings —
quem chama passa apenas os campos do registro; o token não tem fluxo até aqui.
"""

import json
import time
from pathlib import Path

from termometro.config import get_paths

LEDGER_KEYS = (
    "ts",
    "match_id",
    "source",
    "actor_id",
    "run_id",
    "cache",
    "max_items",
    "n_items",
    "usage_total_usd",
    "usage_usd",
    "notes",
)


def append_run(entry: dict, ledger_path: Path | str | None = None) -> Path:
    """Appenda UMA linha no ledger (append-only). Retorna o caminho do arquivo."""
    path = (
        Path(ledger_path)
        if ledger_path is not None
        else get_paths().logs_cost / "runs.jsonl"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {key: entry.get(key) for key in LEDGER_KEYS}
    if row.get("ts") is None:
        row["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
