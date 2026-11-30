"""Coleta de contingência (2026-10-31): o actor DEDICADO (G-2) está em outage
(proxy 402 — ver docs/evidence/coleta-janela-outubro.md). Este driver aponta a
MESMA pipeline do CLI (cache-first, ledger, sanitized mirror, audit do
matches.yaml, parquet com dedupe) para o actor OFICIAL apify/instagram-scraper
— proveniência do piloto D-08, schema directUrls/resultsType/resultsLimit,
já ratificado no projeto.

Limitação de plano Free: ~15 comentários/post (teto de paginação do actor
oficial, newest-first). O re-run com o dedicado quando ele voltar complementa —
o dedupe por comment_id absorve o overlap.

Uso: python scripts/collect_via_official_ig.py <match_id> [<match_id> ...]
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import termometro.cli as cli  # noqa: E402

OFFICIAL_ACTOR = "apify/instagram-scraper"


def build_official_run_input(post_url: str, cap: int):
    """Mesma assinatura de build_ig_run_input — schema do actor OFICIAL."""
    return OFFICIAL_ACTOR, {
        "directUrls": [post_url],
        "resultsType": "comments",
        "resultsLimit": cap,
    }


def main() -> int:
    cli.build_ig_run_input = build_official_run_input
    cli.DEFAULT_ACTORS["instagram"] = OFFICIAL_ACTOR
    rc = 0
    for match_id in sys.argv[1:]:
        print(f"=== {match_id} [official] ===", flush=True)
        code = cli.collect(
            ["--match", match_id, "--source", "instagram", "--max-items", "1500"]
        )
        if code != 0:
            rc = code
    return rc


if __name__ == "__main__":
    sys.exit(main())
