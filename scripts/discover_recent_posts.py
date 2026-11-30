"""Descoberta one-off (2026-10-30): puxa a timeline recente do clube no X e no
IG para mapear os posts de jogo desde a última coleta (16/09). NÃO grava em
data/raw — o canônico continua sendo termometro-collect DEPOIS que os posts
achados forem atribuídos a match_ids no matches.yaml.

Cada run Apify appenda uma linha no ledger com match_id="descoberta-2026-10".
"""

import json
import sys
import time
from pathlib import Path

from termometro.collect.cost_ledger import append_run
from termometro.config import get_paths

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT_DIR = ROOT / "logs" / "discovery"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Janela: última coleta do projeto foi 2026-09-16 (volta da semifinal vs Santos).
WINDOW_SINCE = "2026-10-30"
MATCH_HINTS = (
    "escala", "confirmad", "fim de jogo", "acabou", "vitória", "vitoria",
    "derrota", "empate", "classificad", "final", "semi", "gol", "de bland",
    "como foi", "melhores momentos", "retrospectiva", "pra casa",
)


def _log_cost(client, actor_id: str, run_d: dict, n_items: int, source: str, cap_key: str, cap: int):
    append_run(
        {
            "match_id": "descoberta-2026-10",
            "source": source,
            "actor_id": actor_id,
            "run_id": run_d.get("id"),
            "cache": "miss",
            "max_items": run_d.get(cap_key, cap),
            "n_items": n_items,
            "usage_total_usd": run_d.get("usageTotalUsd") or run_d.get("usage_total_usd"),
            "usage_usd": run_d.get("usageUsd") or run_d.get("usage_usd"),
            "notes": "descoberta de posts (timeline do perfil) — fora do canônico",
        }
    )


def fetch_x(client) -> list[dict]:
    """Timeline @Atletico via apidojo/tweet-scraper (mecanismo 'handles_timeline'
    já catalogado em x_twitter.py; D-01a: handle oficial @Atletico)."""
    actor_id = "apidojo/tweet-scraper"
    run_input = {"twitterHandles": ["Atletico"], "tweetLanguage": "pt", "maxItems": 80}
    print(f"[x] rodando {actor_id} ...", flush=True)
    run = client.actor(actor_id).call(run_input=run_input)
    run_d = run.model_dump() if hasattr(run, "model_dump") else dict(run)
    dataset_id = run_d.get("defaultDatasetId") or run_d.get("default_dataset_id")
    items = [it for it in client.dataset(dataset_id).iterate_items() if isinstance(it, dict)]
    _log_cost(client, actor_id, run_d, len(items), "x", "maxItems", 80)
    (OUT_DIR / "x-timeline-raw.jsonl").write_text(
        "\n".join(json.dumps(it, ensure_ascii=False) for it in items), encoding="utf-8"
    )
    print(f"[x] {len(items)} tweets brutos", flush=True)
    return items


def fetch_ig(client) -> list[dict]:
    """Posts do perfil @atletico via actor OFICIAL (resultsType=posts) —
    o dedicado (G-2) só faz comentários por post; descoberta usa o oficial."""
    actor_id = "apify/instagram-scraper"
    run_input = {
        "directUrls": ["https://www.instagram.com/atletico/"],
        "resultsType": "posts",
        "resultsLimit": 40,
    }
    print(f"[ig] rodando {actor_id} ...", flush=True)
    run = client.actor(actor_id).call(run_input=run_input)
    run_d = run.model_dump() if hasattr(run, "model_dump") else dict(run)
    dataset_id = run_d.get("defaultDatasetId") or run_d.get("default_dataset_id")
    items = [it for it in client.dataset(dataset_id).iterate_items() if isinstance(it, dict)]
    _log_cost(client, actor_id, run_d, len(items), "instagram", "resultsLimit", 40)
    (OUT_DIR / "ig-profile-raw.jsonl").write_text(
        "\n".join(json.dumps(it, ensure_ascii=False) for it in items), encoding="utf-8"
    )
    print(f"[ig] {len(items)} posts brutos", flush=True)
    return items


def summarize() -> None:
    from apify_client import ApifyClient
    from termometro.config import Settings

    settings = Settings()
    if not settings.apify_token:
        print("ERRO: APIFY_TOKEN ausente no .env", file=sys.stderr)
        sys.exit(1)
    client = ApifyClient(settings.apify_token)

    x_items = fetch_x(client)
    ig_items = fetch_ig(client)

    print("\n=== X @Atletico (janela desde %s) ===" % WINDOW_SINCE, flush=True)
    x_rows = []
    for it in x_items:
        created = it.get("createdAt") or it.get("createdAtIso") or ""
        text = it.get("text") or ""
        tid = str(it.get("id") or "")
        if created[:10] >= WINDOW_SINCE:
            low = text.lower()
            hint = any(h in low for h in MATCH_HINTS)
            row = {
                "id": tid,
                "created_at": created,
                "hint": hint,
                "url": f"https://x.com/Atletico/status/{tid}",
                "text": text[:200],
            }
            x_rows.append(row)
    x_rows.sort(key=lambda r: r["created_at"], reverse=True)

    print("\n=== IG @atletico (janela desde %s) ===" % WINDOW_SINCE, flush=True)
    ig_rows = []
    for it in ig_items:
        created = it.get("timestamp") or it.get("postedAt") or ""
        caption = it.get("caption") or it.get("topComments") or ""
        if not isinstance(caption, str):
            caption = ""
        shortcode = it.get("shortcode") or it.get("id") or ""
        if created[:10] >= WINDOW_SINCE:
            low = caption.lower()
            hint = any(h in low for h in MATCH_HINTS)
            ig_rows.append(
                {
                    "id": str(shortcode),
                    "created_at": created,
                    "hint": hint,
                    "url": f"https://www.instagram.com/p/{shortcode}/",
                    "type": it.get("type"),
                    "text": caption[:200],
                }
            )
    ig_rows.sort(key=lambda r: r["created_at"], reverse=True)

    (OUT_DIR / "posts-desde-2026-09-16.json").write_text(
        json.dumps({"x": x_rows, "instagram": ig_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for label, rows in (("X", x_rows), ("IG", ig_rows)):
        print(f"\n--- {label}: {len(rows)} posts na janela (★ = pista de jogo) ---", flush=True)
        for r in rows:
            star = "★" if r["hint"] else " "
            print(f"{star} {r['created_at'][:16]} {r['url']}", flush=True)
            print(f"    {r['text'][:120].replace(chr(10), ' / ')}", flush=True)


if __name__ == "__main__":
    summarize()
    print("\nfeito —", time.strftime("%H:%M:%S"), flush=True)
