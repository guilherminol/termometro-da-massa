"""Descoberta PROFUNDA (2ª passada, 2026-10-30): cobre a janela inteira desde
16/09 — IG com resultsLimit maior e X via searchTerms from:Atletico com
since/until (escopo ainda é o perfil do clube, não busca aberta de torcedores).
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from apify_client import ApifyClient  # noqa: E402

from termometro.collect.cost_ledger import append_run  # noqa: E402
from termometro.config import Settings  # noqa: E402

OUT_DIR = ROOT / "logs" / "discovery"
WINDOW_SINCE = "2026-09-16"
MATCH_HINTS = (
    "escala", "confirmad", "fim de jogo", "acabou", "vitória", "vitoria",
    "derrota", "empate", "classificad", "final", "semi", "gol",
    "melhores momentos", "pra casa", "vamo galo", "rodada",
)


def log_cost(actor_id, run_d, n_items, source, cap):
    append_run(
        {
            "match_id": "descoberta-2026-10",
            "source": source,
            "actor_id": actor_id,
            "run_id": run_d.get("id"),
            "cache": "miss",
            "max_items": cap,
            "n_items": n_items,
            "usage_total_usd": run_d.get("usageTotalUsd") or run_d.get("usage_total_usd"),
            "usage_usd": run_d.get("usageUsd") or run_d.get("usage_usd"),
            "notes": "descoberta profunda (janela desde 2026-09-16) — fora do canônico",
        }
    )


def main():
    settings = Settings()
    client = ApifyClient(settings.apify_token)

    # --- IG profundo ---
    actor_id = "apify/instagram-scraper"
    run_input = {
        "directUrls": ["https://www.instagram.com/atletico/"],
        "resultsType": "posts",
        "resultsLimit": 160,
    }
    print(f"[ig] {actor_id} resultsLimit=160 ...", flush=True)
    run = client.actor(actor_id).call(run_input=run_input)
    run_d = run.model_dump() if hasattr(run, "model_dump") else dict(run)
    ds = run_d.get("defaultDatasetId") or run_d.get("default_dataset_id")
    ig_items = [it for it in client.dataset(ds).iterate_items() if isinstance(it, dict)]
    log_cost(actor_id, run_d, len(ig_items), "instagram", 160)
    (OUT_DIR / "ig-profile-deep.jsonl").write_text(
        "\n".join(json.dumps(it, ensure_ascii=False) for it in ig_items), encoding="utf-8"
    )
    print(f"[ig] {len(ig_items)} posts brutos (mais antigo: "
          f"{min((it.get('timestamp') or '')[:10] for it in ig_items if it.get('timestamp'))})",
          flush=True)

    # --- X profundo: searchTerms from:Atletico com janela ---
    actor_id = "apidojo/tweet-scraper"
    run_input = {
        "searchTerms": ["from:Atletico since:2026-09-16 until:2026-10-31"],
        "tweetLanguage": "pt",
        "maxItems": 250,
    }
    print(f"[x] {actor_id} from:Atletico janela 16/09-31/10 ...", flush=True)
    run = client.actor(actor_id).call(run_input=run_input)
    run_d = run.model_dump() if hasattr(run, "model_dump") else dict(run)
    ds = run_d.get("defaultDatasetId") or run_d.get("default_dataset_id")
    x_items = [it for it in client.dataset(ds).iterate_items() if isinstance(it, dict)]
    log_cost(actor_id, run_d, len(x_items), "x", 250)
    (OUT_DIR / "x-fromatletico-deep.jsonl").write_text(
        "\n".join(json.dumps(it, ensure_ascii=False) for it in x_items), encoding="utf-8"
    )
    print(f"[x] {len(x_items)} tweets brutos", flush=True)

    # --- compila janela ---
    ig_rows = []
    for it in ig_items:
        created = it.get("timestamp") or ""
        caption = it.get("caption") or ""
        shortcode = it.get("shortcode") or it.get("id") or ""
        if created[:10] >= WINDOW_SINCE and shortcode:
            ig_rows.append({
                "created_at": created[:16],
                "url": f"https://www.instagram.com/p/{shortcode}/",
                "hint": any(h in caption.lower() for h in MATCH_HINTS),
                "text": caption[:220],
            })
    ig_rows.sort(key=lambda r: r["created_at"], reverse=True)

    x_rows = []
    for it in x_items:
        created = it.get("createdAt") or ""
        text = it.get("text") or ""
        tid = str(it.get("id") or "")
        if created[:10] >= WINDOW_SINCE and tid:
            x_rows.append({
                "created_at": created[:16],
                "url": f"https://x.com/Atletico/status/{tid}",
                "hint": any(h in text.lower() for h in MATCH_HINTS),
                "text": text[:220],
            })
    x_rows.sort(key=lambda r: r["created_at"], reverse=True)

    (OUT_DIR / "janela-completa-2026-09-16.json").write_text(
        json.dumps({"x": x_rows, "instagram": ig_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for label, rows in (("IG", ig_rows), ("X", x_rows)):
        print(f"\n===== {label}: {len(rows)} posts desde {WINDOW_SINCE} "
              f"(★ pista de jogo) =====", flush=True)
        for r in rows:
            star = "★" if r["hint"] else " "
            print(f"{star} {r['created_at']} {r['url']}", flush=True)
            print(f"    {r['text'][:150].replace(chr(10), ' / ')}", flush=True)


if __name__ == "__main__":
    main()
    print("\nfeito", flush=True)
