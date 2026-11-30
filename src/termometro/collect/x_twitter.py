"""Adapter: payload do actor X → registro canônico (Pattern 2, COLETA-01).

Parsing SCHEMA-TOLERANTE — payloads de actors de terceiros são dados não
confiáveis: campo ausente vira None + log; extras são ignorados sem crash.
O raw é gravado ANTES do parse (cache.py grava; este módulo só converte).

O handle do autor NUNCA vai para o canônico (D-10) — o registro canônico
carrega apenas author_hash; author_platform_id vive só no raw/sanitizado.
"""

import logging
import time

from termometro.sanitize import author_hash

logger = logging.getLogger(__name__)

# As 15 colunas canônicas pinadas — o Parquet em data/interim carrega EXATAMENTE
# estas (o adapter IG do plano 01-03 produz o MESMO conjunto — Pattern 2).
CANONICAL_COLUMNS = (
    "comment_id",
    "match_id",
    "source",
    "post_id",
    "post_url",
    "text_original",
    "author_hash",
    "created_at",
    "like_count",
    "is_reply",
    "lang",
    "collected_at",
    "run_id",
    "actor_id",
    "raw_ref",
)

# Campos observáveis esperados do actor X (A3 — pinados de verdade no spike 01-02).
EXPECTED_FIELDS = ("id", "text", "createdAt")

# Mecanismos post-scoped do X (Pattern 3 da research — spike do plano 01-02).
# Nenhum deles faz busca aberta por palavra-chave (D-01): todos partem de UM
# post do clube. O VENCEDOR foi escolhido pelo usuário no gate G-1 (2026-09-14):
# `kaito_conversation` no actor kaitoeasyapi — 60 itens reais, 100% na conversa,
# USD 0,015 no plano Free (docs/evidence/x-spike.md); os mecanismos apidojo
# ficam registrados (recusados por PLANO no Free, cobrando itens-placeholder).
X_MECHANISMS = (
    "kaito_conversation",    # G-1: kaitoeasyapi + campo conversation_id (vencedor do spike)
    "search_conversation",   # tweet-scraper + searchTerms ["conversation_id:<id>"]
    "conversation_ids",      # tweet-scraper + conversationIds [<id>] (README: não permitido)
    "lite_url",              # twitter-scraper-lite + startUrls [<url do tweet>]
    "handles_timeline",      # piso: twitterHandles + filtro client-side por inReplyToId
)

TWEET_SCRAPER_ACTOR = "apidojo/tweet-scraper"
LITE_SCRAPER_ACTOR = "apidojo/twitter-scraper-lite"
# Actor vencedor do gate G-1 (decisão do usuário em 2026-09-14): pay-per-result
# "cheapest" — USD 0,25/1k no Free, desconto até USD 0,18/1k em planos pagos.
KAITO_ACTOR = "kaitoeasyapi/twitter-x-data-tweet-scraper-pay-per-result-cheapest"


def tweet_id_from_url(url: str) -> str | None:
    """Extrai o id do tweet de uma URL .../status/<id> (None se não casar)."""
    marker = "/status/"
    if marker in url:
        tail = url.split(marker, 1)[1]
        return tail.split("?", 1)[0].split("/", 1)[0] or None
    return None


def build_x_run_input(post_url: str, cap: int, mechanism: str = "kaito_conversation") -> tuple[str, dict]:
    """Monta (actor_id, run_input) do mecanismo post-scoped X — SEMPRE com teto.

    Default = `kaito_conversation` (G-1, decisão do usuário em 2026-09-14).
    O wrapper (cache.collect_post) recusa run_input sem maxItems/resultsLimit
    (T-01-05); esta função garante o teto na origem para todo mecanismo.
    """
    if cap < 1:
        raise ValueError("cap deve ser >= 1 — run sem teto é recusado (T-01-05)")
    tweet_id = tweet_id_from_url(post_url)
    if mechanism == "kaito_conversation":
        # Schema REAL provado no spike (run ggYLjMNeclVPnDxfZ, 60 itens, 100%
        # na conversa): kaitoeasyapi usa o campo `conversation_id` direto.
        actor_id = KAITO_ACTOR
        run_input: dict = {
            "conversation_id": tweet_id if tweet_id else post_url,
            "maxItems": cap,
        }
    elif mechanism == "search_conversation":
        actor_id = TWEET_SCRAPER_ACTOR
        run_input: dict = {
            "searchTerms": [f"conversation_id:{tweet_id}" if tweet_id else post_url],
            "tweetLanguage": "pt",
            "maxItems": cap,
        }
    elif mechanism == "conversation_ids":
        actor_id = TWEET_SCRAPER_ACTOR
        run_input = {
            "conversationIds": [tweet_id],
            "tweetLanguage": "pt",
            "maxItems": cap,
        }
    elif mechanism == "lite_url":
        # Schema REAL confirmado na página do actor via API em 2026-09-14:
        # twitter-scraper-lite usa startUrls (URLs de tweet suportadas) + maxItems.
        actor_id = LITE_SCRAPER_ACTOR
        run_input = {
            "startUrls": [post_url],
            "maxItems": cap,
        }
    elif mechanism == "handles_timeline":
        actor_id = TWEET_SCRAPER_ACTOR
        run_input = {
            # D-01a (emenda G-1, 2026-09-14): o handle oficial do clube é @Atletico
            # (user_id 90676816, provado pelo payload do spike) — nunca @AtleticoMineiro.
            "twitterHandles": ["Atletico"],
            "tweetLanguage": "pt",
            "maxItems": cap,
        }
    else:
        raise ValueError(
            f"mecanismo X desconhecido: '{mechanism}' — opções: {', '.join(X_MECHANISMS)}"
        )
    return actor_id, run_input


def _now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def x_payload_to_canonical(item: dict, match_id: str, source_ctx: dict) -> dict:
    """Converte UM item do payload do actor X em um registro canônico.

    source_ctx: {source, post_id, post_url, run_id, actor_id, raw_ref, salt,
                 collected_at (opcional — default: agora UTC)}
    """
    author = item.get("author") or {}
    author_platform_id = author.get("id")
    salt = source_ctx.get("salt")

    author_hash_value = None
    if author_platform_id is not None:
        if salt:
            author_hash_value = author_hash(
                source_ctx.get("source", "x"), str(author_platform_id), salt
            )
        else:
            # nunca hashear sem salt — segue com None e loga (o CLI valida o salt)
            logger.warning(
                "salt ausente em source_ctx: author_hash fica None para autor %s",
                str(author_platform_id)[:4],
            )

    missing = [field for field in EXPECTED_FIELDS if item.get(field) is None]
    if missing:
        logger.warning(
            "payload do actor sem campos esperados %s — registro canônico segue com None",
            missing,
        )

    return {
        "comment_id": item.get("id"),
        "match_id": match_id,
        "source": source_ctx.get("source", "x"),
        "post_id": source_ctx.get("post_id"),
        "post_url": source_ctx.get("post_url"),
        "text_original": item.get("text"),
        "author_hash": author_hash_value,
        "created_at": item.get("createdAt"),
        "like_count": item.get("likeCount"),
        "is_reply": item.get("isReply"),
        "lang": item.get("lang"),
        "collected_at": source_ctx.get("collected_at") or _now_utc(),
        "run_id": source_ctx.get("run_id"),
        "actor_id": source_ctx.get("actor_id"),
        "raw_ref": source_ctx.get("raw_ref"),
    }
