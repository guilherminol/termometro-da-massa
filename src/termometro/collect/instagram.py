"""Adapter: payload do actor Instagram → registro canônico (Pattern 2, COLETA-02).

MESMO contrato do adapter X (mesmas 15 colunas canônicas, mesmo desenho de
módulo) — fontes uniformes por D-01/D-07; o teste parametrizado compartilhado
(tests/test_adapters.py) prova a invariante coluna a coluna.

Parsing SCHEMA-TOLERANTE — payloads de actors de terceiros são dados não
confiáveis: campo ausente vira None + log; extras são ignorados sem crash.
O raw é gravado ANTES do parse (cache.py grava; este módulo só converte).

O handle do autor NUNCA vai para o canônico (D-10) — o registro canônico
carrega apenas author_hash (por PLATAFORMA: mesma pessoa no X e no IG tem
hashes diferentes); ownerUsername/ownerId vivem só no raw/sanitizado.

Run_input IG por post — G-2 (2026-09-15) escolheu o actor DEDICADO
(supreme_coder/instagram-comments-scraper, input-schema próprio: urls +
limitPerSource + scrapeReplies); o actor OFICIAL (directUrls + resultsType +
resultsLimit + addParentData) ficou como proveniência do piloto D-08.
is_reply é derivado do pai (parentCommentId) quando presente.

NOTA empírica (A4 confirmada/ajustada no piloto D-08, run
EZLLtrloGsGYZUrqS): o formato REAL do payload do actor oficial é — objeto
`owner` (username/profile_pic_url/id/full_name) + espelhos `ownerUsername`/
`ownerProfilePicUrl` no topo + conversa aninhada na lista `replies` +
`metaData` (shortcode do post). NÃO existe parentCommentId no formato atual;
o fixture do conftest carrega o payload REAL sanitizado e o mapeamento foi
ajustado SEM mudar o corpo dos testes compartilhados.
"""

import logging
import re
import time

from termometro.sanitize import author_hash

logger = logging.getLogger(__name__)

# Actor OFICIAL da Apify — usado no piloto D-08 (run EZLLtrloGsGYZUrqS) e
# proveniência do formato de payload capturado lá (objeto owner + replies).
# O piloto provou que o limite de ~15 comentários/post no plano Free é LIMITE
# DE PLANO (não login-wall) e que a escala por ele exigiria plano Starter
# (~US$19/mês) — por isso o G-2 o descartou para escala.
IG_OFFICIAL_ACTOR = "apify/instagram-scraper"

# Actor DEDICADO escolhido pelo USUÁRIO no gate G-2 (2026-09-15) —
# pay-per-event "Comment": USD 0,001/comentário no plano FREE e USD 0,0003 nos
# planos pagos (tieredEventPriceUsd, Store API 2026-09-15) + USD 0,0005 de
# actor-start por run. Condição do G-2: mini-spike de confiabilidade (run
# capitonado) ANTES da coleta em escala — docs/evidence/ig-pilot.md
# §"Mini-spike do dedicado — G-2".
IG_DEDICATED_ACTOR = "supreme_coder/instagram-comments-scraper"

# Default do IG após o G-2: dedicado.
IG_ACTOR = IG_DEDICATED_ACTOR

# Campos observáveis esperados do payload de comentário IG (A4 da research —
# pinados de verdade no piloto D-08).
EXPECTED_FIELDS = ("id", "text", "timestamp")

# Chaves candidatas que carregam o id do comentário PAI (variação entre
# actors/versões; addParentData é quem popula). Primeira presente vence.
_PARENT_ID_KEYS = ("parentCommentId", "parent_comment_id")
_PARENT_OBJECT_KEY = "parentComment"

# /p/<code>/, /reel/<code>/, /tv/<code> — shortcode do post (post_id canônico).
_IG_POST_URL_RE = re.compile(r"/(?:p|reel|tv)/([A-Za-z0-9_-]+)")


def ig_post_id_from_url(url: str) -> str | None:
    """Extrai o shortcode do post de uma URL /p|/reel|/tv (None se não casar —
    perfil de usuário NÃO é post)."""
    match = _IG_POST_URL_RE.search(url or "")
    return match.group(1) if match else None


def build_ig_run_input(post_url: str, cap: int) -> tuple[str, dict]:
    """Monta (actor_id, run_input) do IG por post no actor DEDICADO — SEMPRE
    com teto.

    Input-schema REAL do `supreme_coder/instagram-comments-scraper` (Store
    API, 2026-09-15; o schema do actor OFICIAL — directUrls/resultsType/
    resultsLimit/addParentData — vale só para ele): `urls` recebe a URL do
    post (post URLs SOMENTE), `limitPerSource` é o teto de comentários de
    1º nível POR URL (cap key reconhecida pelo wrapper de cache) e
    `scrapeReplies`/`repliesDepthLimit`/`maxRepliesPerComment` trazem a
    conversa aninhada com custo DETERMINÍSTICO — cada resposta também é um
    evento "Comment", então o pior caso por post é limitPerSource ×
    (1 + maxRepliesPerComment) itens (T-01-05).

    Semântica do teto vs actor oficial: limitPerSource NÃO conta respostas —
    a diferença fica documentada na evidência do mini-spike (cap do D-06 é
    distribuído pelo CLI como hoje; o teto ECONÔMICO por post é o dobro do
    limitPerSource com os defaults abaixo).
    """
    if cap < 1:
        raise ValueError("cap deve ser >= 1 — run sem teto é recusado (T-01-05)")
    return IG_ACTOR, {
        "urls": [post_url],
        "limitPerSource": cap,
        "scrapeReplies": True,
        "repliesDepthLimit": 1,
        "maxRepliesPerComment": 1,
    }


def extract_ig_replies(item: dict) -> list[dict]:
    """Respostas EMBUTIDAS na lista `replies` do comentário PAI — formato REAL
    do actor DEDICADO (G-2): o dataset traz só comentários de 1º nível como
    itens próprios; a conversa aninhada vem dentro do pai, com O MESMO schema
    + `parentCommentId` do pai + `depth` 1 (run EmKDBUf4S8pMkpSVm, escala
    01-04). O canônico trata cada resposta como registro INDIVIDUAL (passo do
    01-04 registrado em docs/evidence/ig-pilot.md §"Nuance is_reply no
    corpus") — cada resposta passa pelo MESMO `ig_payload_to_canonical`, que
    deriva is_reply=True do parentCommentId presente. Payloads sem a chave
    (variante addParentData do actor OFICIAL), com `replies` null/[] ou
    entradas não-dict ⇒ nada a achatar (schema-tolerante)."""
    if not isinstance(item, dict):
        return []
    replies = item.get("replies")
    if not isinstance(replies, list):
        return []
    return [reply for reply in replies if isinstance(reply, dict)]


def _author_platform_id(item: dict):
    """Id do autor do comentário (ownerId; fallback owner.id se vier objeto).
    Nunca o username — identidade canônica é só o hash (D-10)."""
    owner_id = item.get("ownerId")
    if owner_id:
        return owner_id
    owner = item.get("owner")
    if isinstance(owner, dict):
        return owner.get("id")
    return None


def _parent_comment_id(item: dict):
    """Id do comentário pai (primeira chave candidata presente), se houver."""
    for key in _PARENT_ID_KEYS:
        value = item.get(key)
        if value:
            return value
    parent = item.get(_PARENT_OBJECT_KEY)
    if isinstance(parent, dict):
        return parent.get("id")
    if isinstance(parent, str) and parent:
        return parent
    return None


def _is_reply(item: dict):
    """is_reply derivado do pai: presente e preenchido ⇒ True; presente e
    vazio ⇒ False; NENHUMA chave de pai no payload ⇒ None (desconhecido —
    schema-tolerante, mesmo tratamento do adapter X).

    Exceção do formato REAL (run EZLLtrloGsGYZUrqS, piloto D-08): todo item
    da conversa principal do actor oficial carrega a lista `replies` (null
    quando não tem respostas) — a PRESENÇA da chave marca comentário de
    1º nível por construção, então ⇒ False. Respostas vêm aninhadas dentro
    dessa lista (ou via parentCommentId na variante addParentData)."""
    for key in _PARENT_ID_KEYS:
        if key in item:
            return bool(item[key])
    if _PARENT_OBJECT_KEY in item:
        return bool(item[_PARENT_OBJECT_KEY])
    if "replies" in item:
        return False
    return None


def _now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def ig_payload_to_canonical(item: dict, match_id: str, source_ctx: dict) -> dict:
    """Converte UM item do payload do actor IG em um registro canônico.

    Mesmas 15 colunas do adapter X (invariante provada no teste compartilhado).
    source_ctx: {source, post_id, post_url, run_id, actor_id, raw_ref, salt,
                 collected_at (opcional — default: agora UTC)}
    """
    author_platform_id = _author_platform_id(item)
    salt = source_ctx.get("salt")

    author_hash_value = None
    if author_platform_id is not None:
        if salt:
            author_hash_value = author_hash(
                source_ctx.get("source", "instagram"),
                str(author_platform_id),
                salt,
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
        "source": source_ctx.get("source", "instagram"),
        "post_id": source_ctx.get("post_id"),
        "post_url": source_ctx.get("post_url"),
        "text_original": item.get("text"),
        "author_hash": author_hash_value,
        "created_at": item.get("timestamp"),
        "like_count": item.get("likesCount"),
        "is_reply": _is_reply(item),
        "lang": item.get("lang"),
        "collected_at": source_ctx.get("collected_at") or _now_utc(),
        "run_id": source_ctx.get("run_id"),
        "actor_id": source_ctx.get("actor_id"),
        "raw_ref": source_ctx.get("raw_ref"),
    }
