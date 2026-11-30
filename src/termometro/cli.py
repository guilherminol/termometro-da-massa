"""CLI termometro-collect — orquestração fina do Walking Skeleton (COLETA-03/04).

Caminho: matches.yaml → run_input POR post (unidade de cache, Pattern 1) →
collect_post (cache-first) → adapter → Parquet canônico (data/interim) →
espelho sanitizado (data/raw-sanitized) → ledger por run + audit trail no
bloco `collection:` do matches.yaml.

Um run_input por URL, sem batching entre posts; nenhuma descoberta de posts
no código (D-02). Toda a lógica vive nos módulos de serviço — aqui é só
parse de args, validação e orquestração.
"""

import argparse
import functools
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from termometro.annotate.client import MissingApiKeyError, build_client
from termometro.annotate.schema import load_annotator_config
from termometro.annotate.silver import CostCapExceeded, run_silver
from termometro.annotation_app.sampling import (
    GOLD_MANIFEST_NAME,
    GOLD_MATCH_DEFAULT,
    GOLD_POOLS_DEFAULT,
    GOLD_SEED,
    GOLD_SOURCE_DEFAULT,
    build_gold_manifest,
    build_gold_manifest_union,
)
from termometro.audit.funnel import aggregate_reports, compute_funnel, funnel_report
from termometro.audit.pilot_yield import audit_match
from termometro.aliases import build_alias_index, load_aliases, load_spam_config
from termometro.collect.cache import collect_post, read_run_meta
from termometro.collect.dedupe import dedupe_by_comment_id
from termometro.collect.instagram import (
    IG_ACTOR,
    build_ig_run_input,
    extract_ig_replies,
    ig_payload_to_canonical,
    ig_post_id_from_url,
)
from termometro.collect.x_twitter import (
    CANONICAL_COLUMNS,
    KAITO_ACTOR,
    X_MECHANISMS,
    build_x_run_input,
    tweet_id_from_url,
    x_payload_to_canonical,
)
from termometro.config import get_paths, get_settings, load_matches
from termometro.extract.matching import build_alias_matcher
from termometro.extract.mentions import mentions_for_comment
from termometro.preprocess import build_corpus
from termometro.sanitize import author_hash, normalize_keep, sanitize_text

logger = logging.getLogger(__name__)

# Actors default por fonte — X escolhido pelo usuário no gate G-1 (2026-09-14;
# docs/evidence/x-spike.md); IG escolhido pelo usuário no gate G-2 (2026-09-15):
# actor DEDICADO supreme_coder/instagram-comments-scraper, condição do
# mini-spike cumprida (docs/evidence/ig-pilot.md §"Mini-spike do dedicado").
DEFAULT_ACTORS = {
    "x": KAITO_ACTOR,
    "instagram": IG_ACTOR,
}

# Adapter por fonte (Pattern 2): AMBOS produzem as mesmas 15 colunas canônicas
# (invariante provada no teste parametrizado compartilhado, tests/test_adapters.py).
ADAPTERS = {"x": x_payload_to_canonical, "instagram": ig_payload_to_canonical}

# Fontes cujo dataset embute respostas no item do PAI (necessitam achatamento —
# passo do 01-04, docs/evidence/ig-pilot.md §"Nuance is_reply no corpus"): no
# IG do actor DEDICADO a conversa aninhada vem na lista `replies` do pai e cada
# resposta vira registro canônico INDIVIDUAL; o X (kaitoeasyapi) já entrega cada
# resposta como item próprio do dataset — nada a achatar.
EMBEDDED_REPLIES_SOURCES = frozenset({"instagram"})


def _post_id_from_url(source: str, url: str) -> str | None:
    """post_id canônico por fonte: tweet id no X, shortcode no IG."""
    if source == "x":
        return tweet_id_from_url(url)
    return ig_post_id_from_url(url)


def build_run_input(source: str, post_url: str, cap: int) -> dict:
    """run_input POR post — unidade de cache. SEMPRE com teto explícito (Pitfall 1).

    Montagem delegada ao adapter de cada fonte (fonte única): X usa o mecanismo
    vencedor do gate G-1 (`kaito_conversation`); o IG usa o schema do piloto
    D-08 (resultsType: comments + directUrls + resultsLimit).
    """
    if source == "x":
        _, run_input = build_x_run_input(post_url, cap)
        return run_input
    _, run_input = build_ig_run_input(post_url, cap)
    return run_input


def distribute_caps(total: int, n_posts: int) -> list[int]:
    """Teto D-06 distribuído em duas passadas (Pitfall 8): base total//n_posts,
    depois top-up com a sobra. Garante sum(caps) == total."""
    if n_posts < 1:
        raise ValueError("n_posts deve ser >= 1 para distribuir o teto")
    if total < 1:
        raise ValueError("teto total deve ser >= 1")
    base = total // n_posts
    caps = [base] * n_posts
    leftover = total - base * n_posts
    for i in range(leftover):
        caps[i] += 1
    assert sum(caps) == total, "distribuição de teto excedeu o teto total (Pitfall 8)"
    return caps


def write_canonical_parquet(records: list[dict], parquet_path: Path) -> Path:
    """Grava o Parquet canônico com EXATAMENTE as 15 colunas pinadas (na ordem)."""
    df = pd.DataFrame.from_records(records, columns=list(CANONICAL_COLUMNS))
    parquet_path = Path(parquet_path)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path)
    return parquet_path


def merge_canonical_corpus(records: list[dict], parquet_path: Path) -> list[dict]:
    """Une o corpus canônico NOVO com o EXISTENTE da mesma partida+fonte
    (Regressão do mini-spike G-2): re-executar a coleta com outro actor/run_input
    (nova cache key) NÃO pode perder os comentários dos runs anteriores — o
    audit trail do matches.yaml acumula por cache_key; o corpus acumula junto.
    Primeira ocorrência vence (dedupe por comment_id): registros já congelados
    prevalecem sobre os novos. Parquet inexistente ⇒ corpus novo dedupicado."""
    parquet_path = Path(parquet_path)
    if parquet_path.exists():
        existing = pd.read_parquet(parquet_path).to_dict("records")
        return dedupe_by_comment_id(existing + list(records))
    return dedupe_by_comment_id(records)


# Handle oficial do clube (D-01a, emenda G-1 de 2026-09-14): sujeito da pesquisa,
# mantido no espelho para rastreabilidade D-01/D-03 (mesma decisão das fixtures).
CLUB_HANDLE = "Atletico"

# Chaves que carregam handle/identidade de usuário em qualquer profundidade do
# payload — payloads REAIS do spike (01-02) provaram o vazamento em:
# entities.user_mentions.{screen_name,name}, reply_to_user_results.result.core,
# inReplyToUsername e expanded_url de mídia (extendedEntities). URLs embutem o
# handle do autor do conteúdo nas chaves _HANDLE_URL_KEYS. Payloads IG
# (apify/instagram-scraper, piloto D-08) carregam identidade em ownerUsername/
# fullName e em objetos owner aninhados (addParentData).
_IDENTITY_KEYS = frozenset({
    "userName", "screen_name", "inReplyToUsername", "name",
    "ownerUsername", "username", "fullName",
})
_HANDLE_URL_KEYS = frozenset({"url", "twitterUrl", "expandedUrl", "expanded_url"})
# 01-04 (escala ~1.4k itens, varredura pós-run): a URL de EXIBIÇÃO do X
# embute o handle de terceiros ("x.com/PelotaIQStats/…", "youtube.com/<handle>")
# — mesmo papel das chaves acima, então mesmo tratamento.
_HANDLE_URL_KEYS |= frozenset({"displayUrl", "display_url"})

# Bios/descrições de perfil (profile_bio.description, user.results.result.legacy)
# são TEXTO LIVRE que carrega @handles de terceiros — a máscara genérica é por
# CHAVE e não os alcança; 01-04 encontrou o vazamento em bio de autor de tweet
# citado e na bio de source_user de mídia. Todo valor sob estas chaves passa
# pelo sanitize_text (máscara @handle → @_anon, idempotente).
_FREE_TEXT_IDENTITY_KEYS = frozenset({"description", "bio", "profileBio"})

# --- contrato de privacidade do espelho (01-06, CR-02 — Gap 1 da verificação) --
# Um ÚNICO passe recursivo (_sanitize_node) visita TODO nó do payload aplicando
# as regras R1-R6; a máscara de handles coletados (R7/WR-03) roda como backstop
# no passe seguinte. Motivação (CR-01 reproduzido na 01-VERIFICATION): o
# sanizador até 01-05 verificava anonimização só na superfície @handle —
# ids numéricos estáveis de plataforma, nomes de exibição de terceiros e URLs
# reais de avatar/banner ficavam COMMITADOS nos 20 espelhos versionados.

# Chaves de id que identificam uma CONTA dentro de um objeto de autor. O `id`
# plano de tweet/comentário é id de CONTEÚDO e NUNCA é removido (R2 só alcança
# id_str/rest_id); dentro de um objeto de autor, qualquer das três identifica
# a conta e autoriza o colapso (R1).
_AUTHOR_ID_KEYS = ("id", "id_str", "rest_id")
# Chaves de HANDLE que tornam um dict um OBJETO DE AUTOR (colapso R1, regra 1
# do sketch CR-02: residuo só-handle = userName/screen_name/username).
# "name" fica fora de propósito: card/place também usam "name" (ex.: card
# "summary") e NÃO são autores — esses nomes são mascarados por R4, não
# colapsados. fullName/full_name são identidade de EXIBIÇÃO: contam para o
# colapso COM id, mas sozinhas não caracterizam resíduo só-handle.
_AUTHOR_HANDLE_KEYS = ("userName", "screen_name", "username", "ownerUsername")
_AUTHOR_IDENTITY_KEYS = _AUTHOR_HANDLE_KEYS + ("fullName", "full_name")
# R4 — nomes de exibição: máscara INCONDICIONAL (a máscara antiga, condicionada
# a `v in handles`, era inerte — nome de exibição ≠ handle quase sempre, CR-02).
# Inclui valores null (viram anon) e nomes estruturais de card/place
# (over-masking seguro, aceito pelo review).
_NAME_KEYS = ("name", "fullName", "full_name")
# R5 — imagens de perfil/banner removidas em QUALQUER profundidade (a remoção
# IG antiga não cobria payloads X: a coverPicture do autor citado com id
# embutido na URL morava aí — evidência Cruzeiro 0b49118e32a1). "avatar" é o
# container {image_url: pbs.twimg.com/profile_images/<id>/…} e "banner" o
# container {image_url: pbs.twimg.com/profile_banners/<id>/…} achados na
# regeneração 01-06 (vazamento da MESMA classe, sem chave profile_*);
# profile_pic_id e profile_image_shape são resíduos de identidade/estética do
# avatar — removidos junto (a varredura do plano exige zero para a classe).
_IMAGE_KEYS = frozenset({
    "profilePicture", "profilePictureHttps", "coverPicture", "coverPictureHttps",
    "profileBanner", "profileBannerHttps", "profile_banner_url",
    "profile_image_url", "profile_image_url_https", "profileImageUrl",
    "profilePicUrl", "ownerProfilePicUrl", "profile_pic_url",
    "avatar", "banner", "profile_pic_id", "profile_image_shape",
})
# R2 — variantes de id de CONTA (o gate de varredura exige zero para a classe;
# conversation_id_str e source_status_id_str são ids de CONTEÚDO — tweet — e
# permanecem, como o `id` plano).
_STRUCTURAL_ID_KEYS = ("id_str", "rest_id", "user_id_str", "source_user_id_str")
# D-01a: o sujeito da pesquisa sobrevive ao espelho — handle (as duas formas,
# X e IG são a mesma conta) e nome oficial.
_CLUB_HANDLES = frozenset({"atletico"})
_CLUB_NAMES = frozenset({"atlético", "atletico"})

# Handle embutido em URL de plataforma conhecida — 1º segmento do caminho
# ("x.com/<handle>/status/…", "youtube.com/<handle>"). A escala 01-04 provou
# handles que SÓ existem dentro de URL (entities.urls[].display_url) — sem a
# colheita abaixo eles nunca entram no conjunto conhecido e a máscara de URL
# não os troca. Segmentos estruturais NÃO são handles (denylist).
_URL_HANDLE_RE = re.compile(r"(?:x\.com|twitter\.com|youtube\.com)/([A-Za-z0-9_.]+)")
_URL_PATH_DENYLIST = frozenset({
    "status", "statuses", "watch", "hashtag", "search", "photo", "photos",
    "media", "i", "intent", "explore", "home", "notifications",
    "settings", "analytics", "shortlists", "dir",
    # WR-04 (01-06): segmentos estruturais reais que a lista antiga não cobria
    # — colhidos como "handle", corrompiam a URL na máscara
    # ("youtube.com/shorts/<id>" virava "youtube.com/anon/<id>").
    "web", "shorts", "embed", "clip", "live",
})


def _sanitize_free_text_identity(node, keep=frozenset()):
    """Sanitiza TEXTO LIVRE de identidade em qualquer profundidade (T-01-02,
    endurecimento da escala 01-04): bios de perfil carregam @handles de
    terceiros que nenhuma máscara por chave alcança. sanitize_text é
    idempotente — texto já mascarado não muda. Emenda D-22: o keep-set
    (handles de jogadores) sobrevive também nas bios."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in _FREE_TEXT_IDENTITY_KEYS and isinstance(value, str):
                node[key] = sanitize_text(value, keep=keep)
            else:
                _sanitize_free_text_identity(value, keep)
    elif isinstance(node, list):
        for value in node:
            _sanitize_free_text_identity(value, keep)
    return node


def _collect_user_handles(node, acc=None) -> set:
    """Recolhe TODO handle de usuário do payload, em qualquer profundidade.

    Formato do actor DEDICADO (G-2, run sdTub6wgkxVaRQhtK): `mentions` é uma
    lista de STRINGS (handles citados) — recolhida junto, para a máscara
    genérica conhecê-los ondequer que sobrevivam."""
    acc = set() if acc is None else acc
    if isinstance(node, dict):
        for k, v in node.items():
            if (
                k in ("userName", "screen_name", "inReplyToUsername",
                      "ownerUsername", "username")
                and isinstance(v, str) and v
            ):
                acc.add(v)
            elif k == "mentions" and isinstance(v, list):
                acc.update(m for m in v if isinstance(m, str) and m)
            elif k in _HANDLE_URL_KEYS and isinstance(v, str) and v:
                # colheita de URL (endurecimento 01-04): handle como 1º segmento
                # de plataforma conhecida — exceto segmentos estruturais e
                # 1-letra (junk tipo 'c' de youtube.com/c/<canal> corromperia
                # '.com' na máscara de substring)
                acc.update(
                    seg for seg in _URL_HANDLE_RE.findall(v)
                    if seg and len(seg) >= 2
                    and seg.lower() not in _URL_PATH_DENYLIST
                    and not seg.isdigit()
                )
            else:
                _collect_user_handles(v, acc)
    elif isinstance(node, list):
        for v in node:
            _collect_user_handles(v, acc)
    return acc


def _is_club_handle(value) -> bool:
    """D-01a: o handle do clube (@Atletico no X / atletico no IG) é a MESMA
    conta — handles são case-insensitive-únicos no X."""
    return isinstance(value, str) and value.strip().lower() in _CLUB_HANDLES


def _is_club_name(value) -> bool:
    """D-01a: o nome oficial do clube (Atlético/Atletico) sobrevive à máscara
    de nomes — sujeito da pesquisa (D-03)."""
    return isinstance(value, str) and value.strip().casefold() in _CLUB_NAMES


def _author_id_value(node):
    """Primeiro valor de id de CONTA presente no dict (id/id_str/rest_id) —
    None se nenhum. Valores vazios/estruturais não contam."""
    for key in _AUTHOR_ID_KEYS:
        value = node.get(key)
        if value is None or isinstance(value, (dict, list)):
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None


def _collapse_author(node, source: str, salt: str):
    """R1 — colapso de OBJETO DE AUTOR aninhado (contrato CR-02, 01-06):
    devolve o dict substituto ou None quando o nó não é objeto de autor.

    - dict com id de conta E chave de identidade → {"author_hash"} POR
      PLATAFORMA (D-10) — uniforme, inclusive o clube (um owner do clube com
      id colapsa como qualquer autor);
    - dict SÓ de handle (userName/screen_name/username/ownerUsername), sem
      nenhuma chave de id (resíduo só-handle) → {"anon": True} — exceto quando
      o único valor de identidade é o handle do CLUBE (D-01a): preservado como
      está;
    - dict com chave `text` NUNCA colapsa — tweet/comentário carrega conteúdo;
      o colapso é para os objetos de autor aninhados (author/owner/mentions/
      result/user_value…), não para o item raiz (is_root no _sanitize_node)."""
    if "text" in node:
        return None
    author_id = _author_id_value(node)
    if author_id is not None:
        tem_identidade = any(
            isinstance(node.get(k), str) and node.get(k).strip()
            for k in _AUTHOR_IDENTITY_KEYS
        )
        if tem_identidade:
            return {"author_hash": author_hash(source, str(author_id), salt)}
        return None
    tem_handle = any(
        isinstance(node.get(k), str) and node.get(k).strip()
        for k in _AUTHOR_HANDLE_KEYS
    )
    if tem_handle:
        valores_handle = [
            node.get(k) for k in _AUTHOR_HANDLE_KEYS
            if isinstance(node.get(k), str) and node.get(k).strip()
        ]
        if all(_is_club_handle(v) for v in valores_handle):
            return None  # D-01a: resíduo só-handle do clube preservado como está
        return {"anon": True}
    return None


def _owner_id_value(node):
    """Id de owner planar do nó ORIGINAL (ownerId no topo ou `owner.id`) —
    lido ANTES da recursão porque o processamento dos filhos já colapsa o
    owner dict (post-order) e o id se perde."""
    oid = node.get("ownerId")
    if oid is None:
        owner = node.get("owner")
        if isinstance(owner, dict):
            oid = owner.get("id")
    return oid


def _consolidate_owner(node, source: str, salt: str, oid) -> None:
    """Consolida a identidade PLANAR de comentário IG (ownerId/ownerUsername/
    fullName/username no topo do nó) no objeto `owner` — o mesmo papel do
    author object no X, então o mesmo destino (R1). Com id: owner vira
    {"author_hash"} e os espelhos planos são removidos — EXCETO a ownerUsername/
    username do CLUBE (D-01a: posição real de sobrevivência do handle — o post
    oficial carrega ownerUsername/ownerId/ownerFullName PLANOS no topo,
    evidência dc9bd8bdac2f). Sem id: nada a consolidar — a ownerUsername plana
    de fã fica para a máscara de handles coletados (→ anon)."""
    if oid is None or isinstance(oid, (dict, list)):
        return
    if isinstance(oid, str) and not oid.strip():
        return
    node["owner"] = {"author_hash": author_hash(source, str(oid), salt)}
    for key in ("ownerId", "ownerUsername", "fullName", "username"):
        if key not in node:
            continue
        if key in ("ownerUsername", "username") and _is_club_handle(node[key]):
            continue  # D-01a: handle plano do clube não é apagado
        node.pop(key, None)


def _sanitize_node(node, source: str, salt: str, is_root: bool = False, keep=frozenset()):
    """Passe recursivo ÚNICO do espelho (CR-02, 01-06) — substitui a recursão
    restrita de _anonymize_ig_owner (só replies/parentComment; o buraco
    latestComments do piloto IG morava aí) e o colapso de author só-do-topo.
    RED (TDD 02-02): `keep` (whitelist D-22) recebido e repassado na recursão;
    o comportamento whitelist-aware (texto, mentions) chega no GREEN. Visita
    TODO nó (dict e lista) aplicando, por regra:

    R1 colapso de autor aninhado por forma (_collapse_author);
    R2 remoção de ids estruturais remanescentes (id_str/rest_id e variantes de
       CONTA user_id_str/source_user_id_str) em qualquer profundidade — cobre
       card.user_refs_results.rest_id, binding_values.value.user_value.id_str,
       extendedEntities.media.id_str, legacy.user_id_str; ids de CONTEÚDO
       (id plano de tweet/comentário, conversation_id_str,
       source_status_id_str) NUNCA são removidos;
    R3 inReplyToUserId → author_hash da plataforma (id estável de terceiro →
       pseudônimo; o rastreio do clube fica por inReplyToUsername);
    R4 máscara incondicional de nomes (name/fullName/full_name → anon; null
       vira anon; nomes estruturais de card/place — over-masking aceito;
       clube preservado, D-01a);
    R5 remoção de imagens de perfil/banner em qualquer profundidade;
    R6 sanitize_text em todo valor string sob chave `text` (idempotente —
       cobre quoted_tweet.text e note_tweet…text) e em texto livre de
       identidade (bios); mentions citadas → anon.

    O item raiz do post/comentário NUNCA é objeto de autor para R1 (is_root);
    a máscara de handles coletados (R7/WR-03) é o passe seguinte, em
    _mask_user_handles. Vale SOMENTE dentro da geração do espelho — adapters e
    fluxo canônico/Parquet intocados.

    Emenda D-22 (02-02): `keep` é a whitelist de handles de jogadores
    (normalizada, derivada do aliases.yaml) — o texto livre (R6), as bios e a
    lista `mentions` ficam whitelist-aware: handle de jogador sobrevive,
    terceiro segue para a máscara/anon."""
    if isinstance(node, list):
        return [_sanitize_node(v, source, salt, keep=keep) for v in node]
    if not isinstance(node, dict):
        return node
    if not is_root:
        collapsed = _collapse_author(node, source, salt)
        if collapsed is not None:
            return collapsed
    # id planar de owner lido do nó ORIGINAL — os filhos são processados antes
    # (post-order) e o owner dict já sai colapsado; o id se perderia.
    oid = _owner_id_value(node)
    out = {}
    for key, value in node.items():
        if key in _IMAGE_KEYS:  # R5
            continue
        if key in _STRUCTURAL_ID_KEYS:  # R2
            continue
        if (
            key == "inReplyToUserId"  # R3
            and isinstance(value, (str, int))
            and str(value).strip()
        ):
            out[key] = {"author_hash": author_hash(source, str(value), salt)}
            continue
        if key in _NAME_KEYS and (value is None or isinstance(value, str)):  # R4
            out[key] = value if _is_club_name(value) else "anon"
            continue
        if key == "text" and isinstance(value, str):  # R6 (whitelist-aware, D-22)
            out[key] = sanitize_text(value, keep=keep)
            continue
        if key in _FREE_TEXT_IDENTITY_KEYS and isinstance(value, str):
            out[key] = sanitize_text(value, keep=keep)
            continue
        if key == "mentions" and isinstance(value, list):
            out[key] = [
                _mask_mention_string(m, keep) if isinstance(m, str) and m
                else _sanitize_node(m, source, salt, keep=keep)
                for m in value
            ]
            continue
        out[key] = _sanitize_node(value, source, salt, keep=keep)
    _consolidate_owner(out, source, salt, oid)
    return out


@functools.lru_cache(maxsize=1024)
def _url_handle_pattern(handle: str):
    """WR-03 (01-06): padrão de máscara de handle em URL — CASE-INSENSITIVE
    (handles são case-insensitive-únicos: coletado 'foo', a URL pode trazer
    'Foo') e ANCORADO AO SEGMENTO (só troca o handle como segmento de caminho
    de plataforma conhecida, com fronteira [/?] ou fim de string — sem
    corromper substrings alheias nem segmentos estruturais)."""
    return re.compile(
        rf"((?:x\.com|twitter\.com|youtube\.com)/){re.escape(handle)}(?=[/?]|$)",
        re.IGNORECASE,
    )


def _mask_user_handles(node, handles: frozenset):
    """Mascara handles de terceiros em qualquer profundidade (D-11, T-01-02):
    campo de identidade cujo valor é um handle conhecido → 'anon'; URL que
    embute handle → handle trocado por 'anon' APENAS como segmento de caminho
    (R7/WR-03, ver _url_handle_pattern). O handle do CLUBE é mantido (nunca
    entra no conjunto — exclusão na coleta, D-01a) e, com a emenda D-22, os
    handles de jogadores também não entram (subtração da whitelist em
    run_sanitized_mirror — identidade e segmento de URL do jogador
    sobrevivem)."""
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if isinstance(v, str) and k in _IDENTITY_KEYS and v in handles:
                out[k] = "anon"
            elif isinstance(v, str) and k in _HANDLE_URL_KEYS and handles:
                masked = v
                for h in handles:
                    masked = _url_handle_pattern(h).sub(r"\1anon", masked)
                out[k] = masked
            else:
                out[k] = _mask_user_handles(v, handles)
        return out
    if isinstance(node, list):
        return [_mask_user_handles(v, handles) for v in node]
    return node


def _mask_mention_string(m, keep) -> str:
    """D-22 na lista `mentions` (formato REAL do actor IG dedicado: handles
    como STRINGS sem @): whitelisted preserva a STRING original; terceiro vira
    'anon' (o valor do passe pré-emenda). Comparação case-insensitive, com e
    sem @ (mesma normalização da whitelist)."""
    return m if m.strip().lstrip("@").lower() in keep else "anon"


def whitelist_from_aliases(path=None) -> frozenset:
    """Whitelist D-22 — handles de jogadores derivados EXCLUSIVAMENTE do
    aliases.yaml (campo `handles` dos players, D-22/D-23: dicionário e
    sanitizador compartilham a MESMA verdade — nunca lista paralela no cli).
    Normalizada: lower-case, sem @ (normalize_keep).

    Schema-tolerante (D-22): aliases.yaml ausente/inválido ou nenhum `handles`
    preenchido → whitelist VAZIA + logger.warning, sem crash — o lado seguro
    da emenda é a máscara total (comportamento pré-D-22), nunca uma exceção
    que interrompa a geração do espelho."""
    try:
        aliases = load_aliases(path)
    except Exception as e:  # noqa: BLE001 — tolerância de schema: falha = vazio
        logger.warning(
            "whitelist D-22 indisponível (%s: %s) — máscara total de handles "
            "(lado seguro da emenda)", type(e).__name__, e,
        )
        return frozenset()
    handles = normalize_keep(
        h for player in aliases.players for h in player.handles
    )
    if not handles:
        logger.warning(
            "whitelist D-22 vazia — nenhum player com `handles` no aliases.yaml; "
            "todo @handle segue para a máscara canônica (comportamento pré-D-22)"
        )
    return handles


def run_sanitized_mirror(
    raw_file: Path | str,
    source: str,
    match_id: str,
    salt: str,
    sanitized_root: Path | str,
    keep_handles: frozenset | None = None,
) -> Path:
    """Espelho sanitizado do raw (D-11): TODO objeto de autor aninhado →
    author_hash, resíduos só-handle → {"anon": true} (clube preservado, D-01a),
    ids estruturais (id_str/rest_id) e imagens de perfil/banner removidos,
    nomes de terceiros mascarados e @handles de AUTORES mascarados no texto —
    em QUALQUER profundidade do payload (CR-02, 01-06). Grava
    raw-sanitized.jsonl + copia run_meta.json — sem PII, rastreável e
    versionável no git.

    Emenda D-22 (02-02 — reversibility: costly): os 3 passes de mascaramento
    ficam whitelist-aware NO MESMO caminho (Pitfall 3: emendar um só re-mascara
    o jogador nos outros) — (a) a frozenset de handles coletados subtrai a
    whitelist (identidade + segmento de URL), (b) o texto livre (R6/bios)
    recebe o keep-set e (c) a lista `mentions` preserva a string do jogador.
    `keep_handles=None` deriva a whitelist do aliases.yaml do repositório
    (fonte única, D-22/D-23) — carregada UMA vez por espelho, não por item.
    A assinatura de `author_hash` e o salt são INTOCADOS pela emenda."""
    raw_file = Path(raw_file)
    # D-22: whitelist UMA vez por espelho (não por item) — None deriva do
    # aliases.yaml do repositório (fonte única); explícito é normalizado.
    keep = (
        whitelist_from_aliases() if keep_handles is None
        else normalize_keep(keep_handles)
    )
    cache_dir = raw_file.parent.name
    out_dir = Path(sanitized_root) / source / match_id / cache_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "raw-sanitized.jsonl"
    with (
        raw_file.open("r", encoding="utf-8") as fin,
        out_file.open("w", encoding="utf-8") as fout,
    ):
        for line in fin:
            if not line.strip():
                continue
            item = json.loads(line)
            # Handles coletados do payload CRU (antes do passe R1-R6, que
            # consome as estruturas que os carregam). O handle do CLUBE é
            # excluído (D-01a), mantido como sujeito da pesquisa (D-01/D-03);
            # a whitelist D-22 (handles de jogadores) também — referência a
            # figura pública não é PII de autor. As DUAS formas do clube
            # (Atletico/atletico) são a mesma conta: handles do X são
            # case-insensitive-únicos e o handle IG oficial é 'atletico'
            # — e 'atletico.com.br' (domínio do clube) não pode ser desfigurado.
            handles = frozenset(
                _collect_user_handles(item)
                - {CLUB_HANDLE, CLUB_HANDLE.lower()}
                - keep
            )
            # Passe único recursivo (R1-R6): colapso de todo autor aninhado,
            # remoção de ids estruturais e imagens, máscara incondicional de
            # nomes e sanitize_text whitelist-aware em todo texto livre —
            # qualquer profundidade.
            sanitized = _sanitize_node(item, source, salt, is_root=True, keep=keep)
            # Backstop: máscara de handles coletados (valores sob chaves de
            # identidade → anon; URLs → segmento anon, WR-03) + bios de perfil
            # em texto livre (01-04). O keep-set JÁ NÃO ESTÁ no conjunto —
            # identidade e segmento de URL do jogador sobrevivem (D-22).
            sanitized = _mask_user_handles(sanitized, handles)
            sanitized = _sanitize_free_text_identity(sanitized, keep=keep)
            fout.write(json.dumps(sanitized, ensure_ascii=False) + "\n")
    meta_src = raw_file.parent / "run_meta.json"
    if meta_src.exists():
        shutil.copyfile(meta_src, out_dir / "run_meta.json")
    return out_file


def _update_collection_audit(
    matches_path: Path, match_id: str, source: str, entries: list[dict]
) -> None:
    """Preenche o bloco `collection:` do match no matches.yaml (audit trail).

    Entradas são dedupicadas por cache_key — re-execuções (hit) atualizam a
    entrada existente em vez de acumular duplicatas.
    """
    data = yaml.safe_load(matches_path.read_text(encoding="utf-8")) or {}
    for m in data.get("matches", []):
        if m.get("match_id") == match_id:
            coll = m.setdefault("collection", {})
            existing = coll.get(source) or []
            new_keys = {e.get("cache_key") for e in entries}
            merged = [e for e in existing if e.get("cache_key") not in new_keys]
            coll[source] = merged + list(entries)
            break
    matches_path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


def collect(
    argv: list[str] | None = None,
    client=None,
    paths=None,
    matches_file=None,
) -> int:
    """Entry point `[project.scripts]` termometro-collect.

    `client` e `paths`/`matches_file` são injetáveis — os testes usam o cliente
    simulado; a CLI real constrói ApifyClient(settings.apify_token).
    Retorna o código de saída (0 = ok).
    """
    parser = argparse.ArgumentParser(
        prog="termometro-collect",
        description=(
            "Coleta cache-first dos comentários de uma partida via Apify "
            "(raw imutável com match_id, Parquet canônico, raw sanitizado e ledger de custo)"
        ),
    )
    parser.add_argument("--match", required=True, help="match_id registrado no matches.yaml")
    parser.add_argument(
        "--source", required=True, choices=sorted(DEFAULT_ACTORS), help="plataforma de coleta"
    )
    parser.add_argument(
        "--post", default=None, help="URL específica do post (default: todos os posts da fonte)"
    )
    parser.add_argument(
        "--max-items", type=int, default=None,
        help="sobrescreve o teto total desta execução (default: limits.max_items_total, D-06)",
    )
    parser.add_argument(
        "--x-mechanism", default=None, choices=X_MECHANISMS,
        help="mecanismo post-scoped do X (default: kaito_conversation — vencedor do gate G-1)",
    )
    args = parser.parse_args(argv)

    paths = paths or get_paths()
    matches = matches_file or load_matches(paths.configs / "matches.yaml")
    record = next((m for m in matches.matches if m.match_id == args.match), None)
    if record is None:
        print(
            f"ERRO: match_id '{args.match}' não existe em configs/matches.yaml",
            file=sys.stderr,
        )
        return 2

    posts = [p for p in record.posts.get(args.source, []) if args.post is None or p.url == args.post]
    if args.post is not None and not posts:
        print(
            f"ERRO: post '{args.post}' não está registrado em posts.{args.source} "
            f"da partida '{args.match}' (D-02: cadastre a URL no matches.yaml)",
            file=sys.stderr,
        )
        return 2
    if not posts:
        print(
            f"ERRO: partida '{args.match}' não tem posts.{args.source} registrados "
            "(D-02: nenhuma descoberta automática — cadastre URLs no matches.yaml)",
            file=sys.stderr,
        )
        return 2

    total = args.max_items if args.max_items is not None else record.limits.max_items_total
    caps = distribute_caps(total, len(posts))

    settings = get_settings()
    if client is None:
        if not settings.apify_token:
            print(
                "ERRO: APIFY_TOKEN ausente no .env — coleta real exige token "
                "(requisição ao Apify seria recusada); testes injetam cliente simulado",
                file=sys.stderr,
            )
            return 2
        from apify_client import ApifyClient  # import real só no caminho real

        client = ApifyClient(settings.apify_token)
    if not settings.author_hash_salt:
        print(
            "ERRO: AUTHOR_HASH_SALT ausente no .env — a pseudonimização (D-10) "
            "exige um salt estável antes de qualquer coleta",
            file=sys.stderr,
        )
        return 2

    actor_id = DEFAULT_ACTORS[args.source]
    ledger_path = paths.logs_cost / "runs.jsonl"
    audit_entries: list[dict] = []
    all_records: list[dict] = []

    for post, cap in zip(posts, caps):
        if args.source == "x" and args.x_mechanism is not None:
            actor_id, run_input = build_x_run_input(post.url, cap, args.x_mechanism)
        else:
            run_input = build_run_input(args.source, post.url, cap)
        raw_file, cache_status = collect_post(
            client, actor_id, run_input, record.match_id, args.source,
            paths.data_raw, ledger_path=ledger_path,
        )
        meta = read_run_meta(raw_file)
        items = [
            json.loads(l)
            for l in raw_file.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        ctx = {
            "source": args.source,
            "post_id": _post_id_from_url(args.source, post.url),
            "post_url": post.url,
            "run_id": meta.get("run_id"),
            "actor_id": actor_id,
            "raw_ref": raw_file.relative_to(paths.root).as_posix(),
            "salt": settings.author_hash_salt,
        }
        records = [
            ADAPTERS[args.source](item, record.match_id, ctx) for item in items
        ]
        if args.source in EMBEDDED_REPLIES_SOURCES:
            # Achatamento das respostas embutidas (passo do 01-04): o MESMO
            # adapter converte cada resposta da lista `replies` (mesmo schema,
            # parentCommentId do pai ⇒ is_reply=True, author_hash próprio) e o
            # dedupe por comment_id absorve resposta já presente no corpus.
            for item in items:
                records.extend(
                    ADAPTERS[args.source](reply, record.match_id, ctx)
                    for reply in extract_ig_replies(item)
                )
        # Condição do G-1 (resposta 5): o corpus da PARTIDA (todos os posts da
        # fonte) é dedupicado por comment_id — o mesmo comentário pode voltar
        # em runs de posts diferentes. O Parquet é escrito UMA vez, após todos
        # os posts (antes: cada post sobrescrevia o arquivo só com os próprios
        # registros — corpus final da partida perdia os posts anteriores).
        all_records.extend(records)
        run_sanitized_mirror(
            raw_file, args.source, record.match_id, settings.author_hash_salt,
            paths.data_raw_sanitized,
        )
        audit_entries.append(
            {
                "cache_key": raw_file.parent.name,
                "post": post.url,
                "kind": post.kind,
                "run_id": meta.get("run_id"),
                "n_items": len(items),
                "usage_total_usd": meta.get("usage_total_usd"),
                # WR-01: proveniência REAL do cache (status devolvido por
                # collect_post) — nunca mais um literal fixado; o audit trail
                # do matches.yaml não pode contradizer o ledger de custo.
                "cached": cache_status == "hit",
            }
        )

    _update_collection_audit(
        paths.configs / "matches.yaml", record.match_id, args.source, audit_entries
    )
    if all_records:
        # distinct_ids == total_rows é a prova da condição do G-1 — imposta
        # aqui (fonte única: quem escreve o corpus passa pelo dedupe). O merge
        # com o corpus existente (runs anteriores da partida+fonte) garante
        # que re-coleta não regride o corpus (mesmo princípio do audit trail).
        final_records = merge_canonical_corpus(
            all_records,
            paths.data_interim / f"comments_{record.match_id}_{args.source}.parquet",
        )
        parquet_path = (
            paths.data_interim / f"comments_{record.match_id}_{args.source}.parquet"
        )
        write_canonical_parquet(final_records, parquet_path)
        print(
            f"coleta concluída: {record.match_id} [{args.source}] — "
            f"{len(posts)} post(s), {len(all_records)} itens coletados, "
            f"{len(final_records)} comentários distintos (dedupe por comment_id), "
            f"parquet em {parquet_path.relative_to(paths.root).as_posix()}"
        )
    return 0


def audit_yield(argv: list[str] | None = None, paths=None) -> int:
    """Entry point `[project.scripts]` termometro-audit-yield.

    Computa a taxa de comentários com menção da partida (lista provisória de
    aliases — Pattern 7) e aplica o gate do critério de sucesso 4:
    EXIT 1 quando a taxa < 5% (a pivô de estratégia documentada é condição
    de saída da fase). `paths` é injetável — os testes usam tmp_path.
    """
    parser = argparse.ArgumentParser(
        prog="termometro-audit-yield",
        description=(
            "Auditoria de yield do piloto: taxa de comentários com menção a "
            "jogador na partida (gate do critério de sucesso 4 — >= 5%)"
        ),
    )
    parser.add_argument("--match", required=True, help="match_id registrado no matches.yaml")
    parser.add_argument(
        "--source", default="x", choices=sorted(DEFAULT_ACTORS),
        help="plataforma do Parquet canônico a auditar (default: x)",
    )
    args = parser.parse_args(argv)

    paths = paths or get_paths()
    try:
        summary = audit_match(args.match, args.source, paths)
    except FileNotFoundError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 2

    report_dir = paths.logs_cost.parent / "audit"
    report_dir.mkdir(parents=True, exist_ok=True)
    # Relatório QUALIFICADO por fonte (correção 01-04, Regra 1): auditorias de
    # fontes diferentes da MESMA partida não podem se sobrescrever — o caminho
    # sem sufixo fazia o audit IG clobberar o report X (e vice-versa).
    report_path = report_dir / f"yield-{args.match}-{args.source}.json"
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    taxa_pct = f"{summary['taxa'] * 100:.2f}%"
    limiar_pct = f"{summary['limiar'] * 100:.2f}%"
    print(f"auditoria de yield — {summary['match_id']} [{summary['source']}]")
    print(
        f"com menção: {summary['n_com_mencao']}/{summary['n_total']} "
        f"→ taxa: {taxa_pct} (limiar {limiar_pct})"
    )
    print(f"relatório: {report_path.relative_to(paths.root).as_posix()}")
    if not summary["passou"]:
        print(
            "GATE REPROVADO: taxa de menção abaixo do limiar — a pivô de "
            "estratégia documentada é condição de saída da fase",
            file=sys.stderr,
        )
        return 1
    return 0


def preprocess(argv: list[str] | None = None, paths=None) -> int:
    """Entry point `[project.scripts]` termometro-preprocess (02-02).

    Constrói o corpus canônico `corpus_<match>_<source>.parquet` +
    `corpus_<match>_<source>.counters.json` a partir dos espelhos sanitizados
    (data/raw-sanitized) — o artefato canônico downstream (supersession dos
    comments_*.parquet do collect, T-02B-02). Contadores do funil por etapa no
    stdout (critério de sucesso 1 do ROADMAP). Exit codes: 0 ok, 1 identidade
    do funil violada (gate reprovado), 2 uso/espelho inexistente. `paths` é
    injetável — os testes usam tmp_path."""
    parser = argparse.ArgumentParser(
        prog="termometro-preprocess",
        description=(
            "Pré-processamento dos espelhos sanitizados → corpus canônico "
            "(16 colunas com text_norm) + contadores do funil por par"
        ),
    )
    parser.add_argument(
        "--match", default=None,
        help="match_id do par a construir (requer --source)",
    )
    parser.add_argument(
        "--source", default=None, choices=sorted(DEFAULT_ACTORS),
        help="fonte do par a construir (requer --match)",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="constrói o corpus de TODOS os pares match×source descobertos",
    )
    args = parser.parse_args(argv)

    if args.all and (args.match is not None or args.source is not None):
        parser.error("--all não combina com --match/--source")
    if not args.all and (args.match is None or args.source is None):
        parser.error("informe --match e --source juntos (ou --all para todos)")

    paths = paths or get_paths()
    refs = build_corpus.discover_mirrors(paths.data_raw_sanitized)

    if args.all:
        grupos: dict = {}
        for ref in refs:
            grupos.setdefault((ref["match_id"], ref["source"]), []).append(ref["file"])
    else:
        files = [
            ref["file"] for ref in refs
            if ref["match_id"] == args.match and ref["source"] == args.source
        ]
        if not files:
            print(
                f"ERRO: nenhum espelho em data/raw-sanitized para o par "
                f"'{args.match}' [{args.source}] — rode a coleta e "
                f"scripts/regenerate_sanitized_mirrors.py antes do pré-processamento",
                file=sys.stderr,
            )
            return 2
        grupos = {(args.match, args.source): files}

    try:
        spam_config = load_spam_config(Path(paths.configs) / "spam.yaml")
    except (FileNotFoundError, ValueError) as e:
        print(f"ERRO: spam.yaml indisponível/inválido: {e}", file=sys.stderr)
        return 2

    urls = build_corpus._post_url_index(paths)
    total_coletados = 0
    total_relevantes = 0
    try:
        for (match_id, source), files in sorted(grupos.items()):
            resumo = build_corpus.build_pair_corpus(
                source, match_id, files, paths.data_interim, spam_config,
                post_urls=urls,
            )
            total_coletados += resumo["coletados"]
            total_relevantes += resumo["relevantes"]
            descartes = " | ".join(
                f"{nome}={n}" for nome, n in resumo["descartes"].items() if n
            ) or "nenhum"
            print(
                f"corpus_{match_id}_{source}: coletados={resumo['coletados']} "
                f"relevantes={resumo['relevantes']} (descartes: {descartes}; "
                f"lang_ausente={resumo['lang_ausente']}) → "
                f"{resumo['parquet'].name}"
            )
    except ValueError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 1
    print(
        f"pré-processamento concluído: {len(grupos)} par(es), "
        f"Σ coletados={total_coletados}, Σ relevantes={total_relevantes}"
    )
    return 0


# --- 02-03: extração em escala sobre o corpus canônico (PIPE-03) --------------

# As 13 colunas do mentions parquet — EXATAMENTE estas, nesta ordem (D-24/D-25,
# contrato do plano 02-03). A coluna `lang` é completada APENAS pela
# extract_corpus, a partir da row do corpus lida (mentions_for_comment do
# 02-01 não a emite — esta camada é a dona do merge; IG sem campo vira None,
# D-16 schema-tolerante).
MENTION_COLUMNS = (
    "mention_id",
    "comment_id",
    "match_id",
    "source",
    "player_slug",
    "ambiguous",
    "nao_pontuavel",
    "spans",
    "matched_aliases",
    "text_original",
    "text_norm",
    "author_hash",
    "lang",
)


def _sans_nan(row: dict) -> dict:
    """Normaliza NaN → None em uma row lida de Parquet (limite Parquet → dict).

    O round-trip do Parquet devolve None como float('nan') (pandas 3 — Pitfall
    10) e NaN é truthy: sem esta normalização, um text_original/lang ausente
    vazaria como NaN para o extrator (fold crasharia) e para a coluna lang
    (D-16: ausente é None, nunca NaN). Nova dict — nunca muta a entrada."""
    return {
        k: (None if isinstance(v, float) and pd.isna(v) else v)
        for k, v in row.items()
    }


def extract_corpus(
    match_id, source, paths, matcher=None, aliases_index=None
) -> dict:
    """Corpus canônico → mentions_<match>_<source>.parquet (PIPE-03 em escala).

    Lê EXCLUSIVAMENTE `data/interim/corpus_<match_id>_<source>.parquet`
    (T-02C-02: o extrator NUNCA lê comments_*.parquet do collect — aqueles
    carregam handles de terceiros não mascarados e são superseded pelo 02-02;
    corpus ausente → FileNotFoundError nomeando o arquivo e o comando que o
    produz). Cada linha vira 0..N linhas de menção via mentions_for_comment
    (D-24: 1 linha por jogador×comentário, todos os spans; D-25: comentário
    inteiro viaja junto); a coluna `lang` é MERGEADA AQUI da row lida (None
    quando o registro IG não tem campo — D-16).

    matcher/aliases_index default: construídos UMA vez a partir do dicionário
    CONGELADO (load_aliases — fonte única, D-23); injetáveis para reuso pelo
    funil (02-03 Task 2) e pelos testes. mention_id é sha256 determinístico
    (Pitfall 8) — re-execução com o mesmo corpus e dicionário produz ids
    idênticos linha a linha, a chave do cache de anotação silver da Phase 3.
    Devolve o resumo {match_id, source, comentarios_lidos, mencoes, com_mencao,
    mencoes_ambiguas, mencoes_nao_pontuaveis, parquet}.
    """
    if matcher is None or aliases_index is None:
        aliases = load_aliases()
        aliases_index = build_alias_index(aliases)
        matcher = build_alias_matcher(aliases_index.keys())
    corpus_path = Path(paths.data_interim) / f"corpus_{match_id}_{source}.parquet"
    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus canônico não encontrado: {corpus_path} — rode "
            f"`uv run termometro-preprocess --match {match_id} --source {source}` "
            "antes da extração (o extrator lê SOMENTE o corpus do pré-processador, "
            "nunca comments_*.parquet do collect — T-02C-02)"
        )
    df = pd.read_parquet(corpus_path)
    linhas: list[dict] = []
    for row in df.to_dict("records"):
        row = _sans_nan(row)
        for linha in mentions_for_comment(row, matcher, aliases_index):
            linha["lang"] = row.get("lang")  # merge D-16 — dona da coluna
            linhas.append(linha)
    out_path = Path(paths.data_interim) / f"mentions_{match_id}_{source}.parquet"
    out = pd.DataFrame.from_records(linhas, columns=list(MENTION_COLUMNS))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path)
    return {
        "match_id": match_id,
        "source": source,
        "comentarios_lidos": len(df),
        "mencoes": len(linhas),
        "com_mencao": len({linha["comment_id"] for linha in linhas}),
        "mencoes_ambiguas": sum(1 for linha in linhas if linha["ambiguous"]),
        "mencoes_nao_pontuaveis": sum(1 for linha in linhas if linha["nao_pontuavel"]),
        "parquet": out_path,
    }


def discover_corpus_pairs(paths) -> list:
    """Pares (match_id, source) com corpus canônico em data/interim — derivados
    do NOME do arquivo corpus_<match_id>_<source>.parquet (o match_id é slug
    sem sublinhado — SLUG_RE — então o ÚLTIMO '_' separa a fonte)."""
    pares = []
    for f in sorted(Path(paths.data_interim).glob("corpus_*.parquet")):
        stem = f.name[len("corpus_"):-len(".parquet")]
        match_id, _, source = stem.rpartition("_")
        if match_id and source:
            pares.append((match_id, source))
    return pares


def extract(argv: list[str] | None = None, paths=None) -> int:
    """Entry point `[project.scripts]` termometro-extract (02-03, PIPE-03).

    Transforma o corpus canônico real em linhas de menção com spans:
    corpus_<match>_<source>.parquet → mentions_<match>_<source>.parquet sobre o
    dicionário congelado (D-23). Flags --match/--source individuais ou --all
    para todos os corpus descobertos; sumário por par no stdout
    (comentarios_lidos, mencoes, com_mencao, mencoes_ambiguas,
    mencoes_nao_pontuaveis). Exit codes: 0 ok, 2 corpus inexistente/uso
    inválido. `paths` é injetável — os testes usam tmp_path."""
    parser = argparse.ArgumentParser(
        prog="termometro-extract",
        description=(
            "Extração de menções sobre o corpus canônico (PIPE-03): "
            "corpus_<match>_<source>.parquet → mentions_<match>_<source>.parquet"
        ),
    )
    parser.add_argument(
        "--match", default=None,
        help="match_id do par a extrair (requer --source)",
    )
    parser.add_argument(
        "--source", default=None, choices=sorted(DEFAULT_ACTORS),
        help="fonte do par a extrair (requer --match)",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="extrai de TODOS os corpus_<match>_<source>.parquet descobertos",
    )
    args = parser.parse_args(argv)

    if args.all and (args.match is not None or args.source is not None):
        parser.error("--all não combina com --match/--source")
    if not args.all and (args.match is None or args.source is None):
        parser.error("informe --match e --source juntos (ou --all para todos)")

    paths = paths or get_paths()
    pares = (
        discover_corpus_pairs(paths) if args.all else [(args.match, args.source)]
    )
    if args.all and not pares:
        print(
            f"ERRO: nenhum corpus_<match>_<source>.parquet em "
            f"{Path(paths.data_interim)} — rode `uv run termometro-preprocess --all` "
            "antes da extração",
            file=sys.stderr,
        )
        return 2

    total_mencoes = 0
    try:
        for match_id, source in sorted(pares):
            resumo = extract_corpus(match_id, source, paths)
            total_mencoes += resumo["mencoes"]
            print(
                f"mentions_{match_id}_{source}: "
                f"comentarios_lidos={resumo['comentarios_lidos']} "
                f"mencoes={resumo['mencoes']} com_mencao={resumo['com_mencao']} "
                f"mencoes_ambiguas={resumo['mencoes_ambiguas']} "
                f"mencoes_nao_pontuaveis={resumo['mencoes_nao_pontuaveis']} → "
                f"{Path(resumo['parquet']).name}"
            )
    except FileNotFoundError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 2
    print(
        f"extração concluída: {len(pares)} par(es), Σ menções={total_mencoes}"
    )
    return 0


def funnel(argv: list[str] | None = None, paths=None) -> int:
    """Entry point `[project.scripts]` termometro-funnel (02-03, COLETA-05).

    Funil de cobertura por partida×fonte: coletados → relevantes → com menção
    (contadores RE-DERIVADOS dos espelhos com AS MESMAS funções do 02-02 — uma
    única lógica de contagem no repo; `pontuados` fica null até a Phase 5,
    ROADMAP critério 3). Relatórios `logs/audit/funnel-<match>-<source>.json`
    (anti-clobber 01-04); --all grava também `funnel-aggregate.json` com a soma
    por partida + resultado V/E/D do matches.yaml — o insumo da decisão D-27
    da partida held-out. Exit codes: 0 ok, 1 identidade do funil violada
    (NENHUM relatório gravado), 2 uso/espelho inexistente. `paths` é
    injetável — os testes usam tmp_path."""
    parser = argparse.ArgumentParser(
        prog="termometro-funnel",
        description=(
            "Funil de cobertura por partida×fonte (COLETA-05): coletados → "
            "relevantes → com menção (pontuados null até a Phase 5) — insumo "
            "da decisão D-27 da partida held-out"
        ),
    )
    parser.add_argument(
        "--match", default=None,
        help="match_id do par a auditar (requer --source)",
    )
    parser.add_argument(
        "--source", default=None, choices=sorted(DEFAULT_ACTORS),
        help="fonte do par a auditar (requer --match)",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="audita TODOS os pares match×source com espelho + grava o agregado",
    )
    args = parser.parse_args(argv)

    if args.all and (args.match is not None or args.source is not None):
        parser.error("--all não combina com --match/--source")
    if not args.all and (args.match is None or args.source is None):
        parser.error("informe --match e --source juntos (ou --all para todos)")

    paths = paths or get_paths()
    try:
        spam_config = load_spam_config(Path(paths.configs) / "spam.yaml")
    except (FileNotFoundError, ValueError) as e:
        print(f"ERRO: spam.yaml indisponível/inválido: {e}", file=sys.stderr)
        return 2

    refs = build_corpus.discover_mirrors(paths.data_raw_sanitized)
    if args.all:
        grupos: dict = {}
        for ref in refs:
            grupos.setdefault((ref["match_id"], ref["source"]), []).append(ref["file"])
        if not grupos:
            print(
                f"ERRO: nenhum espelho em {Path(paths.data_raw_sanitized)} — "
                "rode a coleta e scripts/regenerate_sanitized_mirrors.py antes "
                "do funil",
                file=sys.stderr,
            )
            return 2
    else:
        files = [
            ref["file"] for ref in refs
            if ref["match_id"] == args.match and ref["source"] == args.source
        ]
        if not files:
            print(
                f"ERRO: nenhum espelho em data/raw-sanitized para o par "
                f"'{args.match}' [{args.source}] — rode a coleta e "
                "scripts/regenerate_sanitized_mirrors.py antes do funil",
                file=sys.stderr,
            )
            return 2
        grupos = {(args.match, args.source): files}

    try:
        # Dicionário CONGELADO carregado UMA vez por run (mesma fonte do
        # termometro-extract — D-23; PROVISIONAL_ALIASES aposentado como fonte
        # de menção: o dicionário congelado manda).
        aliases = load_aliases()
        indice = build_alias_index(aliases)
        matcher = build_alias_matcher(indice.keys())
        reports = []
        for (match_id, source), files in sorted(grupos.items()):
            stages = compute_funnel(
                match_id, source, paths,
                spam_config=spam_config, matcher=matcher, aliases_index=indice,
            )
            funnel_report(match_id, source, paths, stages=stages)
            reports.append({
                "match_id": match_id, "source": source, "stages": stages,
            })
            descartes = " | ".join(
                f"{nome}={n}" for nome, n in stages["descartes"].items() if n
            ) or "nenhum"
            print(
                f"funnel-{match_id}-{source}: coletados={stages['coletados']} "
                f"relevantes={stages['relevantes']} "
                f"com_mencao={stages['com_mencao']} mencoes={stages['mencoes']} "
                f"(descartes: {descartes}; "
                f"lang_ausente={stages['lang_ausente']}; pontuados=null) → "
                f"funnel-{match_id}-{source}.json"
            )
        if args.all:
            agg = aggregate_reports(reports, Path(paths.configs) / "matches.yaml")
            report_dir = Path(paths.logs_cost).parent / "audit"
            report_dir.mkdir(parents=True, exist_ok=True)
            agg_path = report_dir / "funnel-aggregate.json"
            agg_path.write_text(
                json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(
                f"funil agregado por partida (insumo D-27) → {agg_path.name}"
            )
            for match_id, a in agg["por_partida"].items():
                print(
                    f"  {match_id} [{a['resultado']}]: "
                    f"coletados={a['coletados']} relevantes={a['relevantes']} "
                    f"com_mencao={a['com_mencao']} "
                    f"menções pontuáveis={a['mencoes_pontuaveis']}"
                )
    except ValueError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 1
    except FileNotFoundError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 2
    return 0


# --- 03-06: gold_set.parquet final (critério 1 do ROADMAP — RIGOR-02) ---------

# As 3 classes pontuáveis (D-26) — a quarta do domínio (sem_classe, D-21) é
# tratada à parte: julgada, nunca pontua.
CLASSES_PONTUAVEIS = frozenset({"positivo", "neutro", "negativo"})

# As 11 colunas do ARTEFATO FINAL do gold (plano 03-06) — EXATAMENTE estas,
# nesta ordem: a identidade da menção (5 colunas de menção do contrato 02-03),
# o rótulo julgado (label) e as flags/categorias que qualificam o julgamento
# (D-20 ambiguous, D-21 nao_pontuável, D-31 dificil), o conteúdo e os spans
# (D-25). Colunas de PROCESSO (annotated_at, seed_ordem, passada, ordem, lote,
# seed) ficam FORA — o gold_set é o que a Fase 4 consome, não o diário do app.
GOLD_SET_COLUMNS = (
    "mention_id",
    "comment_id",
    "match_id",
    "source",
    "player_slug",
    "label",
    "ambiguous",
    "nao_pontuavel",
    "dificil",
    "spans",
    "text_original",
)

GOLD_SET_NAME = "gold_set.parquet"

# Intervalo mínimo entre passadas do κ intra-rater (D-30: >= 1 semana).
INTERVALO_INTRA_MIN_DIAS = 7.0


def finalize_gold_set(paths) -> dict:
    """gold_manifest × gold_annotations (passada 1) → data/gold/gold_set.parquet
    (03-06, RIGOR-02/03): o artefato final do gold set — um rótulo humano às
    cegas POR MENÇÃO do manifest, com GOLD_SET_COLUMNS pinadas.

    Join 1:1 por mention_id (a chave determinística D-24). O órfão registrado
    da emenda D-36 (linha anotada fora do manifest) fica FORA — o parquet é o
    manifest julgado, não o diário do store. Identidade AFIRMADA antes de
    gravar (T-02C-01; violação → ValueError e NENHUM arquivo):
    - TODA menção do manifest tem exatamente 1 rótulo de passada 1 (primeiro-
      vence do store garante o 1:1 — duplicata é bug do store, nunca join);
    - label no domínio fechado LABEL_DOMAIN (D-26 + sem_classe D-21);
    - TODA nao_pontuável é sem_classe (D-21: julgada, nunca pontua);
    - sem_classe em PONTUÁVEL exige ambiguous: true (D-36/B: referente que
      escapa — julgamento legítimo do anotador, nunca erro silencioso).

    Determinística por construção: saída ordenada canonicamente por
    mention_id e annotated_at NÃO entra no artefato — re-execução regrava o
    MESMO parquet (behavior do plano). Gravação atômica (tmp .part +
    os.replace, mold _montar_manifest). Devolve o resumo {total, com_classe,
    sem_classe, parquet} para o stdout do CLI.
    """
    from termometro.annotation_app.store import GOLD_ANNOTATIONS_NAME, LABEL_DOMAIN

    manifest_path = Path(paths.data_gold) / GOLD_MANIFEST_NAME
    annotations_path = Path(paths.data_gold) / GOLD_ANNOTATIONS_NAME
    for p, nome, acao in (
        (manifest_path, GOLD_MANIFEST_NAME, "termometro-gold build"),
        (annotations_path, GOLD_ANNOTATIONS_NAME, "termometro-annotate-app (modo gold)"),
    ):
        if not p.exists():
            raise FileNotFoundError(
                f"{nome} não encontrado: {p} — rode `uv run {acao}` antes do "
                "finalize (o gold_set é o JOIN das duas peças, nunca re-deriva)"
            )

    man = pd.read_parquet(manifest_path)
    if man.empty:
        raise ValueError(
            f"manifest vazio (0 linhas): {manifest_path} — o gold_set nunca "
            "nasce de manifest vazio"
        )
    ann = pd.read_parquet(annotations_path)
    p1 = ann[ann["passada"].astype(str) == "1"]
    duplicados = sorted(
        set(p1["mention_id"][p1["mention_id"].duplicated()].astype(str))
    )
    if duplicados:
        raise ValueError(
            f"passada 1 com mention_id duplicado ({duplicados[:5]}…) — o store "
            "é primeiro-vence por (mention_id, passada): duplicata é bug do "
            "store, nunca input do finalize"
        )
    rotulos = {
        str(r["mention_id"]): str(r["label"])
        for r in p1.to_dict("records")
    }

    linhas = []
    sem_rotulo = []
    for row in man.to_dict("records"):
        mid = str(row["mention_id"])
        if mid not in rotulos:
            sem_rotulo.append(mid)
            continue
        linhas.append({**row, "label": rotulos[mid]})
    if sem_rotulo:
        raise ValueError(
            f"identidade do gold_set violada: {len(sem_rotulo)} menção(ões) do "
            f"manifest sem rótulo de passada 1 ({sem_rotulo[:5]}…) — o finalize "
            "exige cobertura 1:1 do manifest (violação → exit 1 sem arquivo)"
        )

    com_classe = sum(1 for l in linhas if l["label"] in CLASSES_PONTUAVEIS)
    sem_classe = sum(1 for l in linhas if l["label"] == "sem_classe")
    fora_dominio = sorted(
        str(l["mention_id"])
        for l in linhas
        if l["label"] not in CLASSES_PONTUAVEIS and l["label"] != "sem_classe"
    )
    if fora_dominio:
        raise ValueError(
            f"label fora do domínio fechado LABEL_DOMAIN em {len(fora_dominio)} "
            f"menção(ões) ({fora_dominio[:5]}…) — o gold_set não herda rótulo "
            "inválido do anotador"
        )
    nao_pont_com_classe = sorted(
        str(l["mention_id"])
        for l in linhas
        if bool(l.get("nao_pontuavel")) and l["label"] != "sem_classe"
    )
    if nao_pont_com_classe:
        raise ValueError(
            f"nao_pontuável COM classe em {len(nao_pont_com_classe)} menção(ões) "
            f"({nao_pont_com_classe[:5]}…) — D-21: julgada como sem_classe, "
            "nunca pontua"
        )
    sem_classe_plana = sorted(
        str(l["mention_id"])
        for l in linhas
        if l["label"] == "sem_classe"
        and not bool(l.get("nao_pontuavel"))
        and not bool(l.get("ambiguous"))
    )
    if sem_classe_plana:
        raise ValueError(
            f"sem_classe em pontuável NÃO-ambiguous em "
            f"{len(sem_classe_plana)} menção(ões) ({sem_classe_plana[:5]}…) — "
            "a emenda D-36/B exige ambiguous para o escape de referente: um "
            "sem_classe sem a flag é violação real, não julgamento"
        )
    if com_classe + sem_classe != len(linhas):
        raise ValueError(
            f"identidade do gold_set violada: {len(linhas)} linhas != "
            f"{com_classe} com classe + {sem_classe} sem_classe — parquet que "
            "não fecha não é gravado (T-02C-01)"
        )

    out = (
        pd.DataFrame.from_records(linhas)
        .sort_values("mention_id", kind="stable")
        .reset_index(drop=True)[list(GOLD_SET_COLUMNS)]
    )
    out_path = Path(paths.data_gold) / GOLD_SET_NAME
    tmp = out_path.with_name(out_path.name + ".part")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(tmp)
    os.replace(tmp, out_path)  # atômico: crash nunca deixa parquet parcial
    return {
        "total": len(out),
        "com_classe": com_classe,
        "sem_classe": sem_classe,
        "parquet": out_path,
    }


def gold(argv: list[str] | None = None, paths=None) -> int:
    """Entry point `[project.scripts]` termometro-gold (03-02, RIGOR-02).

    Subcomando `build`: mentions parquet(s) → data/gold/gold_manifest.parquet
    — ordem às cegas determinística (GOLD_SEED gravada no manifest), lotes de
    ~50 (protocolo §6) e subconjunto D-31 da 2ª passada estratificado SEM
    vazamento. Desde a emenda D-37 (2026-09-21) o held-out tem DUAS partidas e
    o DEFAULT (sem flags) constrói a UNIÃO dos pools do held-out inteiro —
    ida D-27 + volta inteira (X + instagram) — com UM shuffle global;
    --match/--source JUNTOS reproduzem um pool único (reprodutibilidade, mold
    D-27). Exit codes: 0 ok, 2 insumo ausente/vazio/uso inválido.

    Subcomando `finalize` (03-06): gold_manifest × gold_annotations (passada
    1) → data/gold/gold_set.parquet com GOLD_SET_COLUMNS pinadas e identidade
    AFIRMADA antes de gravar — o artefato final que a Fase 4 consome. Exit
    codes: 0 ok, 1 identidade violada (NENHUM arquivo), 2 insumo ausente.
    `paths` é injetável — os testes usam tmp_path."""
    parser = argparse.ArgumentParser(
        prog="termometro-gold",
        description=(
            "Gold set (RIGOR-02): build do manifest às cegas (união do "
            "held-out D-37) e finalize do gold_set.parquet (03-06)"
        ),
    )
    sub = parser.add_subparsers(dest="comando", required=True)
    p_build = sub.add_parser(
        "build",
        help=(
            "gera data/gold/gold_manifest.parquet (default: união do held-out "
            "D-37; --match/--source reproduzem um pool único)"
        ),
    )
    p_build.add_argument(
        "--match", default=None,
        help=(
            "match_id de UM pool — override de reprodutibilidade, exige "
            "--source junto (sem flags = união do held-out, D-37; pool "
            f"singular default: {GOLD_MATCH_DEFAULT})"
        ),
    )
    p_build.add_argument(
        "--source", default=None, choices=sorted(DEFAULT_ACTORS),
        help="fonte do pool singular do override (exige --match junto)",
    )
    sub.add_parser(
        "finalize",
        help=(
            "gera data/gold/gold_set.parquet (03-06): join manifest × "
            "annotations de passada 1 com identidade afirmada antes de gravar"
        ),
    )
    args = parser.parse_args(argv)

    paths = paths or get_paths()
    if args.comando == "finalize":
        try:
            resumo = finalize_gold_set(paths)
        except FileNotFoundError as e:
            print(f"ERRO: {e}", file=sys.stderr)
            return 2
        except ValueError as e:  # identidade violada → NENHUM arquivo gravado
            print(f"ERRO: {e}", file=sys.stderr)
            return 1
        print(
            f"gold_set final (03-06): {resumo['total']} menções julgadas "
            f"({resumo['com_classe']} com classe + {resumo['sem_classe']} "
            f"sem_classe) → {Path(resumo['parquet']).name}"
        )
        return 0

    # O override é o PAR completo ou nada: flag solta é uso inválido — nunca
    # um pool implícito (a emenda D-37 fez da união o default).
    if (args.match is None) != (args.source is None):
        parser.error(
            "--match e --source devem vir JUNTOS (sem flags = união do "
            "held-out inteiro, D-37)"
        )

    try:
        if args.match is None:
            resumo = build_gold_manifest_union(GOLD_POOLS_DEFAULT, GOLD_SEED, paths)
        else:
            resumo = build_gold_manifest(args.match, args.source, GOLD_SEED, paths)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 2
    if "pools" in resumo:
        print(
            f"gold manifest (união do held-out, D-37): {resumo['total']} menções "
            f"({resumo['pontuaveis']} pontuáveis + {resumo['nao_pontuaveis']} "
            f"nao_pontuáveis) | dificil={resumo['dificil']} | "
            f"segunda_passada={resumo['segunda_passada']} | "
            f"seed={resumo['seed']} → {Path(resumo['parquet']).name}"
        )
        for pool in resumo["pools"]:
            print(
                f"  - {pool['match_id']} [{pool['source']}]: "
                f"{pool['total']} menções "
                f"({pool['nao_pontuaveis']} nao_pontuáveis)"
            )
    else:
        print(
            f"gold manifest: {resumo['total']} menções "
            f"({resumo['pontuaveis']} pontuáveis + {resumo['nao_pontuaveis']} "
            f"nao_pontuáveis) | dificil={resumo['dificil']} | "
            f"segunda_passada={resumo['segunda_passada']} | "
            f"seed={resumo['seed']} → {Path(resumo['parquet']).name}"
        )
    return 0


def silver(argv: list[str] | None = None, paths=None, client=None) -> int:
    """Entry point `[project.scripts]` termometro-silver (03-03, PIPE-04).

    Runner silver de produção: rotula menções POR MENÇÃO com cache pela tupla
    COMPLETA (mention_id, model_id, prompt_version — D-24/D-34; re-execução com
    cache quente faz ZERO chamadas à API), ledger de custo por chamada em
    logs/cost/annotator-runs.jsonl (append-only, mold cost_ledger) e relatório
    de run em logs/audit/silver-run-<run_id>.json com a identidade
    rotuladas + pendentes + sem_classe == total afirmada antes de gravar.

    Flags: --match/--source JUNTOS (obrigatórios) OU --all para o modo TREINO
    em escala (03-05: itera os pares derivados dos mentions_*.parquet
    existentes EXCETO as partidas held-out — união D-37 excluída
    ESTRUTURALMENTE por HELD_OUT_MATCH_IDS; um --match held-out é RECUSADO com
    a regra D-27/D-37/§2); --limit N corta os pendentes (smoke/probe — não
    combina com --all); --relabel-all ZERA o cache (com backup .bak prévio —
    nunca apagar histórico) e re-rotula do zero — sem ela, um run com
    (model_id, prompt_version) diferente do cache existente é RECUSADO (regra
    STATE: nunca misturar anotador no meio do corpus). Menção nao_pontuável
    NUNCA chega ao prompt (D-21): sem_classe com ZERO chamadas.

    Exit codes: 0 ok, 1 violação de regra/identidade/cap (recusa de tupla ou
    de partida held-out D-27/D-37, CostCapExceeded), 2 insumo ausente/uso
    inválido. `paths` e `client` são injetáveis — os testes usam tmp_path e
    cliente falso (zero rede)."""
    parser = argparse.ArgumentParser(
        prog="termometro-silver",
        description=(
            "Runner silver (PIPE-04): menções → rótulos com cache pela tupla "
            "(mention_id, model_id, prompt_version), ledger de custo por "
            "chamada e guardrails do anotador"
        ),
    )
    parser.add_argument(
        "--match", default=None,
        help="match_id do par a rotular (requer --source)",
    )
    parser.add_argument(
        "--source", default=None, choices=sorted(DEFAULT_ACTORS),
        help="fonte do par a rotular (requer --match)",
    )
    parser.add_argument(
        "--all", action="store_true", dest="all",
        help=(
            "modo TREINO em escala (03-05): rotula TODOS os pares "
            "(match_id, source) derivados dos mentions_*.parquet existentes "
            "com a tupla corrente — as partidas held-out (união D-37: ida "
            "D-27 + volta) são excluídas ESTRUTURALMENTE (HELD_OUT_MATCH_IDS) "
            "e um --match held-out é RECUSADO (D-27/D-37/§2)"
        ),
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help=(
            "corta a janela às primeiras N pontuáveis do parquet (smoke/"
            "probe; HITs na janela contam — re-executar o mesmo comando com "
            "cache quente faz ZERO chamadas)"
        ),
    )
    parser.add_argument(
        "--relabel-all", action="store_true", dest="relabel_all",
        help=(
            "zera o cache silver e re-rotula do zero (exigido quando a tupla "
            "model_id+prompt_version da config difere da cache existente — "
            "regra STATE)"
        ),
    )
    args = parser.parse_args(argv)

    if args.all and (args.match is not None or args.source is not None):
        parser.error("--all não combina com --match/--source (mold extract)")
    if args.all and args.limit is not None:
        parser.error("--all não combina com --limit (a janela de probe é por par)")
    if not args.all and (args.match is None or args.source is None):
        parser.error("informe --match e --source juntos (ou --all para o treino em escala)")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit deve ser >= 1 quando informado")

    paths = paths or get_paths()
    if client is None:
        # guard de segredo no mold cli.py collect: recusa SEM logar valor
        # (T-01-01); import/construção real só no caminho real
        try:
            client = build_client(get_settings())
        except MissingApiKeyError as e:
            print(f"ERRO: {e}", file=sys.stderr)
            return 2
    try:
        cfg = load_annotator_config()
        if args.all:
            from termometro.annotate.silver import run_silver_all

            resumo = run_silver_all(cfg, client, paths, relabel_all=args.relabel_all)
        else:
            resumo = run_silver(
                args.match,
                args.source,
                cfg,
                client,
                paths,
                limit=args.limit,
                relabel_all=args.relabel_all,
            )
    except FileNotFoundError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 2
    except CostCapExceeded as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 1
    except ValueError as e:  # recusa de tupla/held-out / identidade violada
        print(f"ERRO: {e}", file=sys.stderr)
        return 1
    if args.all:
        print(
            f"silver --all (treino) run {resumo['run_id']}: "
            f"pares={resumo['pares']} chamadas={resumo['chamadas']} "
            f"hits={resumo['hits']} | rotuladas={resumo['rotuladas']} "
            f"pendentes={resumo['pendentes']} sem_classe={resumo['sem_classe']} "
            f"total={resumo['total']} | custo=US${resumo['custo_total_usd']:.6f}"
        )
        print(
            f"silver_match_ids: {resumo['silver_match_ids']} — disjunção com a "
            f"held-out (D-27/D-37) AFIRMADA no relatório"
        )
        for p in resumo["pools"]:
            st = p["stages"]
            print(
                f"  {p['match_id']} [{p['source']}]: total={st['total']} "
                f"rotuladas={st['rotuladas']} pendentes={st['pendentes']} "
                f"sem_classe={st['sem_classe']} chamadas={p['chamadas']} "
                f"custo=US${p['custo_total_usd']:.6f}"
            )
    else:
        print(
            f"silver {resumo['match_id']} [{resumo['source']}] run {resumo['run_id']}: "
            f"chamadas={resumo['chamadas']} hits={resumo['hits']} retries="
            f"{resumo['n_retries']} | rotuladas={resumo['rotuladas']} "
            f"pendentes={resumo['pendentes']} sem_classe={resumo['sem_classe']} "
            f"total={resumo['total']} | custo=US${resumo['custo_total_usd']:.6f} "
            f"truncados={resumo['truncados']}"
        )
    print(f"relatório: {Path(resumo['relatorio']).relative_to(paths.root)}")
    print(f"cache: {Path(resumo['cache']).relative_to(paths.root)}")
    return 0


# --- 03-04: métricas de concordância κ + gate do anotador (RIGOR-04) --------


def _gerar_pacote(paths) -> None:
    """Chama o gerador do pacote de decisão D-35 (gate κ reprovado).

    `scripts/generate_gate_decision.py` é OFFLINE e grava
    `docs/evidence/fase3-gate-kappa.md` a partir dos JSONs de auditoria —
    rodado como subprocesso com o Python da venv (o script insere src/ no
    sys.path, mold generate_heldout_decision.py). Falha do gerador NUNCA
    muda o veredito do gate (o exit 1 é do κ): avisa em stderr e indica o
    comando manual — nada some sem rastro.
    """
    script = Path(paths.root) / "scripts" / "generate_gate_decision.py"
    if not script.exists():
        print(
            f"AVISO: gerador do pacote D-35 não encontrado: {script} — rode "
            "`uv run python scripts/generate_gate_decision.py` depois de "
            "criá-lo (Task 2 do plano 03-04)",
            file=sys.stderr,
        )
        return
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.returncode != 0:
        if proc.stderr:
            print(proc.stderr, file=sys.stderr, end="")
        print(
            "AVISO: geração do pacote D-35 falhou — rode "
            "`uv run python scripts/generate_gate_decision.py` e investigue "
            "os insumos antes de apresentar o pacote ao dono",
            file=sys.stderr,
        )


def kappa(argv: list[str] | None = None, paths=None, cfg=None) -> int:
    """Entry point `[project.scripts]` termometro-kappa (03-04, RIGOR-04).

    Subcomando `piloto`: κ LLM-vs-gold do gate RIGOR-04 — join por
    mention_id entre o cache silver (tupla corrente, match_id ∈
    HELD_OUT_MATCH_IDS — ambas as partidas da união D-37, defensivo contra o
    crescimento do cache com treino no 03-05) e o gold annotations (passada
    1, pontuáveis). AFIRMA antes de computar: cada pool do held-out com
    relatório silver-run da tupla corrente e pendentes == 0 — run incompleto
    → exit 1 SEM κ (T-02C-01). `--gate` aplica o limiar por classe
    (GATE_KAPPA=0.75, NaN reprova): reprovado → exit 1 e chama o gerador do
    pacote de decisão D-35 (o pipeline PARA — a escolha é do DONO).
    Aprovado → exit 0 e NUNCA congela prompt_version por conta própria
    (congelamento é decisão registrada do dono, D-34/D-35).

    Subcomando `intra`: κ intra-rater (D-30) entre a 1ª e a 2ª passada do
    subconjunto D-31 no gold annotations, com κ global + por classe, n e o
    INTERVALO REAL entre passadas (usado no 03-06; aqui só precisa existir
    correto).

    Exit codes: 0 gate aprovado/relatório ok, 1 gate reprovado ou run
    incompleto ou identidade violada, 2 insumo ausente/uso inválido.
    `paths` e `cfg` são injetáveis — os testes usam tmp_path e config
    sintética (zero rede)."""
    parser = argparse.ArgumentParser(
        prog="termometro-kappa",
        description=(
            "Métricas de concordância κ do anotador (RIGOR-04): piloto "
            "LLM-vs-gold com gate por classe (>= 0.75, NaN reprova) e "
            "intra-rater 1ª vs 2ª passada (D-30)"
        ),
    )
    sub = parser.add_subparsers(dest="comando", required=True)
    p_piloto = sub.add_parser(
        "piloto",
        help=(
            "κ gold passada 1 vs silver corrente sobre o held-out (união "
            "D-37); --gate aplica o limiar por classe e chama o pacote D-35 "
            "quando reprova"
        ),
    )
    p_piloto.add_argument(
        "--gate",
        action="store_true",
        help=(
            "aplica o gate RIGOR-04 (κ por classe >= 0.75, NaN reprova): "
            "exit 1 + gerador do pacote D-35 quando reprova"
        ),
    )
    p_intra = sub.add_parser(
        "intra",
        help=(
            "κ intra-rater entre a 1ª e a 2ª passada do subconjunto D-31 "
            "(D-30; intervalo real entre passadas no relatório)"
        ),
    )
    p_aud = sub.add_parser(
        "auditoria",
        help=(
            "κ humano-vs-silver da auditoria RIGOR-05 (03-05): julgamentos "
            "do dono em silver_audit.parquet vs a fatia de TREINO do cache — "
            "κ global + por classe com n; algum κ < 0.75 → nota de reabertura "
            "D-35 antes do fine-tune"
        ),
    )
    p_aud.add_argument(
        "--audit",
        default=None,
        help=(
            "caminho alternativo do silver_audit.parquet (default: "
            "data/gold/silver/silver_audit.parquet)"
        ),
    )
    p_intra.add_argument(
        "--gold",
        default=None,
        help=(
            "caminho alternativo do gold annotations parquet (default: "
            "data/gold/gold_annotations.parquet)"
        ),
    )
    args = parser.parse_args(argv)

    paths = paths or get_paths()
    cfg = cfg or load_annotator_config()
    if args.comando == "piloto":
        return _kappa_piloto(args, paths, cfg)
    if args.comando == "auditoria":
        return _kappa_auditoria(args, paths, cfg)
    return _kappa_intra(args, paths)


def _kappa_auditoria(args, paths, cfg) -> int:
    """κ humano-vs-silver da auditoria RIGOR-05 (03-05): join por mention_id
    entre silver_audit.parquet (o julgamento do dono — lado A) e a fatia de
    TREINO do cache silver na tupla corrente (label_silver — lado B). Menção
    fora do κ (humano sem classe / sem par no cache) é CONTADA no
    alinhamento, nunca descartada silenciosamente (T-03D-03). O relatório é
    anti-clobber por tupla: kappa-auditoria-<model_id>@<prompt_version>.json.
    κ por classe < 0.75 NÃO muda o exit (o comando REPORTA): a reabertura do
    D-35 antes do fine-tune é decisão registrada do DONO (AI-SPEC §6)."""
    from termometro.annotate.kappa import GATE_KAPPA, kappa_report
    from termometro.annotate.prompt import instructions_hash
    from termometro.annotate.silver import (
        SEM_CLASSE,
        silver_audit_path,
        silver_cache_path,
    )
    from termometro.annotation_app.sampling import HELD_OUT_MATCH_IDS

    audit_path = Path(args.audit) if args.audit else silver_audit_path(paths)
    cache_path = silver_cache_path(paths)
    for p, nome, acao in (
        (audit_path, "silver_audit.parquet", "termometro-annotate-app (modo auditoria — RIGOR-05)"),
        (cache_path, "silver_labels.parquet", "termometro-silver --all"),
    ):
        if not p.exists():
            print(
                f"ERRO: {nome} não encontrado: {p} — rode `uv run {acao}` "
                "antes do κ auditoria",
                file=sys.stderr,
            )
            return 2

    audit = [_sans_nan(r) for r in pd.read_parquet(audit_path).to_dict("records")]
    if not audit:
        print(
            "ERRO: silver_audit.parquet vazio — nenhum julgamento do dono "
            "para o κ; audite a amostra no modo auditoria do mini-app",
            file=sys.stderr,
        )
        return 2

    cache = [_sans_nan(r) for r in pd.read_parquet(cache_path).to_dict("records")]
    silver_treino = {
        str(r["mention_id"]): str(r["label"])
        for r in cache
        if str(r.get("match_id")) not in HELD_OUT_MATCH_IDS
        and r.get("label") != SEM_CLASSE
    }

    humano = {
        str(r["mention_id"]): str(r["label_humano"])
        for r in audit
        if str(r.get("label_humano")) != SEM_CLASSE
    }
    fora_sem_classe = len(audit) - len(humano)
    comuns = sorted(set(humano) & set(silver_treino))
    sem_par_no_cache = len(humano) - len(comuns)
    pares = [
        {
            "mention_id": m,
            "lado_a": humano[m],       # lado A = o dono (o juiz)
            "lado_b": silver_treino[m],  # lado B = o LLM auditado
        }
        for m in comuns
    ]
    n_confirmar = sum(1 for r in audit if r.get("acao") == "confirmar")
    n_corrigir = sum(1 for r in audit if r.get("acao") == "corrigir")
    alinhamento = {
        "escopo": (
            "fatia de TREINO do cache (match_id ∉ HELD_OUT_MATCH_IDS — "
            "D-27/D-37); o piloto do gold já foi gateado no 03-04"
        ),
        "n_audit": len(audit),
        "humano_com_classe": len(humano),
        "humano_sem_classe_fora_do_kappa": fora_sem_classe,
        "sem_par_no_cache": sem_par_no_cache,
        "confirmar": n_confirmar,
        "corrigir": n_corrigir,
        "discordancias": n_corrigir,
    }
    try:
        rep = kappa_report(
            "auditoria",
            pares,
            {
                "model_id": cfg.model_id,
                "model_version": cfg.model_version,
                "prompt_version": cfg.prompt_version,
            },
            instructions_hash(),
            paths,
            alinhamento=alinhamento,
        )
    except ValueError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 1

    print(
        f"κ auditoria (RIGOR-05) — dono vs silver {cfg.model_id}@"
        f"{cfg.prompt_version} | n_pares={rep['n_pares']} pares alinhados "
        "por mention_id (só treino)"
    )
    print(f"κ global: {rep['kappa_global']:.4f}")
    for classe, k in rep["kappa_por_classe"].items():
        n = rep["n_por_classe"][classe]
        print(
            f"  κ {classe}: {k:.4f} (n humano={n['lado_a']}, n "
            f"silver={n['lado_b']})"
        )
    print(
        f"julgamentos: {n_confirmar} confirmar / {n_corrigir} corrigir | "
        f"fora do κ: {fora_sem_classe} sem classe + {sem_par_no_cache} sem par"
    )
    if not rep["passou"]:
        print(
            f"NOTA D-35: algum κ por classe < {GATE_KAPPA} — registrar error "
            "analysis e a NOTA de reabertura do D-35 ANTES do fine-tune "
            "(a Fase 4 não começa com essa nota viva sem decisão nova do "
            "dono; AI-SPEC §6)",
            file=sys.stderr,
        )
    print(f"relatório: {rep.get('relatorio')}")
    return 0


def _kappa_piloto(args, paths, cfg) -> int:
    """κ do piloto: held-out inteiro (união D-37), tupla corrente, gold p1."""
    # imports reais só no caminho do comando (mold cli.py — sklearn/openai
    # não sobem no import do cli para os outros comandos)
    from termometro.annotate.kappa import GATE_KAPPA, kappa_report
    from termometro.annotate.prompt import instructions_hash
    from termometro.annotate.silver import SEM_CLASSE, silver_cache_path
    from termometro.annotation_app.sampling import (
        GOLD_POOLS_DEFAULT,
        HELD_OUT_MATCH_IDS,
    )

    gold_path = Path(paths.data_gold) / "gold_annotations.parquet"
    manifest_path = Path(paths.data_gold) / "gold_manifest.parquet"
    cache_path = silver_cache_path(paths)
    for p, nome, acao in (
        (gold_path, "gold_annotations.parquet", "termometro-annotate-app (modo gold)"),
        (manifest_path, "gold_manifest.parquet", "termometro-gold build"),
        (cache_path, "silver_labels.parquet", "termometro-silver"),
    ):
        if not p.exists():
            print(
                f"ERRO: {nome} não encontrado: {p} — rode `uv run {acao}` "
                "antes do kappa piloto",
                file=sys.stderr,
            )
            return 2

    # (a) run COMPLETO do piloto AFIRMADO antes de qualquer κ (T-02C-01):
    # cada pool da união D-37 precisa de relatório silver-run da tupla
    # corrente com pendentes == 0 e identidade fechada — run com pendentes
    # não gera κ ("relatório que não fecha não é gravado").
    audit_dir = Path(paths.logs_cost).parent / "audit"
    relatorios = []
    for f in sorted(audit_dir.glob("silver-run-*.json")):
        try:
            relatorios.append((f, json.loads(f.read_text(encoding="utf-8"))))
        except json.JSONDecodeError:  # relatório truncado não bloqueia o join
            continue
    for match_id, source in GOLD_POOLS_DEFAULT:
        do_pool = [
            (f, r)
            for f, r in relatorios
            if r.get("match_id") == match_id
            and r.get("source") == source
            and (r.get("tupla") or {}).get("model_id") == cfg.model_id
            and (r.get("tupla") or {}).get("prompt_version") == cfg.prompt_version
        ]
        if not do_pool:
            print(
                f"ERRO: run incompleto — o pool {match_id} [{source}] não tem "
                f"relatório silver-run da tupla corrente ({cfg.model_id}@"
                f"{cfg.prompt_version}). Desde o 03-05 o runner silver RECUSA "
                f"partida held-out ({match_id} ∈ HELD_OUT_MATCH_IDS — D-27/"
                "D-37): completar o pool do piloto exige a reabertura do D-35 "
                "(decisão do dono), não um re-run do silver",
                file=sys.stderr,
            )
            return 1
        # O run corrente do pool é o ÚLTIMO POR MTIME — run_id é uuid e a
        # ordem alfabética do nome NÃO é cronológica: um run antigo com
        # pendentes sombreava o re-run limpo mais recente (caso real do
        # piloto v4 — 'f861…' > '7f13…' alfabético), derrubando o gate com o
        # cache já fechado (Rule 1, teste de regressão em test_kappa.py).
        do_pool.sort(key=lambda fr: fr[0].stat().st_mtime)
        st = do_pool[-1][1]["stages"]
        if int(st.get("pendentes") or 0) > 0:
            print(
                f"ERRO: run incompleto — {match_id} [{source}] tem "
                f"{st['pendentes']} menção(ões) pendente(s) no relatório "
                "silver-run; pendente é cache MISS: re-run do mesmo comando "
                "resolve antes de qualquer κ (partida held-out: o re-run é "
                "recusado desde o 03-05 — D-27/D-37; completa-se via reabertura "
                "do D-35)",
                file=sys.stderr,
            )
            return 1
        soma = (
            int(st.get("rotuladas") or 0)
            + int(st.get("pendentes") or 0)
            + int(st.get("sem_classe") or 0)
        )
        if soma != int(st.get("total") or -1):
            print(
                f"ERRO: run incompleto — identidade do silver-run de "
                f"{match_id} [{source}] violada: rotuladas + pendentes + "
                f"sem_classe ({soma}) != total ({st.get('total')})",
                file=sys.stderr,
            )
            return 1

    # (b) lado silver: cache do held-out na tupla CORRENTE (regra STATE —
    # nunca misturar anotador; o κ mede o anotador de produção)
    silver_rows = [
        _sans_nan(r) for r in pd.read_parquet(cache_path).to_dict("records")
    ]
    silver_held = [
        r for r in silver_rows if r.get("match_id") in HELD_OUT_MATCH_IDS
    ]
    tuplas_cache = {
        (r.get("model_id"), r.get("prompt_version")) for r in silver_held
    }
    if tuplas_cache != {(cfg.model_id, cfg.prompt_version)}:
        print(
            f"ERRO: cache silver do held-out com tupla {sorted(str(t) for t in tuplas_cache)} "
            f"!= config ({cfg.model_id}@{cfg.prompt_version}) — regra STATE: "
            "nunca misturar anotador no meio do corpus; re-rotule do zero "
            "(--relabel-all) antes do gate",
            file=sys.stderr,
        )
        return 1
    silver_com_classe = {
        str(r["mention_id"]): str(r["label"])
        for r in silver_held
        if r.get("label") != SEM_CLASSE
    }
    sem_classe_cache = sum(
        1 for r in silver_held if r.get("label") == SEM_CLASSE
    )

    # (c) lado gold: passada 1, pontuáveis, dentro do corpus do manifest
    manifest = pd.read_parquet(manifest_path)
    ids_gold_corpus = {str(m) for m in manifest["mention_id"]}
    gold = [_sans_nan(r) for r in pd.read_parquet(gold_path).to_dict("records")]
    gold_p1 = {
        str(r["mention_id"]): str(r["label"])
        for r in gold
        if str(r.get("passada")) == "1"
        and str(r.get("label")) != SEM_CLASSE
        and str(r.get("mention_id")) in ids_gold_corpus
    }
    gold_sem_classe_excluidos = sum(
        1
        for r in gold
        if str(r.get("passada")) == "1"
        and str(r.get("label")) == SEM_CLASSE
        and str(r.get("mention_id")) in ids_gold_corpus
    )

    # (d) join por mention_id — menção sem os dois lados é CONTADA, nunca
    # descartada silenciosamente (T-03D-03)
    comuns = sorted(set(gold_p1) & set(silver_com_classe))
    pares = [
        {
            "mention_id": m,
            "lado_a": gold_p1[m],       # lado A = gold humano (o juiz)
            "lado_b": silver_com_classe[m],  # lado B = LLM (tupla corrente)
        }
        for m in comuns
    ]
    alinhamento = {
        "held_out_match_ids": sorted(HELD_OUT_MATCH_IDS),
        "pools_held_out": [
            f"{m}[{s}]" for m, s in GOLD_POOLS_DEFAULT
        ],
        "cache_held_out_linhas": len(silver_held),
        "cache_sem_classe": sem_classe_cache,
        "silver_com_classe": len(silver_com_classe),
        "gold_passada1_pontuaveis": len(gold_p1),
        "gold_sem_classe_excluidos": gold_sem_classe_excluidos,
        "sem_par_no_gold": len(set(silver_com_classe) - set(gold_p1)),
        "sem_par_no_silver": len(set(gold_p1) - set(silver_com_classe)),
    }
    try:
        rep = kappa_report(
            "piloto",
            pares,
            {
                "model_id": cfg.model_id,
                "model_version": cfg.model_version,
                "prompt_version": cfg.prompt_version,
            },
            instructions_hash(),
            paths,
            alinhamento=alinhamento,
        )
    except ValueError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 1

    print(
        f"κ piloto — gold passada 1 vs silver {cfg.model_id}@"
        f"{cfg.prompt_version} | n_pares={rep['n_pares']} pares alinhados "
        "por mention_id"
    )
    print(f"κ global: {rep['kappa_global']:.4f}")
    for classe, k in rep["kappa_por_classe"].items():
        n = rep["n_por_classe"][classe]
        print(
            f"  κ {classe}: {k:.4f} (n gold={n['lado_a']}, n "
            f"silver={n['lado_b']})"
        )
    print(
        f"limiar por classe: {GATE_KAPPA} | veredito: "
        f"{'APROVADO' if rep['passou'] else 'REPROVADO'}"
    )
    print(f"alinhamento: {json.dumps(rep.get('alinhamento', {}), ensure_ascii=False)}")
    print(f"relatório: {rep.get('relatorio')}")
    if args.gate:
        if not rep["passou"]:
            print(
                "GATE REPROVADO: algum κ por classe < 0.75 (ou NaN) — o "
                "pipeline PARA (D-35): pacote de decisão gerado para o DONO "
                "(trocar model_id / novo prompt_version com re-piloto / "
                "aceitar com ressalva); nunca avançar para escala sem "
                "decisão registrada",
                file=sys.stderr,
            )
            _gerar_pacote(paths)
            return 1
        print(
            "GATE APROVADO: κ por classe >= 0.75 sem NaN — aguarda a "
            "decisão do DONO para CONGELAR prompt_version (nunca congelar "
            "antes do gate — D-34; a aprovação é checkpoint do dono)"
        )
    return 0


def _kappa_intra(args, paths) -> int:
    """κ intra-rater (D-30): 1ª vs 2ª passada do subconjunto D-31.

    03-06 (RIGOR-03): o relatório kappa-intra.json carrega no TOPO o
    intervalo REAL entre passadas (>= 7 dias — recusa caso contrário, defesa
    em profundidade), a limitação declarada de projeto individual
    (LIMITACAO_INTRA — McHugh 2012 / Abercrombie et al. 2023) e o warning
    embutido de κ global == 1.0 exato (memória do anotador, Pitfall 6)."""
    from datetime import datetime

    from termometro.annotate.kappa import (
        LIMITACAO_INTRA,
        kappa_global,
        kappa_report,
    )
    from termometro.annotate.prompt import instructions_hash
    from termometro.annotate.silver import SEM_CLASSE

    gold_path = (
        Path(args.gold)
        if args.gold
        else Path(paths.data_gold) / "gold_annotations.parquet"
    )
    if not gold_path.exists():
        print(
            f"ERRO: gold annotations não encontrado: {gold_path} — anote o "
            "gold no mini-app (modo gold) antes do κ intra",
            file=sys.stderr,
        )
        return 2
    gold = [_sans_nan(r) for r in pd.read_parquet(gold_path).to_dict("records")]
    p1 = {
        str(r["mention_id"]): r
        for r in gold
        if str(r.get("passada")) == "1"
    }
    p2 = {
        str(r["mention_id"]): r
        for r in gold
        if str(r.get("passada")) == "2"
    }
    if not p2:
        print(
            "ERRO: nenhuma 2ª passada no gold annotations — o κ "
            "intra-rater (D-30) compara a 1ª com a 2ª passada às cegas do "
            "subconjunto D-31; anote a 2ª passada no mini-app (modo "
            "2a_passada) antes de reportar",
            file=sys.stderr,
        )
        return 2

    comuns = sorted(set(p1) & set(p2))
    avaliaveis = [
        m
        for m in comuns
        if str(p1[m].get("label")) != SEM_CLASSE
        and str(p2[m].get("label")) != SEM_CLASSE
    ]
    pares = [
        {
            "mention_id": m,
            "lado_a": str(p1[m]["label"]),
            "lado_b": str(p2[m]["label"]),
        }
        for m in avaliaveis
    ]

    def _parse_ts(valor) -> "datetime | None":
        v = str(valor or "").strip()
        if v.endswith("Z"):
            v = v[:-1] + "+00:00"
        try:
            return datetime.fromisoformat(v)
        except ValueError:
            return None

    # Intervalo CANÔNICO entre as passadas (D-30) — o mesmo da verificação da
    # Task 1 do 03-06: primeiro rótulo da 2ª passada menos o primeiro da 1ª
    # DENTRO do subconjunto comum, em dias (float). É o número que o
    # kappa-intra.json carrega no TOPO (RIGOR-03) e o que o gate recusa.
    timestamps = [
        (_parse_ts(p1[m].get("annotated_at")), _parse_ts(p2[m].get("annotated_at")))
        for m in comuns
    ]
    t1_min = min((t1 for t1, _ in timestamps if t1 is not None), default=None)
    t2_min = min((t2 for _, t2 in timestamps if t2 is not None), default=None)
    intervalo_canonico = (
        (t2_min - t1_min).total_seconds() / 86400.0
        if t1_min is not None and t2_min is not None
        else None
    )
    # Defesa em profundidade (T-03F-03): intervalo < 7 dias NUNCA chega aqui
    # (a Task 1 do 03-06 bloqueia ANTES do dono anotar) — se chegar por
    # qualquer via, o subcomando RECUSA gerar o relatório (exit 1, sem
    # arquivo): κ intra com intervalo curto mede memória, não estabilidade.
    if comuns and (
        intervalo_canonico is None
        or intervalo_canonico < INTERVALO_INTRA_MIN_DIAS
    ):
        print(
            f"ERRO: intervalo entre passadas "
            f"{'não computável (annotated_at ausente/inválido)' if intervalo_canonico is None else f'{intervalo_canonico:.2f} dias'} "
            f"< {INTERVALO_INTRA_MIN_DIAS:.0f} dias (D-30) — o κ intra-rater "
            "só tem valor informativo com intervalo >= 1 semana; relatório "
            "NÃO gerado (defesa em profundidade — a Task 1 do 03-06 deveria "
            "ter bloqueado antes)",
            file=sys.stderr,
        )
        return 1

    intervalos = []
    for m in avaliaveis:
        t1 = _parse_ts(p1[m].get("annotated_at"))
        t2 = _parse_ts(p2[m].get("annotated_at"))
        if t1 is not None and t2 is not None:
            intervalos.append((t2 - t1).total_seconds() / 86400.0)
    alinhamento = {
        "passada1": len(p1),
        "passada2": len(p2),
        "comuns": len(comuns),
        "fora_do_kappa_sem_classe": len(comuns) - len(avaliaveis),
        "intervalo_dias": (
            {"min": min(intervalos), "max": max(intervalos)}
            if intervalos
            else None
        ),
    }
    # Pitfall 6 (memória do anotador): κ global == 1.0 EXATO em test-retest
    # é mais plausivelmente memória da 1ª passada do que estabilidade de
    # critério — o warning vai EMBUTIDO no relatório (nunca silenciado) e no
    # stderr, ao lado da limitação D-30.
    avisos = []
    if pares and kappa_global([p["lado_a"] for p in pares], [p["lado_b"] for p in pares]) == 1.0:
        avisos.append(
            "κ global == 1.0 exato — provável MEMÓRIA do anotador entre "
            "passadas, não estabilidade de critério (Pitfall 6); interpretar "
            "junto com a limitação declarada"
        )
    extras = {
        "intervalo_dias": intervalo_canonico,
        "limitacao": LIMITACAO_INTRA,
        "regra_intervalo": f"D-30: >= {INTERVALO_INTRA_MIN_DIAS:.0f} dias entre passadas",
        "avisos": avisos,
    }
    try:
        rep = kappa_report(
            "intra", pares, None, instructions_hash(), paths,
            alinhamento=alinhamento, extras=extras,
        )
    except ValueError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 1
    print(
        f"κ intra-rater (D-30) — 1ª vs 2ª passada | "
        f"n_pares={rep['n_pares']} pares"
    )
    print(f"κ global: {rep['kappa_global']:.4f}")
    for classe, k in rep["kappa_por_classe"].items():
        n = rep["n_por_classe"][classe]
        print(
            f"  κ {classe}: {k:.4f} (n 1ª={n['lado_a']}, n 2ª={n['lado_b']})"
        )
    intervalo = (rep.get("alinhamento") or {}).get("intervalo_dias")
    if intervalo:
        print(
            f"intervalo real entre passadas: min {intervalo['min']:.1f} dias, "
            f"max {intervalo['max']:.1f} dias (regra D-30: >= 7 dias)"
        )
    print(
        f"fora do κ (sem classe numa das passadas): "
        f"{(rep.get('alinhamento') or {}).get('fora_do_kappa_sem_classe')}"
    )
    for aviso in avisos:
        print(f"AVISO: {aviso}", file=sys.stderr)
    print("limitação: " + LIMITACAO_INTRA)
    print(f"relatório: {rep.get('relatorio')}")
    return 0


# --- 04-01: ladder de baselines (RIGOR-06/07 — um módulo, quatro degraus) -----


_DEGRAUS_ENTREGADORES = {
    "lexico": "04-03",
    "pretrained-zeroshot": "04-04",
    "finetuned": "04-04",
}


def ladder(argv: list[str] | None = None, paths=None) -> int:
    """Entry point `[project.scripts]` termometro-ladder (04-01, RIGOR-06/07).

    Degrau `llm-zeroshot`: avalia o PROFESSOR v4 congelado (tupla do gate
    D-35) contra o gold SEM NENHUMA chamada de rede — join
    data/gold/gold_set.parquet × data/gold/silver/silver_labels.parquet
    restrito às partidas held-out Santos (HELD_OUT_MATCH_IDS) por mention_id,
    escopo das 687 linhas COM classe do gold. As predições v4 sobre o held-out
    JÁ existem no cache — rodar de novo é ZERO gasto (D-43; nova chamada de
    LLM aqui é violação direta). Grava
    logs/audit/ladder-llm-zeroshot-<model_id>@<prompt_version>.json (mold
    kappa-*.json anti-clobber) com macro_f1, precisão/revocação/F1 por classe
    com n ao lado, matriz 3×3 na ordem LABELS, fatia dificil e distribuição
    de predições (RIGOR-07 degrau 3 — zero gasto; RIGOR-06).

    Os demais degraus são entregues por planos/comandos anteriores e
    RECUSADOS com exit 2 apontando o entregador: léxico → `termometro-lexico`
    (04-03, D-44); pré-treinado zero-shot e fine-tunado → 04-04 (parquets
    materializados pelo run — D-43). `todos` é o ladder comparativo COMPLETO
    deste plano (04-05): os 4 degraus pela MESMA avaliar() sobre as 687
    linhas com classe, relatório histórico logs/audit/ladder-todos-<ts>.json
    com veredito estrutural D-40 (margens por degrau + flag de empate com o
    professor ±0.02 — Pitfall 1) e a fatia dificil POR degrau.

    Exit codes: 0 ok, 1 identidade violada (join que não fecha, tupla
    misturada, mention_id duplicado — relatório que não fecha não é gravado,
    T-02C-01/T-03D-03), 2 insumo ausente ou uso inválido. `paths` é
    injetável — os testes usam tmp_path (zero rede, zero parquet real)."""
    parser = argparse.ArgumentParser(
        prog="termometro-ladder",
        description=(
            "Degraus do ladder de baselines (RIGOR-07) com o contrato de "
            "métricas ÚNICO da fase (RIGOR-06): macro-F1, P/R por classe, "
            "matriz 3×3 na ordem LABELS, fatia dificil sempre junto"
        ),
    )
    parser.add_argument(
        "--degrau",
        required=True,
        choices=["llm-zeroshot", "lexico", "pretrained-zeroshot", "finetuned", "todos"],
        help=(
            "degrau a avaliar: llm-zeroshot = professor v4 do CACHE silver "
            "(zero chamada de rede, D-43 — implementado NESTE plano); "
            "lexico = degrau léxico pt-BR (04-03, após o gate D-44 escolher "
            "o lexicon); pretrained-zeroshot = cardiffnlp zero-shot (04-04, "
            "predições vindas do Colab como parquet — D-43); finetuned = "
            "BERTimbau fine-tunado (04-04, predições do Colab); todos = "
            "ladder comparativo completo (04-05)"
        ),
    )
    args = parser.parse_args(argv)

    entregador = _DEGRAUS_ENTREGADORES.get(args.degrau)
    if entregador is not None:
        if args.degrau == "lexico":
            # 04-03 materializa o degrau 1 pelo comando próprio (D-44):
            # data/predictions/ladder-lexico.parquet + logs/audit/
            # ladder-lexico.json — a comparação entre os 4 degraus é do
            # --degrau todos (04-05); recusar aqui segue honesto
            parser.error(
                "degrau 'lexico' é materializado pelo comando "
                "`uv run termometro-lexico` (04-03, D-44) — o parquet e o "
                "relatório do degrau ficam em data/predictions/"
                "ladder-lexico.parquet e logs/audit/ladder-lexico.json; a "
                "comparação entre TODOS os degraus é do `--degrau todos` "
                "(04-05)"
            )
        parser.error(
            f"degrau '{args.degrau}' ainda não implementado — entregue pelo "
            f"plano {entregador} (interface completa desde já: este ramo é "
            "honesto, nunca silencioso)"
        )

    paths = paths or get_paths()
    if args.degrau == "todos":
        # 04-05: ladder comparativo completo + veredito estrutural D-40
        # (mold silver/ladder: import lazy, exit 0/1/2)
        try:
            from termometro.train.ladder import relatorio_ladder_todos

            report = relatorio_ladder_todos(paths)
        except FileNotFoundError as e:
            print(f"ERRO: {e}", file=sys.stderr)
            return 2
        except ValueError as e:  # escopo/alinhamento violado (Pitfall 10)
            print(f"ERRO: {e}", file=sys.stderr)
            return 1
        degraus = report["degraus"]
        ordem = sorted(degraus, key=lambda d: -degraus[d]["macro_f1"])
        ver = report["veredito_d40"]
        print(
            f"ladder todos (RIGOR-07): {len(degraus)} degraus × "
            f"n={report['escopo']} com classe do gold, MESMA avaliar() — "
            "ordenado por macro-F1"
        )
        for d in ordem:
            e = degraus[d]
            margem = (
                f" (margem do fine-tunado: {ver['margens'][d]:+.4f})"
                if d in ver["margens"]
                else " ← fine-tunado"
            )
            dif = e["fatia_dificil"]
            print(
                f"  {d}: macro_f1={e['macro_f1']:.4f} | "
                f"n_pred_sem_classe={e['n_pred_sem_classe']} | "
                f"fatia dificil n={dif['n']} "
                f"(avaliáveis {dif['n_com_classe']}, "
                f"macro_f1 {dif['macro_f1']:.4f}){margem}"
            )
        print(
            f"veredito D-40: fine-tunado venceu TODOS os degraus? "
            f"{'SIM' if ver['venceu_todos'] else 'NÃO'} | "
            f"por degrau: {ver['fine_tunado_venceu']} | "
            f"empate com o professor (±{ver['janela_empate']}): "
            f"{ver['empate_com_professor']} — decisão do dono no gate D-41 "
            "(04-06)"
        )
        print(f"relatório: {report['relatorio']}")
        return 0
    try:
        # import lazy (mold cli.py silver:1649-1664) — o pacote train nunca
        # carrega torch/transformers (D-42/D-43)
        from termometro.train.ladder import (
            predicoes_llm_zeroshot,
            relatorio_degrau,
        )

        y_true, y_pred, meta = predicoes_llm_zeroshot(paths)
        report = relatorio_degrau(
            args.degrau,
            y_true,
            y_pred,
            paths,
            tupla=meta["tupla"],
            gold_flags=meta["flags_dificil"],
            n_dificil_gold=meta["n_dificil_gold"],
        )
    except FileNotFoundError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 2
    except ValueError as e:  # identidade violada (T-02C-01/T-03D-03/D-35)
        print(f"ERRO: {e}", file=sys.stderr)
        return 1
    print(
        f"ladder {args.degrau}: n={report['n']} com classe do gold | "
        f"macro_f1={report['macro_f1']:.4f} | "
        f"fatia dificil n={report['fatia_dificil']['n']} "
        f"(avaliáveis {report['fatia_dificil']['n_com_classe']}) | "
        f"pred fora das classes={report['n_pred_sem_classe']}"
    )
    for classe, m in report["por_classe"].items():
        print(
            f"  {classe}: P={m['precision']:.4f} R={m['recall']:.4f} "
            f"F1={m['f1']:.4f} (n={m['support']})"
        )
    print(f"tupla do professor: {report['tupla']}")
    print(f"relatório: {report['relatorio']}")
    return 0


def lexico(argv: list[str] | None = None, paths=None) -> int:
    """Entry point `[project.scripts]` termometro-lexico (04-03, RIGOR-07
    degrau 1).

    Degrau LÉXICO do ladder com o lexicon ESCOLHIDO no gate D-44 (§DECIDIDO
    de docs/evidence/fase4-gate-d44-ladder.md: OpLexicon v3.x, PUCRS) e a
    regra §4 APROVADA COMO ESCRITA pelo dono (2026-11-04): janela do span
    sobre text_original lower com fronteiras de palavra; negação simples
    (não/nao/nunca/nem/ninguém) inverte o sinal; >0 → positivo, <0 →
    negativo; empate/janela sem termo → neutro; slang.yaml FORA (D-15).
    Grava data/predictions/ladder-lexico.parquet (colunas mention_id, pred —
    as MESMAS 687 linhas COM classe do gold; schema único consumido pelo
    --degrau todos do 04-05) e o relatório do degrau em
    logs/audit/ladder-lexico.json (mold ladder-llm-zeroshot: macro-F1,
    P/R/F1 por classe, matriz na ordem LABELS, fatia dificil SEMPRE junto).

    O lexicon vendorado é resolvido via configs/lexicon/PROVENANCE.yaml
    (fonte URL oficial + data + sha256 + licença + citação — rota
    citar-sem-redistribuir: arquivo FORA do git quando a licença não
    confirma redistribuição); ausente → exit 2 nomeando o vendor D-44.

    Predição é determinística e OFFLINE — nenhuma chamada de rede aqui (o
    download é passo único do vendor). Exit codes: 0 ok, 1 identidade
    violada (escopo/diversidade de mention_id — parquet que não fecha não é
    gravado), 2 insumo ausente (gold congelado ou lexicon vendorado).
    `paths` é injetável — os testes usam tmp_path (zero rede, zero parquet
    real)."""
    parser = argparse.ArgumentParser(
        prog="termometro-lexico",
        description=(
            "Degrau léxico do ladder (RIGOR-07 degrau 1, D-44): lexicon "
            "vendorado + regra §4 aprovada sobre as 687 menções com classe "
            "do gold — parquet no schema único + relatório auditável"
        ),
    )
    parser.parse_args(argv)

    paths = paths or get_paths()
    try:
        # import lazy (mold cli.py ladder/silver) — o pacote train nunca
        # carrega torch/transformers (D-42/D-43)
        from termometro.train.ladder import relatorio_degrau
        from termometro.train.lexicon import build_lexicon_predictions

        resumo = build_lexicon_predictions(paths)
        report = relatorio_degrau(
            resumo["degrau"],
            resumo["y_true"],
            resumo["y_pred"],
            paths,
            tupla=None,  # degrau sem tupla de anotador — ladder-lexico.json
            gold_flags=resumo["flags_dificil"],
            n_dificil_gold=resumo["n_dificil_gold"],
        )
    except FileNotFoundError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 2
    except ValueError as e:  # identidade violada (T-02C-01/T-03D-03)
        print(f"ERRO: {e}", file=sys.stderr)
        return 1
    dist = report["distribuicao_pred"]
    print(
        f"lexico ({resumo['arquivo_lexicon']}, {resumo['n_termos_lexicon']} "
        f"termos): n={report['n']} com classe do gold | "
        f"macro_f1={report['macro_f1']:.4f} | "
        f"neutro={dist.get('neutro', 0)} (taxa alta esperada num léxico "
        f"puro — §4, número honesto do piso) | "
        f"fatia dificil n={report['fatia_dificil']['n']} "
        f"(avaliáveis {report['fatia_dificil']['n_com_classe']})"
    )
    for classe, m in report["por_classe"].items():
        print(
            f"  {classe}: P={m['precision']:.4f} R={m['recall']:.4f} "
            f"F1={m['f1']:.4f} (n={m['support']})"
        )
    print(f"parquet: {resumo['parquet']}")
    print(f"relatório: {report['relatorio']}")
    return 0


def demo(argv: list[str] | None = None, paths=None) -> int:
    """Entry point `[project.scripts]` termometro-demo (04-05, PIPE-06).

    Demo do valor central do produto: seleciona os comentários mistos REAIS
    do gold por regra determinística (misto = comentário cujas menções COM
    classe carregam ≥ 2 classes distintas — sem_classe nunca pontua,
    D-20/D-21; mold sampling.py:464-472 com SEED_DEMO gravada), prioriza o
    canário Hulk + Scarpa com classes opostas quando existir (sem o par no
    gold real — Hulk é ex-jogador nao_pontuável, D-23 — o primeiro par
    positivo+negativo REAL é o destacado com RESSALVA registrada), resolve
    CADA menção com a predição do degrau fine-tunado (join por mention_id
    AFIRMADO — mention faltante é ValueError citando o checkpoint do 04-04)
    e grava docs/evidence/fase4-demo-mistos.md GERADO POR SCRIPT (mold
    held-out-decision.md — nenhum exemplo fabricado ou editado à mão).

    Flag: --degrau (default `finetuned` — o vencedor ESPERADO da barra D-40;
    o resultado real 0,4929 < professor 0,6576 está no pacote D-41 e a
    decisão é do dono no gate do 04-06).

    Exit codes: 0 ok, 1 identidade violada (join que não fecha — demo
    parcial é exemplo fabricado por omissão), 2 insumo ausente (gold
    congelado ou parquet de predição do ladder). `paths` é injetável — os
    testes usam tmp_path (zero rede, zero parquet real). Import lazy de
    termometro.train.demo: o pacote train NUNCA carrega torch/transformers
    (D-42/D-43)."""
    parser = argparse.ArgumentParser(
        prog="termometro-demo",
        description=(
            "Demo PIPE-06: comentários mistos REAIS do gold resolvidos POR "
            "MENÇÃO com as predições do degrau fine-tunado — doc gerado por "
            "script em docs/evidence/fase4-demo-mistos.md"
        ),
    )
    parser.add_argument(
        "--degrau",
        default="finetuned",
        choices=["finetuned"],
        help=(
            "degrau cujas predições resolvem as menções (default finetuned "
            "= BERTimbau fine-tunado do 04-04, o vencedor esperado da barra "
            "D-40)"
        ),
    )
    args = parser.parse_args(argv)

    paths = paths or get_paths()
    try:
        gold_path = Path(paths.data_gold) / "gold_set.parquet"
        pred_path = (
            Path(paths.data_predictions) / "ladder-finetuned.parquet"
        )
        if not gold_path.exists():
            raise FileNotFoundError(
                f"gold set não encontrado: {gold_path} — o demo consome o "
                "gold congelado (D-27/D-37); nada a re-derivar"
            )
        if not pred_path.exists():
            raise FileNotFoundError(
                f"parquet de predição ausente: {pred_path} — o demo resolve "
                "CADA menção com o degrau fine-tunado; traga o parquet do "
                "checkpoint do 04-04 (data/predictions/ladder-finetuned"
                ".parquet, 687 linhas; no runtime local: `uv run --with "
                "torch --with transformers==5.22.1 python "
                "scripts/d44_treino_local.py --infer`)"
            )
        # import lazy (mold cli.py ladder/lexico) — o pacote train nunca
        # carrega torch/transformers (D-42/D-43)
        from termometro.train.demo import (
            DOC_NAME,
            PRED_PARQUET_NAMES,
            SEED_DEMO,
            gerar_doc_demo,
            priorizar_canario,
            resolver_por_mencao,
            selecionar_mistos,
        )

        if PRED_PARQUET_NAMES[args.degrau] != pred_path.name:
            raise ValueError(f"degrau e parquet divergem: {args.degrau}")
        gold = pd.read_parquet(gold_path)
        df_mistos, resumo = selecionar_mistos(gold, seed=SEED_DEMO)
        df_mistos.attrs["resumo"] = resumo
        df_ordenado, canario = priorizar_canario(df_mistos)
        df_res = resolver_por_mencao(df_ordenado, pred_path)
        df_res.attrs["canario"] = canario
        df_res.attrs["degrau"] = args.degrau
        df_res.attrs["insumos"] = {"gold": gold_path, "pred": pred_path}
        destino = gerar_doc_demo(df_res, paths)
    except FileNotFoundError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 2
    except ValueError as e:  # join que não fecha (T-03D-03/T-02C-01)
        print(f"ERRO: {e}", file=sys.stderr)
        return 1
    can_id = df_res.attrs.get("canario", {}).get("comment_id")
    destaque = (
        "canário Hulk/Scarpa"
        if df_res.attrs.get("canario", {}).get("hulk_scarpa")
        else f"par oposto real (comment_id {can_id} — ressalva no doc)"
    )
    print(
        f"demo PIPE-06 ({args.degrau}): n_mistos={resumo['n_mistos']} "
        f"comentários / n_mencoes_mistos={resumo['n_mencoes_mistos']} "
        f"menções | seed {resumo['seed']} | destaque: {destaque} | "
        "acertos por menção nos mistos: "
        f"{int(df_res['acerto'].sum())}/{len(df_res)}"
    )
    print(f"doc gerado POR SCRIPT: docs/evidence/{DOC_NAME}")
    return 0


def train_build(argv: list[str] | None = None, paths=None) -> int:
    """Entry point `[project.scripts]` termometro-train-build (04-02, PIPE-05).

    Builder do dataset de treino do BERTimbau: executa a ORDEM CONTRATUAL de
    termometro.train.dataset.build_train_parquet sobre os insumos reais —
    silver congelado (v4, D-35) × mentions parquets — e grava em
    data/processed/: train-<model_version>.parquet + valid-<model_version>
    .parquet (unidade MENÇÃO com entrada span-marcada [ENT]..[/ENT], D-24/
    D-25, sem nenhum preprocessamento — D-12..14, BERTimbau cased) e
    train-spec-<model_version>.json (partidas EXATAS do split por grupo,
    seed, fator_cap, resumo do cap, pesos na ordem LABELS, contagens de
    descarte, sha256 dos DOIS parquets, p99 de palavras). Held-out (Santos,
    união D-37) FORA por assert estrutural — violação NUNCA grava arquivo
    (T-04B-01). Gravação atômica (tmp .part + os.replace — T-04B-05).

    Flag: --model-version sobrescreve o model_version de configs/train.yaml
    APENAS para experimentos (o default vem do train.yaml; o congelado é
    decisão do gate D-41 no 04-06) — o override passa pela MESMA validação
    pydantic (slug de diretório).

    Exit codes: 0 ok, 1 violação de regra/identidade (held-out no insumo,
    join que não fecha, partidas em dois lados, rótulo fora das 3 classes —
    dataset que não fecha não é gravado, T-02C-01), 2 insumo ausente (cache
    silver / mentions parquet — a mensagem nomeia o comando que o gera).
    `paths` é injetável — os testes usam tmp_path (zero rede, zero parquet
    real). Import lazy de termometro.train.dataset: o pacote train NUNCA
    carrega torch/transformers (D-42/D-43)."""
    parser = argparse.ArgumentParser(
        prog="termometro-train-build",
        description=(
            "Constrói o dataset de treino do BERTimbau (PIPE-05): silver × "
            "mentions → parquets treino/validação com entrada span-marcada, "
            "held-out fora por assert, cap só no treino e spec JSON com "
            "sha256 — o treino como artefato auditável e reprodutível"
        ),
    )
    parser.add_argument(
        "--model-version",
        default=None,
        help=(
            "sobrescreve o model_version do train.yaml APENAS neste run "
            "(experimentos; o default/congelado vem de configs/train.yaml — "
            "gate D-41); passa pela mesma validação pydantic"
        ),
    )
    args = parser.parse_args(argv)

    paths = paths or get_paths()
    try:
        from termometro.train.schema import TrainConfig, load_train_config

        cfg = load_train_config()
        if args.model_version:
            cfg = TrainConfig.model_validate(
                {**cfg.model_dump(), "model_version": args.model_version}
            )
        # import lazy (mold cli.py silver/ladder) — sem torch no import do
        # comando (D-42/D-43)
        from termometro.train.dataset import build_train_parquet

        resumo = build_train_parquet(cfg, paths)
    except FileNotFoundError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 2
    except ValueError as e:  # identidade violada / held-out / join aberto
        print(f"ERRO: {e}", file=sys.stderr)
        return 1
    cap = resumo["cap"]
    print(
        f"train-build {resumo['model_version']} (base {resumo['base_model']}): "
        f"treino={resumo['n_treino']} validação={resumo['n_validacao']} "
        f"(com classe {resumo['n_com_classe']}; descartes: sem_classe="
        f"{resumo['n_sem_classe_descartadas']}, nao_pontuavel="
        f"{resumo['n_nao_pontuaveis_descartadas']}, held_out_excluidas="
        f"{resumo['n_held_out_excluidas']} — Santos fora por código, "
        f"D-27/D-37) | seed {resumo['seed']} | fator_cap {resumo['fator_cap']}"
    )
    print(
        f"partidas treino ({len(resumo['partidas_treino'])}): "
        f"{resumo['partidas_treino']}"
    )
    print(
        f"partidas validação ({len(resumo['partidas_validacao'])}): "
        f"{resumo['partidas_validacao']} — disjunção held-out (D-27/D-37) "
        "AFIRMADA nos parquets e no spec"
    )
    print(
        f"cap ({'aplicado' if cap['cap_aplicado'] else 'não necessário'}): "
        f"dominante {cap['dominante']} | teto {cap['teto']:.2f} | "
        f"n por classe treino {resumo['n_por_classe']['treino']} | pesos "
        f"{ {c: round(w, 4) for c, w in resumo['pesos'].items()} }"
    )
    print(
        f"p99 palavras treino/validação: "
        f"{resumo['p99_palavras']['treino']}/{resumo['p99_palavras']['validacao']}"
        " (proxy local do max_len — truncamento REAL em tokens é medido no "
        "Colab, 04-04)"
    )
    print(
        f"treino: {resumo['arquivos']['treino']} | validação: "
        f"{resumo['arquivos']['validacao']} | spec: {resumo['arquivos']['spec']} "
        "(sha256 dos parquets no spec — re-executar regenera byte a byte)"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(collect())
