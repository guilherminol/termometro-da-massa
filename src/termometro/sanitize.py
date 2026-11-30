"""Pseudonimização determinística (D-10/D-11, Pattern 4).

FÓRMULAS EXATAS — trocá-las depois obriga regenerar TODOS os artefatos
derivados (o hash propaga para Parquets e raw sanitizado):

- author_hash = sha256("{platform}:{author_platform_id}:{salt}")[:16]
  O prefixo de plataforma separa X de IG (mesma pessoa → hashes diferentes).
- sanitize_text mascara menções a autores via HANDLE compilada: @handle → @_anon

O salt vive no `.env` (AUTHOR_HASH_SALT), é estável para sempre e NUNCA é
commitado — perder o salt força re-hash a partir do backup do raw (D-10).
Só stdlib hashlib.sha256 — nenhuma criptografia caseira.
"""

import functools
import hashlib
import re

# Padrão de handle compilado — constante exportada (usada por sanitização e testes).
HANDLE = re.compile(r"@[\w.]+")

# Máscara canônica que substitui todo @handle no sanitizado.
MASK = "@_anon"


def author_hash(platform: str, author_platform_id: str, salt: str) -> str:
    """SHA-256 saltado e truncado em 16 — determinístico por plataforma (D-10)."""
    if not salt:
        raise ValueError(
            "AUTHOR_HASH_SALT ausente/vazio — nunca hashear sem salt (D-10: o salt "
            "é estável para sempre, vive no .env e nunca é commitado)"
        )
    payload = f"{platform}:{author_platform_id}:{salt}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def normalize_keep(keep) -> frozenset:
    """Normaliza a keep-set D-22: lower-case, sem @, vazios fora.

    Handles são case-insensitive-únicos na plataforma (mesmo padrão do clube,
    D-01a) e a whitelist pode vir com '@' (formato do aliases.yaml) ou sem.
    """
    return frozenset(
        h.strip().lstrip("@").lower()
        for h in (keep or ())
        if isinstance(h, str) and h.strip().lstrip("@")
    )


@functools.lru_cache(maxsize=256)
def _keep_pattern(keep: frozenset) -> re.Pattern:
    """Padrão de máscara whitelist-aware (D-22): alternação NEGATIVE-LOOKAHEAD
    construída dos handles da keep-set (cada um escapado, comparação
    case-insensitive) — '@hulk' na keep-set NÃO é substituído; todo handle
    fora dela segue para a máscara canônica.

    O (?![\\w.]) interno exige que o handle da keep-set TERMINE ali: '@bernard'
    preservado não preserva '@bernardinho10' (fronteira de handle). O caso
    '@bernard.' (ponto final) continua mascarando COM o ponto — mesmo
    comportamento do padrão cru @[\w.]+ pré-emenda (simétrico para todos)."""
    alternation = "|".join(re.escape(h) for h in sorted(keep))
    return re.compile(rf"@(?!(?:{alternation})(?![\w.]))[\w.]+", re.IGNORECASE)


def sanitize_text(text: str, keep: frozenset = frozenset()) -> str:
    """Mascara menções a autores no texto: @handle → @_anon (mantém a forma).

    Emenda D-22 (2026-09, emenda ao D-10/D-11): a máscara canônica é de
    AUTORES de terceiros — NUNCA de referências a figuras públicas. Com
    `keep` não-vazio (whitelist de handles de jogadores, derivada do
    aliases.yaml congelado — D-23), o handle whitelisted sobrevive no texto
    e alimenta a extração de menções; todo o resto segue para @_anon.
    Sem `keep` o comportamento é EXATAMENTE o pré-emenda (nenhum chamador
    antigo muda). `text` None/vazio devolve a entrada como veio.
    """
    if not text:
        return text
    keep_norm = normalize_keep(keep)
    if not keep_norm:
        return HANDLE.sub(MASK, text)
    return _keep_pattern(keep_norm).sub(MASK, text)
