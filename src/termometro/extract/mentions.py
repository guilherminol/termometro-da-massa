"""Linhas de menção: 1 comentário → N linhas, UMA por jogador distinto (PIPE-03, D-24/D-25).

Granularidade pinada por D-24: o `N` de "1 comentário → N menções" conta
JOGADORES distintos — "o Hulk hoje foi Hulk de verdade" gera 1 linha com 2
spans, nunca 2 linhas. `mention_id` é sha256("{comment_id}:{player_slug}")[:16]
(estilo `author_hash`; NUNCA sequencial — é a chave do cache de anotação silver
da Phase 3; re-extração determinística, Pitfall 8).

Cada linha carrega o COMENTÁRIO INTEIRO + spans (D-25): o sentimento sobre o
jogador ("Hulk bem demais, mas Scarpa sumiu" → +/−) só é resolvível com o
contexto todo; o span `[start, end)` recorta `text_original` diretamente —
válido porque o match roda sobre `fold` que preserva offsets (matching.py).
Flags: `ambiguous=True` se qualquer apelido casado pertence a perfil ambiguous
(D-20 — a decisão filme-vs-jogador é da ANOTAÇÃO, nunca do extrator);
`nao_pontuavel=True` para o bloco D-21 (técnico/árbitro/ídolo/rival).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import hashlib  # noqa: E402  (após o setdefault de PYTHONUTF8)

from termometro.extract.matching import fold  # noqa: E402


def mention_id(comment_id, player_slug: str) -> str:
    """SHA-256 de "{comment_id}:{player_slug}" truncado em 16 — determinístico (D-24).

    Mesma entrada → mesmo id em QUALQUER re-execução (o cache de anotação da
    Phase 3 depende disso). Nenhum uso de criptografia caseira — stdlib sha256,
    mesmo precedente de `stable_digest` (config.py) e `author_hash` (sanitize.py).
    """
    payload = f"{comment_id}:{player_slug}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def mentions_for_comment(corpus_row, matcher, aliases_index) -> list[dict]:
    """Extrai as linhas de menção de UM registro de corpus (D-24/D-25).

    `corpus_row`: linha do corpus (dict com `comment_id`, `match_id`, `source`,
    `text_original`, `text_norm`, `author_hash` — registro sem texto devolve
    lista vazia, nunca crash). `matcher`: padrão de `build_alias_matcher`;
    `aliases_index`: fold(alias normalizado) → {"slug", "ambiguous",
    "nao_pontuavel"} — fonte ÚNICA: configs/aliases.yaml via build_alias_index.

    Retorna NOVA lista de dicts (nunca muta a entrada), na ordem em que o
    primeiro span de cada jogador aparece no texto.
    """
    text = corpus_row.get("text_original") if hasattr(corpus_row, "get") else None
    if not text or matcher is None or aliases_index is None:
        return []
    folded = fold(text)
    por_slug: dict[str, dict] = {}
    for m in matcher.finditer(folded):
        # Chave do índice normalizada: o match pode conter run de whitespace
        # diferente do apelido original ("guilherme  arana" com 2 espaços).
        chave = " ".join(m.group(0).split())
        entrada = aliases_index.get(chave)
        if entrada is None:  # defensivo: matcher e índice nascem da mesma fonte
            continue
        slug = entrada["slug"]
        span = [m.start(), m.end()]
        linha = por_slug.get(slug)
        if linha is None:
            por_slug[slug] = {
                "mention_id": mention_id(corpus_row.get("comment_id"), slug),
                "comment_id": corpus_row.get("comment_id"),
                "match_id": corpus_row.get("match_id"),
                "source": corpus_row.get("source"),
                "player_slug": slug,
                "ambiguous": bool(entrada.get("ambiguous", False)),
                "nao_pontuavel": bool(entrada.get("nao_pontuavel", False)),
                "spans": [span],
                # Proveniência 1:1 com spans: a forma EXATA casada no texto
                # ("Hulk" vs "hulk") — o anotador vê o que gerou cada span.
                "matched_aliases": [text[m.start() : m.end()]],
                "text_original": text,  # D-25: o comentário inteiro viaja junto
                "text_norm": corpus_row.get("text_norm"),
                "author_hash": corpus_row.get("author_hash"),
            }
        else:
            linha["spans"].append(span)
            linha["matched_aliases"].append(text[m.start() : m.end()])
            # D-20: qualquer apelido casado do perfil ambiguous contamina a linha
            linha["ambiguous"] = linha["ambiguous"] or bool(
                entrada.get("ambiguous", False)
            )
    return list(por_slug.values())
