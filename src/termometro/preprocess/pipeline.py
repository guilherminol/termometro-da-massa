"""Pipeline espelho → corpus → menções → contadores do funil (COLETA-05, PIPE-02/03).

O caminho que o tracer prova ponta a ponta (plano 02-01 Task 1):

    registro do espelho sanitizado → record_to_corpus_row (15 colunas canônicas
    + text_norm) → extract_corpus_mentions (N linhas por jogador, D-24/D-25)
    → funnel_counters com a identidade coletados == relevantes + soma(descartes).

A identidade do funil é AFIRMADA EM CÓDIGO (ValueError, não assert sumido com
`python -O`) — é exatamente quando o usuário for usá-la para a decisão D-27
(partida held-out) que ela não pode mentir (Pitfall 6).

`lang_ausente` conta registros MANTIDOS por D-16 (IG sem campo lang) —
sub-contagem de relevantes, fica FORA da soma de descartes (contrato herdado
pelo counters.json do 02-02 e pelos relatórios do 02-03).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import logging  # noqa: E402  (após o setdefault de PYTHONUTF8)

from termometro.collect.dedupe import dedupe_by_comment_id  # noqa: E402
from termometro.collect.x_twitter import CANONICAL_COLUMNS  # noqa: E402
from termometro.extract.mentions import mentions_for_comment  # noqa: E402
from termometro.preprocess import filters  # noqa: E402
from termometro.preprocess.normalize import normalize_text  # noqa: E402

logger = logging.getLogger(__name__)

# O corpus herda as 15 colunas canônicas pinadas (x_twitter.py) e adiciona
# text_norm — EXATAMENTE estas 16, nesta ordem (Parquet do 02-02).
CORPUS_COLUMNS = tuple(CANONICAL_COLUMNS) + ("text_norm",)

# Os 5 contadores nomeados de descarte — toda saída do funil os traz (0 quando
# nada caiu naquele filtro), para o counters.json do 02-02 ter schema estável.
NAMED_DROPS = (
    "dedupe_comment_id",
    "near_dup_autor_texto",  # D-18 — filtro entra no 02-02; contador já existe
    "sem_texto_utilizavel",  # D-19
    "lang_nao_pt",           # D-16
    "spam_promocional",      # D-17 — filtro entra no 02-02; contador já existe
)


def record_to_corpus_row(record: dict, source: str, match_id: str) -> dict:
    """Registro (pós-adapter, formato canônico) → linha de corpus + text_norm.

    Carimba `source` e `match_id` dos argumentos (autoridade do chamador — o
    espelho não carrega o match), replica as 15 colunas canônicas tolerante a
    campo ausente (None + logger.warning, sem crash — herda x_twitter.py) e
    computa `text_norm = normalize_text(text_original)`. NUNCA muta a entrada.
    """
    get = record.get if hasattr(record, "get") else (lambda _k: None)
    ausentes = [
        coluna
        for coluna in CANONICAL_COLUMNS
        if coluna not in ("source", "match_id") and get(coluna) is None
    ]
    if ausentes:
        logger.warning(
            "registro do espelho sem campos esperados %s — linha de corpus segue "
            "com None (tolerância a schema herdada dos adapters)",
            ausentes,
        )
    linha = {coluna: get(coluna) for coluna in CANONICAL_COLUMNS}
    linha["source"] = source
    linha["match_id"] = match_id
    linha["text_norm"] = normalize_text(get("text_original"))
    return linha


def extract_corpus_mentions(corpus_rows, matcher, aliases_index) -> list[dict]:
    """N linhas de menção para TODO o corpus (achatado, ordem dos comentários)."""
    linhas: list[dict] = []
    for linha in corpus_rows:
        linhas.extend(mentions_for_comment(linha, matcher, aliases_index))
    return linhas


def funnel_counters(
    coletados: int,
    descartes: dict[str, int],
    relevantes: int,
    lang_ausente: int = 0,
    com_mencao: int = 0,
    mencoes: int = 0,
    mencoes_ambiguas: int = 0,
    mencoes_nao_pontuaveis: int = 0,
) -> dict:
    """Monta o dicionário do funil e AFIRMA a identidade (COLETA-05, Pitfall 6).

    Identidade: `coletados == relevantes + soma(descartes)` — cada registro
    descartado cai em EXATAMENTE UM contador (primeiro filtro na ordem pinada
    dedupe → near-dup → sem-texto → lang → spam reivindica o drop).
    `lang_ausente` é sub-contagem de MANTIDOS (D-16) e NÃO entra na soma.
    `pontuados` fica None até a Phase 5 popular (ROADMAP, critério 3).
    """
    drops = {nome: int(descartes.get(nome, 0)) for nome in NAMED_DROPS}
    extraneous = sorted(set(descartes) - set(NAMED_DROPS))
    if extraneous:
        raise ValueError(
            f"contador de descarte desconhecido: {extraneous} — todo descarte "
            f"usa um dos contadores nomeados {list(NAMED_DROPS)}"
        )
    soma_descartes = sum(drops.values())
    if coletados != relevantes + soma_descartes:
        raise ValueError(
            f"identidade do funil violada: coletados ({coletados}) != "
            f"relevantes ({relevantes}) + soma dos descartes ({soma_descartes}) "
            f"— {drops}; o funil que não fecha perde a credibilidade exatamente "
            "quando o usuário precisa dele (decisão D-27)"
        )
    return {
        "coletados": coletados,
        "descartes": drops,
        "lang_ausente": lang_ausente,
        "relevantes": relevantes,
        "com_mencao": com_mencao,
        "mencoes": mencoes,
        "mencoes_ambiguas": mencoes_ambiguas,
        "mencoes_nao_pontuaveis": mencoes_nao_pontuaveis,
        "pontuados": None,
    }


__all__ = [
    "CORPUS_COLUMNS",
    "NAMED_DROPS",
    "dedupe_by_comment_id",
    "extract_corpus_mentions",
    "filters",
    "funnel_counters",
    "normalize_text",
    "record_to_corpus_row",
]
