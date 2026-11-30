"""Auditoria de yield do piloto — critério de sucesso 4 (Pattern 7 da research).

PROVISIONAL_ALIASES é uma lista DESCARTÁVEL de ~8 nomes/apelidos óbvios do
elenco, usada APENAS para computar a taxa de auditoria do piloto (>= 5% de
comentários com menção). O dicionário real de apelidos (aliases.yaml +
rapidfuzz) é trabalho da Phase 2 — este módulo é isolado de propósito para a
troca da fonte de aliases NÃO tocar nenhum coletor.
"""

from pathlib import Path

import pandas as pd

# Limiar do critério de sucesso 4: taxa de comentários com menção a jogador.
# Abaixo disso, a pivô de estratégia documentada é condição de saída da fase.
MIN_MENTION_RATE = 0.05

# DESCARTÁVEL (ver docstring do módulo): lista provisória para a taxa do
# piloto — o aliases.yaml real da Phase 2 substitui esta fonte.
PROVISIONAL_ALIASES = (
    "hulk",
    "givanildo",
    "scarpa",
    "gustavo scarpa",
    "arana",
    "guilherme arana",
    "everson",
    "bernard",
)


def compute_mention_rate(records) -> tuple[int, int, float]:
    """Taxa de comentários com menção a jogador (lista provisória).

    `records`: registros canônicos — dicts ou linhas de Parquet (ambas com
    `.get()`); conta UM comentário quando QUALQUER alias aparece em
    text_original (case-insensitive, substring). Comentário com dois aliases
    conta UMA vez. text_original None/ausente não é menção nem crash.

    Retorna (n_com_mencao, n_total, taxa) — taxa 0.0 em corpus vazio.
    """
    aliases = [a.lower() for a in PROVISIONAL_ALIASES]
    n_total = 0
    n_with_mention = 0
    for record in records:
        n_total += 1
        text = record.get("text_original") or ""
        lowered = str(text).lower()
        if any(alias in lowered for alias in aliases):
            n_with_mention += 1
    rate = n_with_mention / n_total if n_total else 0.0
    return n_with_mention, n_total, rate


def audit_match(match_id: str, source: str, paths) -> dict:
    """Carrega o Parquet canônico da partida e computa o resumo do yield.

    Espera data/interim/comments_<match_id>_<source>.parquet (saída do
    termometro-collect). Retorna o resumo auditável gravado em JSON pela CLI.
    """
    parquet_path = Path(paths.data_interim) / f"comments_{match_id}_{source}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Parquet canônico não encontrado: {parquet_path} — rode "
            f"`uv run termometro-collect --match {match_id} --source {source}` "
            "antes de auditar o yield"
        )
    df = pd.read_parquet(parquet_path, columns=["text_original"])
    n_with_mention, n_total, rate = compute_mention_rate(df.to_dict("records"))
    return {
        "match_id": match_id,
        "source": source,
        "n_com_mencao": n_with_mention,
        "n_total": n_total,
        "taxa": round(rate, 4),
        "limiar": MIN_MENTION_RATE,
        "passou": rate >= MIN_MENTION_RATE,
        "parquet": parquet_path.name,
        "aliases": "PROVISIONAL_ALIASES (descartável — aliases.yaml é Phase 2)",
    }
