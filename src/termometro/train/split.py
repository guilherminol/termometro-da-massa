"""Split de treino por GRUPO de partida com exclusão estrutural do held-out
(04-01, PIPE-05 — critério 2 do ROADMAP: "split por grupo de partida
documentado").

Análogo (mold 04-PATTERNS): `src/termometro/annotate/silver.py` —
`recusar_held_out` (:134-152) + assert de disjunção (:636-645) + reexport da
constante ÚNICA (:69-74). Este módulo replica o MESMO padrão para o caminho
de treino da Fase 4 (RESEARCH Pattern 1 / Pitfall 4: vazamento do held-out é
o kill-shot metodológico — a garantia existe EM CÓDIGO, não em convenção).

Contratos:
- `SEED_TREINO = 20261103` — constante de módulo (mold GOLD_SEED de
  sampling.py:47): trocá-la DEPOIS invalida o split registrado no spec do
  dataset (config.yaml do artefato do 04-04 carrega as listas EXATAS de
  partidas) — mudança é EMENDA, com re-derivação dos artefatos; nunca flag
  de CLI.
- A PRIMEIRA coisa antes de qualquer coisa é o assert de disjunção: qualquer
  match_id do df em `HELD_OUT_MATCH_IDS` levanta ValueError (mold
  silver.py:636-645 — D-27/D-37 citados; violação de regra → ValueError SEM
  arquivo). A constante vem de `annotation_app.sampling` (reexport mold
  silver.py:69-74) — NUNCA lista paralela de partidas Santos.
- `dividir_por_partida` usa `GroupShuffleSplit(n_splits=1, groups=match_id)`:
  test_size/train_size referem-se a GRUPOS (partidas), não a amostras —
  float é arredondado PARA CIMA no nível de grupo (0.25 × 14 → 4 partidas,
  28,6%) e uma partida JAMAIS aparece nos dois lados do mesmo split
  [CITED: sklearn docs]. Mesma seed → mesma partição byte a byte.
- O spec devolvido carrega seed, test_size, as listas EXATAS de partidas de
  treino/validação (o que o config.yaml do artefato registra para a banca) e
  a granularidade declarada: a proporção realizada em GRUPOS difere da
  pedida (arredondamento para cima — docs sklearn).

Este módulo é Puro cálculo: NENHUMA chamada de rede, NENHUMA leitura de
parquet real (o caller entrega o df), NENHUM import de torch (D-42/D-43).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

from termometro.annotation_app.sampling import HELD_OUT_MATCH_IDS  # noqa: E402

# Reexport (mold silver.py:69-74): a constante ÚNICA da união D-37 vive em
# annotation_app.sampling — todo caminho de treino compartilha a MESMA
# verdade; nunca uma lista paralela de partidas Santos.

# Seed do split de treino (Fase 4) — gravada no spec devolvido e no
# config.yaml do artefato do modelo (04-04); trocá-la DEPOIS invalida o
# split registrado no spec do dataset: mudança é EMENDA ao spec, com
# re-derivação dos artefatos (mold GOLD_SEED de sampling.py:47).
SEED_TREINO = 20261103


def dividir_por_partida(
    df, seed: int = SEED_TREINO, test_size: float = 0.25
) -> tuple:
    """Divide o df de treino em (treino, validação, spec) POR GRUPO de
    partida — held-out fora POR ASSERT, nenhuma partida em dois lados.

    A ordem contratual (RESEARCH Pattern 1 / Pitfall 3-4): filtro held-out é
    a PRIMEIRA coisa (recusa estrutural, mold silver.py:636-645 — violação →
    ValueError e NADA acontece); em seguida GroupShuffleSplit com
    `groups=df["match_id"]` — a granularidade do sorteio é a PARTIDA
    (arredondamento para cima: 0.25 × 14 partidas → 4 de validação; docs
    sklearn), logo a proporção realizada difere da pedida no nível de
    amostra — declarada no spec.

    O spec devolve {"seed", "test_size", "partidas_treino" (lista ordenada),
    "partidas_validacao" (lista ordenada), "granularidade", "regra"} — as
    listas EXATAS são o que o config.yaml do artefato do 04-04 registra para
    a banca (auditoria de vazamento).

    NUNCA muta o df de entrada (padrão de funções puras do repo).
    """
    if "match_id" not in df.columns:
        raise ValueError(
            "dividir_por_partida: df sem coluna match_id — o split agrupa "
            "por PARTIDA (GroupShuffleSplit groups=match_id, RESEARCH "
            "Pattern 1); sem a coluna não há como garantir que nenhuma "
            "partida fique nos dois lados"
        )
    # (0) assert de disjunção ANTES de qualquer coisa (D-27/D-37 — mold
    # silver.py:636-645): o gold nunca vira treino; a recusa é estrutural.
    intersecao = sorted(set(df["match_id"].astype(str)) & HELD_OUT_MATCH_IDS)
    if intersecao:
        raise ValueError(
            f"partida held-out recusada no split de treino: {intersecao} ∈ "
            f"HELD_OUT_MATCH_IDS {sorted(HELD_OUT_MATCH_IDS)} (D-27/D-37) — "
            "o gold set (Santos ida + volta) é o único juiz cego do projeto "
            "e NUNCA entra no treino; exclusão estrutural em código, não "
            "por convenção manual (Pitfall 4 da pesquisa / T-03E-01)"
        )
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    # split() rende (treino, teste) NESTA ordem — inverter aqui permutaria
    # treino/validação silenciosamente (o teste de granularidade pina)
    idx_treino, idx_val = next(gss.split(df, groups=df["match_id"]))
    df_treino = df.iloc[sorted(idx_treino)].reset_index(drop=True)
    df_validacao = df.iloc[sorted(idx_val)].reset_index(drop=True)
    spec = {
        "seed": int(seed),
        "test_size": float(test_size),
        "partidas_treino": sorted(set(df_treino["match_id"].astype(str))),
        "partidas_validacao": sorted(set(df_validacao["match_id"].astype(str))),
        "granularidade": (
            "proporção realizada em GRUPOS difere da pedida "
            "(arredondamento para cima — sklearn docs)"
        ),
        "regra": (
            "nenhuma partida em dois lados; held-out fora por assert "
            "estrutural"
        ),
    }
    return df_treino, df_validacao, spec
