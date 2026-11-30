"""split.py — divisão por GRUPO de partida com exclusão estrutural do held-out
(04-01, PIPE-05).

Fixtures SINTÉTICAS (~14 partidas × linhas) — nenhum teste lê os parquets
reais (mold test_kappa.py; o repo real fica intocado). Contratos pinados:

- SEED_TREINO == 20261103 (constante de módulo, mold GOLD_SEED de
  sampling.py:47 — trocá-la DEPOIS invalida o split registrado no spec do
  dataset: mudança é emenda, com re-derivação dos artefatos);
- held-out recusado ANTES de qualquer coisa: qualquer match_id do df em
  HELD_OUT_MATCH_IDS → ValueError (a constante vem de annotation_app.sampling
  — reexport mold silver.py:69-74, NUNCA lista paralela de partidas Santos);
- nenhuma partida nos dois lados do MESMO split (garantia estrutural do
  GroupShuffleSplit — sklearn docs) e somatória de linhas preservada;
- determinismo: mesma seed → mesmas partidas de treino/validação; seeds
  diferentes → partições (provavelmente) diferentes — o split é função da seed;
- granularidade: test_size 0.25 sobre 14 partidas → 4 de validação
  (arredondamento PARA CIMA no nível de GRUPO — sklearn docs), registrado
  no spec devolvido.
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): padrão do repo.
os.environ.setdefault("PYTHONUTF8", "1")

import pandas as pd  # noqa: E402  (após o setdefault de PYTHONUTF8)
import pytest  # noqa: E402

from termometro.annotation_app.sampling import HELD_OUT_MATCH_IDS  # noqa: E402
from termometro.train.split import (  # noqa: E402
    SEED_TREINO,
    dividir_por_partida,
)

HELD = sorted(HELD_OUT_MATCH_IDS)[0]  # ida Santos (D-27)


def _df_partidas(n_partidas: int = 14, linhas_por_partida: int = 5) -> pd.DataFrame:
    """Corpus sintético de N partidas distintas com linhas rotuladas."""
    return pd.DataFrame(
        {
            "match_id": [
                f"2026-06-{d:02d}-teste-fantasma-casa"
                for d in range(1, n_partidas + 1)
                for _ in range(linhas_por_partida)
            ],
            "mention_id": [f"m{i:04d}" for i in range(n_partidas * linhas_por_partida)],
            "label": (["positivo", "neutro", "negativo"] * 100)[
                : n_partidas * linhas_por_partida
            ],
        }
    )


def test_seed_treino_pinada_em_20261103():
    """Seed do treino é constante de módulo com disciplina GOLD_SEED (mold
    sampling.py:47) — trocar depois invalida o split do spec do dataset."""
    assert SEED_TREINO == 20261103


def test_held_out_recusado_antes_de_qualquer_coisa():
    """(a) Uma linha com match_id held-out → ValueError SEM gerar nada (a
    exclusão é ESTRUTURAL — mold recusar_held_out de silver.py:134-152)."""
    df = pd.concat(
        [_df_partidas(), pd.DataFrame(
            {"match_id": [HELD], "mention_id": ["santos-001"], "label": ["positivo"]}
        )],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="held-out"):
        dividir_por_partida(df)


def test_nenhuma_partida_em_dois_lados_e_disjuncao_com_held_out():
    """(b) Interseção treino×validação vazia e AMBOS os lados disjuntos da
    held-out (assert D-27/D-37 replica silver.py:636-645)."""
    t, v, spec = dividir_por_partida(_df_partidas())
    assert not (set(spec["partidas_treino"]) & set(spec["partidas_validacao"]))
    assert set(spec["partidas_treino"] + spec["partidas_validacao"]).isdisjoint(
        HELD_OUT_MATCH_IDS
    )


def test_determinismo_mesma_seed_mesmas_partidas():
    """(c) Mesma seed → mesmas listas de partidas treino/validação."""
    df = _df_partidas()
    _, _, spec1 = dividir_por_partida(df)
    _, _, spec2 = dividir_por_partida(df)
    assert spec1["partidas_treino"] == spec2["partidas_treino"]
    assert spec1["partidas_validacao"] == spec2["partidas_validacao"]


def test_seeds_diferentes_geram_particoes_diferentes():
    """(d) O split é função da seed: outra seed → outra partição (o corpus é
    grande o suficiente para quase-certeza estatística)."""
    df = _df_partidas()
    _, _, spec1 = dividir_por_partida(df, seed=SEED_TREINO)
    _, _, spec2 = dividir_por_partida(df, seed=SEED_TREINO + 1)
    assert spec1["partidas_validacao"] != spec2["partidas_validacao"]


def test_somatoria_de_linhas_preservada():
    """(e) len(treino) + len(validacao) == len(df) — nenhuma linha some."""
    df = _df_partidas()
    t, v, _spec = dividir_por_partida(df)
    assert len(t) + len(v) == len(df)
    assert set(t["mention_id"]).isdisjoint(set(v["mention_id"]))


def test_test_size_025_sobre_14_partidas_vira_4_de_validacao():
    """(f) Granularidade de GRUPOS: 0.25 × 14 → 4 partidas de validação
    (arredondamento para cima — sklearn docs), registrado no spec."""
    df = _df_partidas(n_partidas=14)
    t, v, spec = dividir_por_partida(df, test_size=0.25)
    assert len(spec["partidas_validacao"]) == 4
    assert len(spec["partidas_treino"]) == 10
    assert len(v) == 4 * 5 and len(t) == 10 * 5
    assert spec["seed"] == SEED_TREINO and spec["test_size"] == 0.25
    assert "granularidade" in spec and "regra" in spec


def test_entrada_sem_coluna_match_id_e_recusada():
    """df sem match_id não tem como agrupar — recusa nomeada, nunca crash cru."""
    df = pd.DataFrame({"mention_id": ["m1"], "label": ["positivo"]})
    with pytest.raises(ValueError, match="match_id"):
        dividir_por_partida(df)
