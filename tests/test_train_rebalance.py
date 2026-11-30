"""rebalance.py — cap da classe dominante SÓ no treino + pesos balanced sobre
o capado (04-01, PIPE-05; fecho 03-06: negativo dominante ~56-58% do treino).

Vetores sintéticos (mold test_kappa.py) — nenhum teste lê os parquets reais.
Contratos pinados:

- FATOR_CAP_PADRAO == 1.3 (constante de módulo; o config de treino do 04-02
  pode sobrescrever em [1.2, 1.5] — o teste pina o COMPORTAMENTO, não o
  número além do default);
- cap: dominante = classe mais frequente; teto = max(outras) × fator; só a
  dominante é reduzida (floor(teto), downsample determinístico com seed —
  mold sampling.py:417-432); classes escassas entram INTEIRAS; resumo registra
  antes/depois/teto/atingida por classe (cota honesta, nunca inflada);
- NUNCA muta o df de entrada (padrão de funções puras do repo);
- determinismo: mesma seed → mesmos mention_ids no capado;
- pesos_de_classe: na ordem LABELS (import de ladder — UMA ordem canônica),
  balanced sobre o treino JÁ CAPADO → menor peso na classe dominante do
  conjunto capado;
- fator_cap fora de [1.0, 2.0] → ValueError (faixa da pesquisa);
- o cap NÃO conhece partidas: df com match_id held-out NÃO é recusado aqui
  (essa guarda é do split/builder — a ordem contratual é dividir POR PARTIDA
  → cap SÓ no treino, declarada na docstring do módulo).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): padrão do repo.
os.environ.setdefault("PYTHONUTF8", "1")

import pandas as pd  # noqa: E402  (após o setdefault de PYTHONUTF8)
import pytest  # noqa: E402

from termometro.annotation_app.sampling import HELD_OUT_MATCH_IDS  # noqa: E402
from termometro.train.ladder import LABELS  # noqa: E402
from termometro.train.rebalance import (  # noqa: E402
    FATOR_CAP_PADRAO,
    aplicar_cap,
    pesos_de_classe,
)

HELD = sorted(HELD_OUT_MATCH_IDS)[0]


def _df_treino(n_neg=100, n_pos=30, n_neu=20) -> pd.DataFrame:
    """Treino sintético com negativo dominante (100/30/20 — análogo do treino
    real: negativo ~56%)."""
    linhas = []
    i = 0
    for classe, n in (("negativo", n_neg), ("positivo", n_pos), ("neutro", n_neu)):
        for _ in range(n):
            linhas.append({"mention_id": f"m{i:05d}", "label": classe,
                           "match_id": f"2026-07-{(i % 28) + 1:02d}-fantasma"})
            i += 1
    return pd.DataFrame(linhas)


def test_fator_cap_padrao_e_13():
    """Default do fator é 1.3 (faixa da pesquisa [1.2, 1.5] — o config do
    04-02 sobrescreve; o COMPORTAMENTO é o que o teste pina)."""
    assert abs(FATOR_CAP_PADRAO - 1.3) < 1e-9


def test_cap_reduz_so_o_dominante_e_escassas_ficam_inteiras():
    """(a) 100/30/20 com fator 1.3 → teto = 30 × 1.3 = 39; só o negativo é
    reduzido (39); positivo/neutro intactos."""
    df = _df_treino()
    c, resumo = aplicar_cap(df)
    assert len(c) < len(df)
    assert (c["label"] == "negativo").sum() == 39
    assert (c["label"] == "positivo").sum() == 30
    assert (c["label"] == "neutro").sum() == 20
    assert resumo["dominante"] == "negativo"
    assert resumo["cap_aplicado"] is True


def test_resumo_fecha_antes_depois_por_classe():
    """(b) O resumo registra antes/depois/teto/atingida por classe — a soma
    dos depois fecha com o capado e a dos antes com a entrada (cota honesta,
    mold sampling.py:417-432)."""
    df = _df_treino()
    c, resumo = aplicar_cap(df)
    for classe in LABELS:
        r = resumo["por_classe"][classe]
        assert r["antes"] == (df["label"] == classe).sum()
        assert r["depois"] == (c["label"] == classe).sum()
        assert r["teto"] == pytest.approx(39.0)
        assert isinstance(r["atingida"], bool)
    assert resumo["por_classe"]["negativo"]["atingida"] is True
    assert resumo["por_classe"]["positivo"]["atingida"] is False
    assert sum(r["antes"] for r in resumo["por_classe"].values()) == len(df)
    assert sum(r["depois"] for r in resumo["por_classe"].values()) == len(c)


def test_cap_e_deterministico_pela_seed():
    """(c) Mesma seed → exatamente os mesmos mention_ids no capado."""
    df = _df_treino()
    c1, _ = aplicar_cap(df, seed=123)
    c2, _ = aplicar_cap(df, seed=123)
    c3, _ = aplicar_cap(df, seed=456)
    assert c1["mention_id"].tolist() == c2["mention_id"].tolist()
    assert c1["mention_id"].tolist() != c3["mention_id"].tolist()


def test_cap_nao_muta_o_df_de_entrada():
    """Padrão de funções puras: o df de entrada permanece idêntico."""
    df = _df_treino()
    antes = df.copy(deep=True)
    aplicar_cap(df)
    pd.testing.assert_frame_equal(df, antes)


def test_cap_nao_necessario_devolve_df_intacto():
    """Distribuição já dentro do teto (30/30/20) → df intacto, cap_aplicado
    False, resumo marcando cota não atingida (atingida False em todas)."""
    df = _df_treino(n_neg=30, n_pos=30, n_neu=20)
    c, resumo = aplicar_cap(df)
    assert len(c) == len(df)
    assert resumo["cap_aplicado"] is False
    assert all(not r["atingida"] for r in resumo["por_classe"].values())


def test_pesos_de_classe_na_ordem_labels_com_menor_peso_no_dominante():
    """(d) Pesos balanced sobre o CAPADO, na ordem LABELS: o negativo (39 no
    capado) recebe o MENOR peso; neutro (20, a mais escassa) o MAIOR —
    balanced: peso ∝ n_total/(n_classes × n_classe) com n_total 89."""
    df = _df_treino()
    c, _resumo = aplicar_cap(df)
    w = pesos_de_classe(c["label"].tolist())
    assert len(w) == 3
    assert w[LABELS.index("negativo")] == min(w)
    assert w[LABELS.index("neutro")] == max(w)
    assert w[LABELS.index("negativo")] == pytest.approx(89 / (3 * 39))
    assert w[LABELS.index("positivo")] == pytest.approx(89 / (3 * 30))
    assert w[LABELS.index("neutro")] == pytest.approx(89 / (3 * 20))


def test_pesos_de_classe_distribuicao_uniforme_vira_1():
    """Distribuição uniforme → pesos 1.0 (balanced não inventa correção)."""
    w = pesos_de_classe(["positivo", "neutro", "negativo"])
    assert w == pytest.approx([1.0, 1.0, 1.0])


def test_fator_cap_fora_da_faixa_e_recusado():
    """(e) fator_cap fora de [1.0, 2.0] → ValueError (constraint honesta da
    faixa da pesquisa — nunca um cap que zere ou não reduza)."""
    df = _df_treino()
    with pytest.raises(ValueError, match="fator_cap"):
        aplicar_cap(df, fator_cap=0.5)
    with pytest.raises(ValueError, match="fator_cap"):
        aplicar_cap(df, fator_cap=2.5)


def test_rotulo_fora_das_tres_classes_e_recusado():
    """sem_classe nunca chega ao cap (D-20/D-21 — o builder dropa antes):
    rótulo fora de LABELS → ValueError nomeado, nunca contagem silenciosa."""
    df = pd.concat(
        [_df_treino(), pd.DataFrame(
            {"mention_id": ["x-1"], "label": ["sem_classe"],
             "match_id": ["2026-07-01-fantasma"]}
        )],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="sem_classe|fora"):
        aplicar_cap(df)


def test_cap_nao_conhece_partidas_held_out_nao_e_recusado_aqui():
    """(f) A guarda de held-out é do SPLIT/BUILDER — o cap não conhece
    partidas: df com match_id Santos (held-out) passa sem ValueError (a ordem
    contratual dividir→cap está na docstring do módulo)."""
    df = _df_treino()
    df.loc[df.index[:5], "match_id"] = HELD  # linhas com partida held-out
    c, _resumo = aplicar_cap(df)
    assert len(c) < len(df)


def test_entrada_vazia_e_recusada():
    """df vazio não tem classes para capar — recusa nomeada."""
    with pytest.raises(ValueError):
        aplicar_cap(_df_treino().iloc[0:0])
