"""Testes do demo PIPE-06 (04-05): regra dos mistos, determinismo com seed
gravada, priorização do canário Hulk/Scarpa, recusa de join incompleto e doc
gerado POR SCRIPT — fixtures SINTÉTICAS (mold dos testes do train: o dado
REAL só é lido no verify do comando `uv run termometro-demo`, nunca aqui).

Contratos pinados (behavior do plano 04-05, Task 1):
- misto = comentário cujas menções COM classe carregam ≥ 2 classes distintas
  (LABELS — sem_classe nunca pontua, D-20/D-21); comentário homogêneo
  (2× positiva) NÃO é misto;
- determinismo: sort estável por mention_id → UM sample(frac=1.0,
  random_state=seed) → ordem/lote/seed gravados (mold sampling.py:464-472);
- canário: comentário misto com menções de Hulk E Scarpa com classes gold
  opostas é marcado e vai PRIMEIRO; sem par Hulk/Scarpa, o primeiro par
  oposto (positivo+negativo) é o destacado com RESSALVA registrada —
  exemplos são SEMPRE reais, nada fabricado;
- resolver_por_mencao AFIRMA o join por mention_id: mention faltante no
  parquet de predição → ValueError citando o checkpoint do 04-04;
- gerar_doc_demo grava markdown com CANÁRIO/gold/pred/[ENT]/mention_id —
  doc que não fecha não é gravado (T-02C-01).
"""

import os

os.environ.setdefault("PYTHONUTF8", "1")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from termometro.train.demo import (  # noqa: E402
    SEED_DEMO,
    gerar_doc_demo,
    priorizar_canario,
    resolver_por_mencao,
    selecionar_mistos,
)
from termometro.train.ladder import LABELS  # noqa: E402


def _linha(mention_id, comment_id, player, label, texto, spans):
    """Row sintética com o schema que o demo consome do gold."""
    return {
        "mention_id": mention_id,
        "comment_id": comment_id,
        "player_slug": player,
        "label": label,
        "text_original": texto,
        "spans": spans,
    }


@pytest.fixture
def gold_sintetico():
    """3 comentários: c1 misto (pos+neg), c2 homogêneo (2× pos), c3 só neg."""
    return pd.DataFrame(
        [
            _linha("m2", "c1", "jogador-a", "positivo", "o Jogador A foi bem", ((2, 11),)),
            _linha("m1", "c1", "jogador-b", "negativo", "o Jogador A foi bem mas o Jogador B sumiu", ((24, 33),)),
            _linha("m3", "c2", "jogador-a", "positivo", "o Jogador A salvou", ((2, 11),)),
            _linha("m4", "c2", "jogador-a", "positivo", "o Jogador A de novo", ((2, 11),)),
            _linha("m5", "c3", "jogador-b", "negativo", "o Jogador B perdeu tudo", ((2, 11),)),
        ]
    )


# ---------------------------------------------------------------------------
# (a) regra dos mistos
# ---------------------------------------------------------------------------


def test_comentario_com_classes_opostas_e_misto(gold_sintetico):
    df_mistos, resumo = selecionar_mistos(gold_sintetico, seed=SEED_DEMO)
    assert resumo["n_mistos"] == 1
    assert resumo["n_mencoes_mistos"] == 2
    assert set(df_mistos["comment_id"]) == {"c1"}


def test_comentario_homogeneo_nao_e_misto(gold_sintetico):
    df_mistos, _ = selecionar_mistos(gold_sintetico, seed=SEED_DEMO)
    assert "c2" not in set(df_mistos["comment_id"])  # 2× positivo
    assert "c3" not in set(df_mistos["comment_id"])  # classe única


def test_sem_classe_nunca_ponta_no_misto(gold_sintetico):
    """sem_classe é rótulo legitimo do gold mas NUNCA conta como classe do
    misto (D-20/D-21 — o escopo é `label ∈ LABELS`)."""
    extra = pd.concat(
        [
            gold_sintetico,
            pd.DataFrame(
                [
                    _linha("m6", "c3", "jogador-a", "sem_classe", "e o Jogador A?", ((2, 11),)),
                    _linha("m7", "c3", "jogador-b", "sem_classe", "e o Jogador B?", ((2, 11),)),
                ]
            ),
        ],
        ignore_index=True,
    )
    df_mistos, resumo = selecionar_mistos(extra, seed=SEED_DEMO)
    # c3 segue com UMA classe (negativo) — sem_classe não a torna mista
    assert resumo["n_mistos"] == 1
    assert "c3" not in set(df_mistos["comment_id"])


# ---------------------------------------------------------------------------
# (b) determinismo (mold sampling.py:464-472)
# ---------------------------------------------------------------------------


@pytest.fixture
def gold_varios_mistos(gold_sintetico):
    """4 comentários mistos adicionais (d1..d4) para exercitar a ordem
    determinística da priorização."""
    todas = [gold_sintetico]
    for n in range(1, 5):
        todas.append(
            pd.DataFrame(
                [
                    _linha(f"m{n}0", f"d{n}", "jogador-a", "positivo", f"Jogador A nota {n}", ((0, 9),)),
                    _linha(f"m{n}1", f"d{n}", "jogador-b", "negativo", f"Jogador B nota {n}", ((0, 9),)),
                ]
            )
        )
    return pd.concat(todas, ignore_index=True)


def test_determinismo_mesma_seed_mesma_ordem(gold_varios_mistos):
    df1, r1 = selecionar_mistos(gold_varios_mistos, seed=SEED_DEMO)
    df2, r2 = selecionar_mistos(gold_varios_mistos, seed=SEED_DEMO)
    assert df1["mention_id"].tolist() == df2["mention_id"].tolist()
    assert df1["comment_id"].tolist() == df2["comment_id"].tolist()
    assert r1 == r2


def test_seed_registrada_no_resultado(gold_sintetico):
    _, resumo = selecionar_mistos(gold_sintetico, seed=SEED_DEMO)
    assert resumo["seed"] == SEED_DEMO


# ---------------------------------------------------------------------------
# (c) canário Hulk/Scarpa
# ---------------------------------------------------------------------------


@pytest.fixture
def gold_com_canario(gold_sintetico):
    """d1 tem Hulk positivo + Scarpa negativo no MESMO comentário (o PIPE-06
    literal 'O Hulk foi bem demais, mas o Scarpa sumiu' → Hulk + / Scarpa −)."""
    return pd.concat(
        [
            gold_sintetico,
            pd.DataFrame(
                [
                    _linha("m91", "d9", "hulk", "positivo", "O Hulk foi bem demais", ((2, 6),)),
                    _linha("m92", "d9", "scarpa", "negativo", "O Hulk foi bem demais mas o Scarpa sumiu", ((25, 31),)),
                ]
            ),
        ],
        ignore_index=True,
    )


def test_canario_hulk_scarpa_marcado_e_primeiro(gold_com_canario):
    df_mistos, _ = selecionar_mistos(gold_com_canario, seed=SEED_DEMO)
    df_ord, canario = priorizar_canario(df_mistos)
    assert canario["hulk_scarpa"] is True
    assert canario["comment_id"] == "d9"
    assert canario.get("ressalva") in (None, "")
    assert df_ord["comment_id"].iloc[0] == "d9"  # vai primeiro


def test_canario_generico_sem_hulk_scarpa_registra_ressalva(gold_sintetico):
    """Sem Hulk/Scarpa no gold (real: Hulk é ex-jogador nao_pontuável, D-23),
    o primeiro par oposto é o destacado e a RESSALVA fica registrada."""
    df_mistos, _ = selecionar_mistos(gold_sintetico, seed=SEED_DEMO)
    df_ord, canario = priorizar_canario(df_mistos)
    assert canario["hulk_scarpa"] is False
    assert canario["comment_id"] == "c1"  # único misto com par pos+neg
    assert canario.get("ressalva")  # ressalva não-vazia
    assert df_ord["comment_id"].iloc[0] == "c1"


def test_ordem_sem_canario_e_deterministica(gold_varios_mistos):
    df_mistos, _ = selecionar_mistos(gold_varios_mistos, seed=SEED_DEMO)
    o1, c1_ = priorizar_canario(df_mistos)
    o2, c2_ = priorizar_canario(df_mistos)
    assert o1["comment_id"].tolist() == o2["comment_id"].tolist()
    assert c1_ == c2_
    # nenhum Hulk/Scarpa: destaque é o par oposto com menor mention_id (c1)
    assert o1["comment_id"].iloc[0] == "c1"


# ---------------------------------------------------------------------------
# (d) resolver_por_mencao — join por mention_id AFIRMADO
# ---------------------------------------------------------------------------


@pytest.fixture
def pred_sintetico(tmp_path):
    df = pd.DataFrame(
        {
            "mention_id": ["m1", "m2"],
            "pred": ["negativo", "positivo"],
        }
    )
    destino = tmp_path / "ladder-finetuned.parquet"
    df.to_parquet(destino)
    return destino


def test_resolver_alinha_por_mention(gold_sintetico, pred_sintetico):
    df_mistos, _ = selecionar_mistos(gold_sintetico, seed=SEED_DEMO)
    df_res = resolver_por_mencao(df_mistos, pred_sintetico)
    assert len(df_res) == 2
    assert set(df_res["mention_id"]) == {"m1", "m2"}
    # colunas do contrato: jogador, texto span-marcado, gold, pred, acerto
    for col in ("jogador", "texto_marcado", "gold", "pred", "acerto"):
        assert col in df_res.columns, f"coluna ausente: {col}"
    # m1 gold negativo pred negativo → acerto; m2 gold positivo pred positivo
    acertos = dict(zip(df_res["mention_id"], df_res["acerto"]))
    assert acertos["m1"] is True or acertos["m1"] == True  # noqa: E712
    assert acertos["m2"] is True or acertos["m2"] == True  # noqa: E712
    # span marcado [ENT]..[/ENT] na superfície (PIPE-06 mora aqui)
    m2 = df_res[df_res["mention_id"] == "m2"].iloc[0]
    assert "[ENT]" in m2["texto_marcado"] and "[/ENT]" in m2["texto_marcado"]
    assert "[ENT]Jogador A[/ENT]" in m2["texto_marcado"]


def test_resolver_recusa_mention_faltante(gold_sintetico, tmp_path):
    df_mistos, _ = selecionar_mistos(gold_sintetico, seed=SEED_DEMO)
    parcial = tmp_path / "parcial.parquet"
    pd.DataFrame({"mention_id": ["m1"], "pred": ["negativo"]}).to_parquet(parcial)
    with pytest.raises(ValueError) as e:
        resolver_por_mencao(df_mistos, parcial)
    assert "04-04" in str(e.value)  # cita o checkpoint Colab do 04-04
    assert "m2" in str(e.value)  # nomeia o faltante


def test_resolver_recusa_mention_duplicada(gold_sintetico, tmp_path):
    df_mistos, _ = selecionar_mistos(gold_sintetico, seed=SEED_DEMO)
    dupla = tmp_path / "dupla.parquet"
    pd.DataFrame(
        {"mention_id": ["m1", "m1", "m2"], "pred": ["negativo", "positivo", "neutro"]}
    ).to_parquet(dupla)
    with pytest.raises(ValueError) as e:
        resolver_por_mencao(df_mistos, dupla)
    assert "m1" in str(e.value)  # join desalinhado fabrica métrica (T-03D-03)


# ---------------------------------------------------------------------------
# (e) gerar_doc_demo — markdown gerado POR SCRIPT
# ---------------------------------------------------------------------------


def test_gerar_doc_demo_grava_secoes(gold_sintetico, pred_sintetico, tmp_path):
    df_mistos, resumo = selecionar_mistos(gold_sintetico, seed=SEED_DEMO)
    df_mistos.attrs["resumo"] = resumo
    df_ord, canario = priorizar_canario(df_mistos)
    df_res = resolver_por_mencao(df_ord, pred_sintetico)
    df_res.attrs["resumo"] = resumo
    df_res.attrs["canario"] = canario
    df_res.attrs["degrau"] = "finetuned"
    df_res.attrs["insumos"] = {
        "gold": tmp_path / "gold.parquet",
        "pred": pred_sintetico,
    }
    (tmp_path / "gold.parquet").write_bytes(b"x")
    destino = gerar_doc_demo(df_res, tmp_path)
    t = destino.read_text(encoding="utf-8")
    assert destino.name == "fase4-demo-mistos.md"
    for secao in ("CANÁRIO", "gold", "pred", "[ENT]", "mention_id"):
        assert secao in t, f"seção/coluna ausente do demo: {secao}"
    assert f"n_mistos: {resumo['n_mistos']}" in t
    assert "✓" in t or "acerto" in t


def test_gerar_doc_demo_ressalva_sem_canario_hulk(gold_sintetico, pred_sintetico, tmp_path):
    df_mistos, resumo = selecionar_mistos(gold_sintetico, seed=SEED_DEMO)
    df_ord, canario = priorizar_canario(df_mistos)
    df_res = resolver_por_mencao(df_ord, pred_sintetico)
    df_res.attrs["resumo"] = resumo
    df_res.attrs["canario"] = canario
    df_res.attrs["insumos"] = {}
    destino = gerar_doc_demo(df_res, tmp_path)
    t = destino.read_text(encoding="utf-8")
    assert canario.get("ressalva") and canario["ressalva"] in t
