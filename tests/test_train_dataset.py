"""Builder do dataset de treino (04-02, PIPE-05): silver × mentions →
parquets treino/validação com entrada span-marcada, held-out fora por assert
estrutural, cap SÓ no treino e spec JSON com sha256.

Cobertura do task tdd=true do 04-02 (escrito ANTES da implementação — ciclo
RED→GREEN), casos do plano:
(a) marcar_span insere [ENT]..[/ENT] pelos offsets da coluna spans (emoji e
    acento PRESERVADOS — D-12..14, BERTimbau cased; spans vazios → texto
    intacto; vários spans → marcadores em todos);
(b) sem_classe e nao_pontuavel descartados E CONTADOS no resumo;
(c) ambiguous NÃO filtra — entra com o rótulo silver v4;
(d) partida held-out (Santos) injetada no silver → EXCLUÍDA estruturalmente
    COM CONTAGEM honesta e SEM nenhum rastro nas partições (o cache silver é
    ÚNICO e carrega legitimamente a fatia piloto Santos no dado real); defesa
    em profundidade: dividir_por_partida (04-01) recusa held-out se a
    exclusão do builder for contornada (mold silver.py:636-645, D-27/D-37 —
    o juiz cego é o kill-shot);
(e) cap SÓ no treino — validação fica na distribuição natural (compara n por
    classe antes/depois; ordem contratual split → cap → pesos, Pitfall 3);
(f) spec fecha: soma das partições == n com classe e sha256 do spec bate com
    o recálculo dos arquivos gravados (stable_digest aceita bytes);
(g) determinismo: mesmos insumos + mesma seed → mesmos bytes de parquet
    (label_id e cap idênticos; spec igual exceto gerado_em);
(h) mentions ausente para um match do silver → FileNotFoundError nomeando o
    comando termometro-extract (mold sampling.py:174-189);
+ join que não fecha não grava (mention ausente nos mentions → ValueError),
  colunas do parquet PINADAS, label_id == índice em LABELS (ordem canônica),
  arquivos com o nome do model_version.

Fixtures 100% SINTÉTICAS em tmp_path via fixture `paths` — NUNCA os parquets
reais (mold conftest.py/test_kappa.py). Zero rede, zero torch (D-42/D-43).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): padrão do repo — garantir
# UTF-8 no processo inteiro, no import do módulo.
os.environ.setdefault("PYTHONUTF8", "1")

import hashlib  # noqa: E402  (após o setdefault de PYTHONUTF8)
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from termometro.annotate.silver import SILVER_LABEL_COLUMNS  # noqa: E402
from termometro.annotation_app.sampling import (  # noqa: E402
    GOLD_MANIFEST_COLUMNS,
    HELD_OUT_MATCH_IDS,
)
from termometro.config import stable_digest  # noqa: E402
from termometro.train.dataset import (  # noqa: E402
    build_train_parquet,
    marcar_span,
)
from termometro.train.ladder import LABELS  # noqa: E402
from termometro.train.schema import TrainConfig  # noqa: E402
from termometro.train.split import SEED_TREINO  # noqa: E402


# 13 colunas de menção (mesma ordem do contrato 02-03) — o fixture replica o
# schema real dos mentions_<match>_<source>.parquet de data/interim.
MENTION_COLUMNS = tuple(GOLD_MANIFEST_COLUMNS[:13])

# Partidas sintéticas (slugs válidos, NENHUMA ∈ HELD_OUT_MATCH_IDS).
M_A = "2026-08-30-brasileirao-alpha-casa"
M_B = "2026-08-31-brasileirao-beta-fora"
M_C = "2026-09-02-brasileirao-gamma-casa"
M_D = "2026-09-03-brasileirao-delta-fora"
MATCHES = (M_A, M_B, M_C, M_D)
SOURCE = "x"

# model_version sintético (vira nome de arquivo — slug sem espaço/separador).
MODEL_TESTE = "bertimbau-base-ft-test-v1"

HPARAMS_TESTE = {
    "learning_rate": 2.0e-05,
    "num_train_epochs": 4,
    "per_device_train_batch_size": 16,
    "per_device_eval_batch_size": 32,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "fp16": True,
    "eval_steps": 50,
    "save_steps": 50,
    "save_total_limit": 3,
    "early_stopping_patience": 3,
}


def _cfg(**overrides) -> TrainConfig:
    base = {
        "model_version": MODEL_TESTE,
        "base_model": "neuralmind/bert-base-portuguese-cased",
        "seed_treino": SEED_TREINO,
        "fator_cap": 1.3,
        "test_size_grupo": 0.25,
        "max_len": 128,
        "hparams": dict(HPARAMS_TESTE),
    }
    base.update(overrides)
    return TrainConfig.model_validate(base)


def _silver(mention_id: str, match_id: str, label: str, source: str = SOURCE) -> dict:
    """Row do cache silver com as 11 colunas pinadas (SILVER_LABEL_COLUMNS)."""
    return {
        "mention_id": mention_id,
        "match_id": match_id,
        "source": source,
        "model_id": "google/gemini-2.5-flash-lite",
        "prompt_version": "v4",
        "label": label,
        "confidence": 0.9,
        "justificativa": "",
        "custo_usd": 0.0,
        "ts": "2026-11-03T00:00:00Z",
        "truncado": False,
    }


def _mention(
    mention_id: str,
    match_id: str,
    texto: str,
    spans=None,
    nao_pontuavel: bool = False,
    ambiguous: bool = False,
    source: str = SOURCE,
) -> dict:
    """Row de menção com as 13 colunas do contrato (spans = lista [start,end])."""
    return {
        "mention_id": mention_id,
        "comment_id": f"comment-{mention_id}",
        "match_id": match_id,
        "source": source,
        "player_slug": "hulk",
        "ambiguous": ambiguous,
        "nao_pontuavel": nao_pontuavel,
        "spans": [list(s) for s in (spans or [])],
        "matched_aliases": ["hulk"],
        "text_original": texto,
        "text_norm": texto,
        "author_hash": "hash-fake",
        "lang": "pt",
    }


# Corpus sintético por partida: 6 negativo, 2 positivo, 1 neutro, 1 ambiguous
# positivo (ENTRA — (c)), 1 sem_classe nao_pontuável (D-21 — fiel ao real) e
# 1 sem_classe pontuável. 11 linhas/partida; 9 com classe.
_TEXTO = "o hulk foi decisivo"


def _corpus() -> tuple[list, list]:
    silver: list = []
    mentions: list = []
    for i, match in enumerate(MATCHES):
        rotulos = (
            ["negativo"] * 6 + ["positivo"] * 2 + ["neutro"] * 1
        )
        for j, label in enumerate(rotulos):
            mid = f"{i:02d}-{j:02d}"
            silver.append(_silver(mid, match, label))
            mentions.append(_mention(mid, match, _TEXTO, spans=[(2, 6)]))
        # ambiguous ENTRA com o rótulo v4 ((c))
        silver.append(_silver(f"{i:02d}-90", match, "positivo"))
        mentions.append(
            _mention(f"{i:02d}-90", match, "🤡 é o craque", spans=[(6, 12)],
                     ambiguous=True)
        )
        # sem_classe nao_pontuável (fiel ao real: D-21, zero chamada)
        silver.append(_silver(f"{i:02d}-91", match, "sem_classe"))
        mentions.append(
            _mention(f"{i:02d}-91", match, "parece que vai ter pênalti",
                     nao_pontuavel=True)
        )
        # sem_classe pontuável (rotulada sem_classe pelo anotador)
        silver.append(_silver(f"{i:02d}-92", match, "sem_classe"))
        mentions.append(_mention(f"{i:02d}-92", match, "jogo estranho"))
    return silver, mentions


def _escreve_insumos(paths, silver_records: list, mention_records: list) -> None:
    """Grava silver_labels.parquet + mentions_<match>_<source>.parquet em
    tmp_path (fixture `paths`) — nenhum teste toca os parquets reais."""
    silver_dir = Path(paths.data_gold) / "silver"
    silver_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(
        silver_records, columns=list(SILVER_LABEL_COLUMNS)
    ).to_parquet(silver_dir / "silver_labels.parquet")
    Path(paths.data_interim).mkdir(parents=True, exist_ok=True)
    por_par: dict = {}
    for rec in mention_records:
        por_par.setdefault((rec["match_id"], rec["source"]), []).append(rec)
    for (match, source), rows in por_par.items():
        pd.DataFrame.from_records(
            rows, columns=list(MENTION_COLUMNS)
        ).to_parquet(
            Path(paths.data_interim) / f"mentions_{match}_{source}.parquet"
        )


@pytest.fixture
def insumos(paths):
    """Corpus sintético completo (4 partidas × 11 menções) escrito em tmp_path."""
    silver, mentions = _corpus()
    _escreve_insumos(paths, silver, mentions)
    return {"silver": silver, "mentions": mentions}


def _roda(paths, cfg=None):
    """Roda o builder e relê os artefatos gravados → (resumo, tr, va, spec)."""
    resumo = build_train_parquet(cfg or _cfg(), paths)
    dp = Path(paths.data_processed)
    tr = pd.read_parquet(dp / f"train-{cfg.model_version if cfg else MODEL_TESTE}.parquet")
    va = pd.read_parquet(dp / f"valid-{cfg.model_version if cfg else MODEL_TESTE}.parquet")
    spec = json.loads(
        (dp / f"train-spec-{cfg.model_version if cfg else MODEL_TESTE}.json").read_text(
            encoding="utf-8"
        )
    )
    return resumo, tr, va, spec


# --- (a) marcar_span ------------------------------------------------------------


def test_marcar_span_insere_marcadores_na_superficie():
    assert marcar_span("o hulk decisivo", [[2, 6]]) == (
        "o [ENT]hulk[/ENT] decisivo"
    )


def test_marcar_span_preserva_emoji_e_acento():
    """🤡 e acento PRESERVADOS — sem lowercase, sem strip (D-12..14; BERTimbau
    cased; anti-padrão #1 do STACK)."""
    marcado = marcar_span("🤡 é o craque", [(6, 12)])
    assert marcado == "🤡 é o [ENT]craque[/ENT]"
    assert "🤡" in marcado and "é" in marcado


@pytest.mark.parametrize("spans_vazio", [[], None, float("nan")])
def test_marcar_span_sem_spans_devolve_texto_intacto(spans_vazio):
    """spans ausentes/vazios (incl. NaN do round-trip Parquet) → texto intacto."""
    assert marcar_span("texto sem span", spans_vazio) == "texto sem span"


def test_marcar_span_varios_spans_marca_todos():
    assert marcar_span("a e b", [(0, 1), (4, 5)]) == (
        "[ENT]a[/ENT] e [ENT]b[/ENT]"
    )


# --- stable_digest aceita bytes (contrato que o sha256 do spec consome) --------


def test_stable_digest_aceita_str_e_bytes_com_o_mesmo_hash():
    payload = "train-bertimbau-base-ft-test-v1.parquet"
    assert stable_digest(payload) == stable_digest(payload.encode("utf-8"))
    assert stable_digest(b"abc") == hashlib.sha256(b"abc").hexdigest()


# --- (b)(c)(d)(e)(f)(g)(h) builder ponta a ponta --------------------------------


def test_builder_descarta_sem_classe_e_nao_pontuavel_e_conta(insumos, paths):
    resumo, tr, va, spec = _roda(paths)
    todos = pd.concat([tr, va], ignore_index=True)
    ids_fora = {"00-91", "00-92"}  # sem_classe nao_pontuável + sem_classe puro
    for mid in ids_fora:
        assert mid not in set(todos["mention_id"]), (
            f"{mid} (sem_classe/nao_pontuavel) vazou para o treino"
        )
    assert resumo["n_sem_classe_descartadas"] == 8  # 2 por partida × 4
    assert resumo["n_nao_pontuaveis_descartadas"] == 4  # 1 por partida × 4
    assert spec["n_sem_classe_descartadas"] == 8
    assert spec["n_nao_pontuaveis_descartadas"] == 4


def test_builder_ambiguous_nao_filtra_e_entra_no_parquet(insumos, paths):
    resumo, tr, va, spec = _roda(paths)
    todos = pd.concat([tr, va], ignore_index=True)
    assert "00-90" in set(todos["mention_id"])  # ambiguous da partida A entrou
    n_amb = int(pd.concat([tr, va])["ambiguous"].fillna(False).astype(bool).sum())
    assert n_amb == 4  # 1 por partida — nenhum filtrado
    # 40 menções com classe (10 × 4) antes do cap; o treino entregue é CAPADO
    # (dominante ao teto), então o total das partições é 33 (23 treino + 10
    # validação) — e o spec carrega AMBOS os números honestamente
    assert resumo["n_com_classe_antes_do_cap"] == 40
    assert resumo["n_com_classe"] == 33
    assert resumo["n_descartados_pelo_cap"] == 7


def test_builder_exclui_held_out_injetado_com_contagem_e_sem_rastro(
    insumos, paths
):
    """Linha Santos (união D-37) injetada no silver → EXCLUÍDA estruturalmente
    ANTES de qualquer coisa, COM CONTAGEM honesta no spec (o cache silver é
    único e carrega legitimamente a fatia piloto Santos no dado real) —
    nenhuma linha/partida held-out em qualquer partição gravada (T-04B-01: o
    juiz cego D-27/D-37 sobrevive; a disjunção da lista RESULTANTE é
    afirmada, mold silver.py:636-645)."""
    silver, mentions = insumos["silver"], insumos["mentions"]
    held = sorted(HELD_OUT_MATCH_IDS)[0]
    silver_extra = silver + [_silver("99-99", held, "positivo")]
    _escreve_insumos(paths, silver_extra, mentions)
    resumo, tr, va, spec = _roda(paths)
    assert resumo["n_held_out_excluidas"] == 1
    assert held in resumo["held_out_excluidos"]
    for df in (tr, va):
        assert held not in set(df["match_id"].astype(str))
        assert "99-99" not in set(df["mention_id"].astype(str))
    assert set(spec["partidas_treino"]).isdisjoint(HELD_OUT_MATCH_IDS)
    assert set(spec["partidas_validacao"]).isdisjoint(HELD_OUT_MATCH_IDS)
    assert set(tr["match_id"].astype(str)).isdisjoint(HELD_OUT_MATCH_IDS)
    assert set(va["match_id"].astype(str)).isdisjoint(HELD_OUT_MATCH_IDS)


def test_builder_defesa_em_profundidade_split_recusa_held_out(
    insumos, paths, monkeypatch
):
    """2ª camada de defesa (T-04B-01): se a exclusão do builder for
    contornada (simulação — HELD_OUT_MATCH_IDS esvaziado NO namespace do
    dataset), o `dividir_por_partida` do 04-01 RECUSA com ValueError e NADA
    é gravado — a constante compartilhada protege o treino em DUAS camadas
    independentes (mold silver.py:636-645)."""
    import termometro.train.dataset as ds

    silver, mentions = insumos["silver"], insumos["mentions"]
    held = sorted(HELD_OUT_MATCH_IDS)[0]
    silver_extra = silver + [_silver("99-99", held, "positivo")]
    men_extra = mentions + [_mention("99-99", held, "gol do hulk", spans=[(7, 11)])]
    _escreve_insumos(paths, silver_extra, men_extra)
    monkeypatch.setattr(ds, "HELD_OUT_MATCH_IDS", frozenset())
    with pytest.raises(ValueError, match="held-out"):
        build_train_parquet(_cfg(), paths)
    assert list(Path(paths.data_processed).glob("train-*")) == []
    _escreve_insumos(paths, silver_extra, mentions)
    with pytest.raises(ValueError, match="held-out"):
        build_train_parquet(_cfg(), paths)
    gravados = list(Path(paths.data_processed).glob("train-*"))
    assert gravados == [], f"violação gravou arquivo: {gravados}"


def test_builder_cap_somente_no_treino_validacao_natural(insumos, paths):
    """(e) validação com distribuição NATURAL (compara n por classe antes/
    depois); treino capado ao teto (ordem contratual split → cap → pesos)."""
    resumo, tr, va, spec = _roda(paths)
    # expectativa natural da validação: contagens das partidas de validação
    # nos insumos COM classe (pós-descartes), antes de qualquer cap
    silver = pd.DataFrame.from_records(
        insumos["silver"], columns=list(SILVER_LABEL_COLUMNS)
    )
    com_classe = silver[silver["label"].isin(LABELS)]
    naturais = (
        com_classe[com_classe["match_id"].isin(spec["partidas_validacao"])]
        .groupby("label")["mention_id"]
        .count()
        .to_dict()
    )
    reais = va["label"].value_counts().to_dict()
    assert naturais == reais, (
        f"validação capada/alterada: natural {naturais} != gravado {reais}"
    )
    # treino: dominante capada ao teto (antes > depois), escassas inteiras
    assert spec["cap"]["cap_aplicado"] is True
    antes = {c: v["antes"] for c, v in spec["resumo_cap"].items()}
    depois = {c: v["depois"] for c, v in spec["resumo_cap"].items()}
    assert sum(depois.values()) == len(tr)
    dominante = spec["cap"]["dominante"]
    assert depois[dominante] < antes[dominante]  # cap reduziu a dominante
    for c in LABELS:
        if c != dominante:
            assert depois[c] == antes[c]  # escassas inteiras
    # pesos de classe na ordem LABELS, sobre o TREINO JÁ CAPADO
    assert list(spec["pesos"].keys()) == list(LABELS)


def test_builder_spec_fecha_e_sha256_bate(insumos, paths):
    """(f) identidade T-02C-01 sobre os artefatos gravados: soma das partições
    == n com classe; sha256 do spec == recálculo dos arquivos."""
    resumo, tr, va, spec = _roda(paths)
    dp = Path(paths.data_processed)
    assert len(tr) + len(va) == spec["n_com_classe"]
    assert spec["n_com_classe"] + spec["n_descartados_pelo_cap"] == (
        spec["n_com_classe_antes_do_cap"]
    )
    assert not tr["mention_id"].duplicated().any()
    assert not va["mention_id"].duplicated().any()
    assert set(spec["partidas_treino"]).isdisjoint(spec["partidas_validacao"])
    for nome in (
        f"train-{MODEL_TESTE}.parquet",
        f"valid-{MODEL_TESTE}.parquet",
    ):
        h = stable_digest((dp / nome).read_bytes())
        assert spec["sha256"][nome] == h, f"sha256 divergente: {nome}"
    assert spec["p99_palavras"]["treino"] >= 1
    assert "proxy" in spec.get("p99_ressalva", "").lower()


def test_builder_colunas_pinadas_e_label_id_na_ordem_labels(insumos, paths):
    resumo, tr, va, spec = _roda(paths)
    esperadas = ["mention_id", "match_id", "label", "label_id", "texto_marcado",
                 "ambiguous"]
    assert list(tr.columns) == esperadas
    assert list(va.columns) == esperadas
    for df in (tr, va):
        assert (df["label_id"] == df["label"].map(lambda c: LABELS.index(c))).all()
        assert df["texto_marcado"].str.contains("[ENT]").all()


def test_builder_determinismo_mesmos_insumos_mesma_seed(insumos, paths, tmp_path):
    """(g) mesmos insumos + mesma seed → mesmos BYTES de parquet (label_id e
    cap idênticos); spec igual exceto gerado_em."""
    from termometro.config import Paths

    resumo1, tr1, va1, spec1 = _roda(paths)
    outro = Paths(
        root=tmp_path / "outro",
        configs=tmp_path / "outro" / "configs",
        data_raw=tmp_path / "outro" / "data" / "raw",
        data_interim=paths.data_interim,  # MESMOS mentions (leitura)
        data_processed=tmp_path / "outro" / "data" / "processed",
        data_raw_sanitized=tmp_path / "outro" / "data" / "raw-sanitized",
        data_gold=paths.data_gold,  # MESMO silver (leitura)
        logs_cost=tmp_path / "outro" / "logs" / "cost",
        data_models=tmp_path / "outro" / "data" / "models",
        data_predictions=tmp_path / "outro" / "data" / "predictions",
    )
    resumo2, tr2, va2, spec2 = _roda(outro)
    dp1, dp2 = Path(paths.data_processed), Path(outro.data_processed)
    for nome in (f"train-{MODEL_TESTE}.parquet", f"valid-{MODEL_TESTE}.parquet"):
        assert stable_digest((dp1 / nome).read_bytes()) == stable_digest(
            (dp2 / nome).read_bytes()
        ), f"{nome} não é byte a byte determinístico"
    assert tr1["label_id"].tolist() == tr2["label_id"].tolist()
    spec1_sem_ts = {k: v for k, v in spec1.items() if k != "gerado_em"}
    spec2_sem_ts = {k: v for k, v in spec2.items() if k != "gerado_em"}
    assert spec1_sem_ts == spec2_sem_ts


def test_builder_mentions_ausente_levanta_filenotfound_nomeando_extract(
    insumos, paths
):
    """(h) match presente no silver SEM mentions parquet no disco →
    FileNotFoundError nomeando o comando que gera o insumo (mold
    sampling.py:174-189)."""
    silver, mentions = insumos["silver"], insumos["mentions"]
    M_X = "2026-09-04-brasileirao-epsilon-casa"
    silver_extra = silver + [_silver("77-77", M_X, "positivo")]
    _escreve_insumos(paths, silver_extra, mentions)  # mentions de M_X AUSENTE
    with pytest.raises(FileNotFoundError, match="termometro-extract"):
        build_train_parquet(_cfg(), paths)
    gravados = list(Path(paths.data_processed).glob("train-*"))
    assert gravados == [], "insumo ausente não pode gravar arquivo"


def test_builder_join_nao_fecha_nao_grava(insumos, paths):
    """mention do silver ausente nos mentions → erro alto (o join não fecha
    não grava — T-02C-01; nada de linha silenciosamente descartada)."""
    silver, mentions = insumos["silver"], insumos["mentions"]
    M_A2 = M_A
    men_faltante = [m for m in mentions if m["mention_id"] != "00-00"]
    _escreve_insumos(paths, silver, men_faltante)
    with pytest.raises(ValueError, match="fecha"):
        build_train_parquet(_cfg(), paths)
    gravados = list(Path(paths.data_processed).glob("train-*"))
    assert gravados == [], "join aberto gravou arquivo"


def test_builder_grava_arquivos_com_o_nome_do_model_version(insumos, paths):
    _roda(paths)
    dp = Path(paths.data_processed)
    assert (dp / f"train-{MODEL_TESTE}.parquet").exists()
    assert (dp / f"valid-{MODEL_TESTE}.parquet").exists()
    assert (dp / f"train-spec-{MODEL_TESTE}.json").exists()
