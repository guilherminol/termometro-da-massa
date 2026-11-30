"""Testes das filas da emenda de protocolo 2026-11-04 (quick task do dono
"melhorar o fine-tuning"): estabilidade temporal do gold + hard positives.

- fila_estabilidade: re-leitura ÀS CEGAS de ~170 menções do gold ~6 semanas
  depois da passada 1 (estende D-30/McHugh) — neutro INTEGRAL + metades
  positivo/negativo com ambíguas primeiro; a coluna label NUNCA sai na fila
  (cegueira ESTRUTURAL, mold fila_retest).
- fila_hard_positivos: auditoria COM o rótulo v4 visível dos POSITIVOS de
  comentários misto-negativos (regra MEDIDA: ≥2 classes no comentário e ≥1
  negativo) — held-out recusado loudly (mold build_audit_sample/T-03E-01).

Nenhum teste toca o repo real (fixtures sintéticas no schema pinado — mold
test_annotation_app.py); a contagem real (~137/120) é provada no resumo do
executor, não aqui.
"""

import inspect

import pandas as pd
import pytest

import termometro.annotation_app.app as app_module
from termometro.annotation_app.sampling import (
    ESTABILIDADE_FILA_COLUMNS,
    GOLD_LOTE_TAMANHO,
    SEED_ESTABILIDADE,
    fila_estabilidade,
)
from termometro.annotation_app.store import (
    ESTABILIDADE_ANNOTATIONS_NAME,
    GOLD_ANNOTATION_COLUMNS,
    PASSADA_ESTABILIDADE,
    SILVER_AUDIT_HARDPOS_NAME,
    append_annotation,
    resume_set,
)

# held-out da união D-37 (usado nos testes de recusa)
M_HO = "2026-09-09-sulamericana-santos-fora"
MT = "2026-09-12-brasileirao-fluminense-casa"  # ∉ held-out

# Schema pinado do gold_set.parquet (GOLD_SET_COLUMNS do cli.py — 11 colunas)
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


def _linha_gold(mid, label, ambiguous=False):
    return {
        "mention_id": mid,
        "comment_id": f"c_{mid}",
        "match_id": MT,
        "source": "x",
        "player_slug": "hulk",
        "label": label,
        "ambiguous": ambiguous,
        "nao_pontuavel": label == "sem_classe",
        "dificil": ambiguous,
        "spans": [[0, 4]],
        "text_original": f"texto da menção {mid}",
    }


def _gold_set_sintetico(
    n_neutro=10,
    n_pos_amb=100,
    n_pos_direto=30,
    n_neg_amb=100,
    n_neg_direto=30,
    n_sem_classe=5,
):
    """gold_set no schema pinado com pools FOLGADOS: cada metade tem ambíguas
    de sobra (> cota) — o seed-sorteio da fatia ambígua é sensível à seed."""
    linhas = []
    for i in range(n_neutro):
        linhas.append(_linha_gold(f"n{i:03d}", "neutro"))
    for i in range(n_pos_amb):
        linhas.append(_linha_gold(f"pa{i:03d}", "positivo", ambiguous=True))
    for i in range(n_pos_direto):
        linhas.append(_linha_gold(f"pd{i:03d}", "positivo"))
    for i in range(n_neg_amb):
        linhas.append(_linha_gold(f"na{i:03d}", "negativo", ambiguous=True))
    for i in range(n_neg_direto):
        linhas.append(_linha_gold(f"nd{i:03d}", "negativo"))
    for i in range(n_sem_classe):
        linhas.append(_linha_gold(f"s{i:03d}", "sem_classe"))
    return pd.DataFrame.from_records(linhas, columns=list(GOLD_SET_COLUMNS))


# --- fila_estabilidade: composição, cegueira e determinismo ----------------------


class TestFilaEstabilidade:
    def test_neutro_integral_e_alvo_atingido(self):
        """TODAS as menções neutro entram (a classe da dúvida central do κ
        intra-rater) e a fila fecha no alvo (170 = 10 neutro + 160 de fill)."""
        gold = _gold_set_sintetico()
        fila = fila_estabilidade(gold)
        neutro_ids = set(gold[gold["label"] == "neutro"]["mention_id"])
        assert neutro_ids <= set(fila["mention_id"])
        assert len(fila) == 170

    def test_metades_ambiguas_primeiro(self):
        """O fill é metade positivo / metade negativo, preenchido PRIMEIRO da
        pool ambígua (casos difíceis §7 — onde a instabilidade mora); com
        pools ambíguas folgadas, o fill inteiro é ambíguo."""
        gold = _gold_set_sintetico()
        fila = fila_estabilidade(gold)
        amb = fila["ambiguous"].fillna(False).astype(bool)
        # 10 neutros (não ambíguos) + 160 ambíguas do fill
        assert int(amb.sum()) == 160
        fill_ids = set(fila["mention_id"]) - set(
            gold[gold["label"] == "neutro"]["mention_id"]
        )
        pools_amb = set(gold[gold["ambiguous"].astype(bool)]["mention_id"])
        assert fill_ids <= pools_amb  # fill veio 100% da pool ambígua

    def test_metade_curta_ambigua_complemento_direto_preenche(self):
        """Pool ambígua CURTA entra INTEIRA (mold _subconjunto_retest) e o
        complemento da cota vem seed-sorteado das não-ambíguas."""
        gold = _gold_set_sintetico(n_pos_amb=4, n_neg_amb=100)
        fila = fila_estabilidade(gold, alvo=30)
        assert len(fila) == 30  # 10 neutro + 20 de fill (10 por metade)
        amb = fila["ambiguous"].fillna(False).astype(bool)
        assert int(amb.sum()) == 14  # 4 ambíguas do positivo + 10 do negativo
        pos_amb_ids = set(gold["mention_id"][gold["ambiguous"].astype(bool)]) & set(
            gold["mention_id"][gold["label"] == "positivo"]
        )
        fill_ids = set(fila["mention_id"]) - {
            m for m in gold["mention_id"][gold["label"] == "neutro"]
        }
        assert pos_amb_ids <= fill_ids  # a pool ambígua curta entrou inteira

    def test_cegueira_estrutural_label_fora_da_fila(self):
        """Prova ESTRUTURAL (mold fila_retest/T-03B-04): a coluna label é
        dropada — exibir o rótulo da passada 1 é impossível por construção,
        não por disciplina."""
        gold = _gold_set_sintetico()
        fila = fila_estabilidade(gold)
        assert "label" not in fila.columns
        assert list(fila.columns) == list(ESTABILIDADE_FILA_COLUMNS)

    def test_subset_do_gold_set(self):
        gold = _gold_set_sintetico()
        fila = fila_estabilidade(gold)
        assert set(fila["mention_id"]) <= set(gold["mention_id"])

    def test_determinismo_mesma_seed_mesma_fila(self):
        gold = _gold_set_sintetico()
        pd.testing.assert_frame_equal(
            fila_estabilidade(gold), fila_estabilidade(gold)
        )

    def test_seed_diferente_muda_o_fill(self):
        """Mesma entrada + seed diferente → fill seed-sorteado diferente (o
        neutro integral é comum; o sorteio da pool ambígua é que muda)."""
        gold = _gold_set_sintetico()
        f1 = fila_estabilidade(gold, seed=SEED_ESTABILIDADE)
        f2 = fila_estabilidade(gold, seed=SEED_ESTABILIDADE + 1)
        neutro_ids = set(gold[gold["label"] == "neutro"]["mention_id"])
        fill1 = set(f1["mention_id"]) - neutro_ids
        fill2 = set(f2["mention_id"]) - neutro_ids
        assert fill1 != fill2
        assert neutro_ids <= set(f1["mention_id"])
        assert neutro_ids <= set(f2["mention_id"])

    def test_sem_classe_nunca_entra(self):
        """sem_classe (D-21) não tem classe cuja estabilidade medir — fora do
        fill, que vem só das metades positivo/negativo."""
        gold = _gold_set_sintetico()
        fila = fila_estabilidade(gold)
        sem_ids = set(gold[gold["label"] == "sem_classe"]["mention_id"])
        assert not (sem_ids & set(fila["mention_id"]))

    def test_ordem_as_cegas_lote_e_seed_gravados(self):
        """Ordem às cegas determinística (canonical sort → UM shuffle com a
        seed do módulo) + coluna seed gravada (auditável, T-03B-04)."""
        gold = _gold_set_sintetico()
        fila = fila_estabilidade(gold)
        assert fila["seed"].nunique() == 1
        assert int(fila["seed"].iloc[0]) == SEED_ESTABILIDADE
        assert fila["ordem"].tolist() == list(range(1, len(fila) + 1))
        assert fila["lote"].tolist() == [
            (o - 1) // GOLD_LOTE_TAMANHO + 1 for o in fila["ordem"]
        ]
        ordem_fila = fila.sort_values("ordem")["mention_id"].tolist()
        assert ordem_fila != sorted(ordem_fila)  # re-embaralhada, não canônica

    def test_gold_set_sem_label_recusado(self):
        gold = _gold_set_sintetico().drop(columns=["label"])
        with pytest.raises(ValueError, match="label"):
            fila_estabilidade(gold)

    def test_mention_id_duplicado_recusado(self):
        gold = pd.concat([_gold_set_sintetico(n_neutro=3), _gold_set_sintetico(n_neutro=3)])
        with pytest.raises(ValueError, match="duplicad"):
            fila_estabilidade(gold)


# --- store: passada 3 = estabilidade, parquet PRÓPRIO ----------------------------


class TestStoreEstabilidade:
    def test_constantes_da_emenda(self):
        """passada tipada numérica no store (gold_annotations tem 1 e 2
        int64) → a estabilidade é a passada 3; mapeamento registrado na
        emenda de protocolo de 2026-11-04. Parquet PRÓPRIO (mold gate.py)."""
        assert PASSADA_ESTABILIDADE == 3
        assert isinstance(PASSADA_ESTABILIDADE, int)
        assert ESTABILIDADE_ANNOTATIONS_NAME == "estabilidade_annotations.parquet"

    def test_append_passada_3_round_trip_isolado(self, tmp_path):
        """append_annotation reusado com passada 3 no parquet PRÓPRIO; a
        retomada lê do arquivo e a passada 3 não vaza para leituras de 1/2."""
        parquet = tmp_path / ESTABILIDADE_ANNOTATIONS_NAME
        append_annotation(
            {"mention_id": "n001", "passada": PASSADA_ESTABILIDADE,
             "label": "positivo", "seed_ordem": SEED_ESTABILIDADE},
            parquet,
        )
        append_annotation(
            {"mention_id": "n002", "passada": PASSADA_ESTABILIDADE,
             "label": "neutro", "seed_ordem": SEED_ESTABILIDADE},
            parquet,
        )
        assert resume_set(PASSADA_ESTABILIDADE, parquet) == {"n001", "n002"}
        assert resume_set(1, parquet) == set()
        assert resume_set(2, parquet) == set()
        df = pd.read_parquet(parquet)
        assert list(df.columns) == list(GOLD_ANNOTATION_COLUMNS)

    def test_primeiro_vence_na_passada_3(self, tmp_path):
        """Re-anotar a mesma menção na estabilidade NÃO sobrescreve (mold
        append_annotation — o rótulo às cegas é imutável)."""
        parquet = tmp_path / ESTABILIDADE_ANNOTATIONS_NAME
        rec = {"mention_id": "n001", "passada": PASSADA_ESTABILIDADE,
               "label": "positivo", "seed_ordem": SEED_ESTABILIDADE}
        append_annotation(rec, parquet)
        append_annotation({**rec, "label": "negativo"}, parquet)
        df = pd.read_parquet(parquet)
        assert len(df) == 1
        assert df["label"].iloc[0] == "positivo"


# --- wiring do modo estabilidade no app ------------------------------------------


class TestModoEstabilidade:
    def test_carregar_gold_set_mensagem_nomeia_finalize(self, tmp_path):
        """gold_set ausente → FileNotFoundError nomeando o comando que o
        produz (mold _carregar_manifest)."""
        from termometro.annotation_app import sampling as _s

        paths = _paths_stub(tmp_path)
        with pytest.raises(FileNotFoundError, match="termometro-gold"):
            app_module._carregar_gold_set(paths)

    def test_fila_estabilidade_records_sem_label_spans_normalizados(self):
        """Records do modo: sem chave label (cegueira estrutural) e spans como
        lista nativa de pares int (mold _spans_py/T-03B-05)."""
        gold = _gold_set_sintetico()
        records = app_module._fila_estabilidade(gold)
        assert len(records) == 170
        primeiro = records[0]
        assert "label" not in primeiro
        assert isinstance(primeiro["spans"], list)
        assert primeiro["spans"] == [[0, 4]]
        assert primeiro["ordem"] == records[0]["ordem"]

    def test_radio_do_app_tem_o_modo_estabilidade(self):
        """O rádio de modos do app lança estabilidade (blind) — é assim que os
        modos existentes são lançados via `uv run termometro-annotate-app`. O
        modo auditoria_hardpos entra com o RED do componente hard-pos."""
        fonte = inspect.getsource(app_module.render_app)
        assert '"estabilidade"' in fonte
        assert '"auditoria_hardpos"' in fonte


# --- fila_hard_positivos: regra MEDIDA, held-out recusado, determinismo ----------

from termometro.annotation_app.sampling import (  # noqa: E402
    HARDPOS_FILA_COLUMNS,
    SEED_HARDPOS,
    fila_hard_positivos,
)

# Schema pinado do cache silver (SILVER_LABEL_COLUMNS do annotate/silver.py)
SILVER_LABEL_COLUMNS = (
    "mention_id",
    "match_id",
    "source",
    "model_id",
    "prompt_version",
    "label",
    "confidence",
    "justificativa",
    "custo_usd",
    "ts",
    "truncado",
)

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


def _linha_silver(mid, match, label):
    return {
        "mention_id": mid,
        "match_id": match,
        "source": "x",
        "model_id": "m",
        "prompt_version": "v4",
        "label": label,
        "confidence": 0.9,
        "justificativa": f"justificativa {mid}",
        "custo_usd": 0.0,
        "ts": "t",
        "truncado": False,
    }


def _linha_mention(mid, comment):
    return {
        "mention_id": mid,
        "comment_id": comment,
        "match_id": MT,
        "source": "x",
        "player_slug": "hulk",
        "ambiguous": False,
        "nao_pontuavel": False,
        "spans": [[0, 4]],
        "matched_aliases": ["hulk"],
        "text_original": f"texto {mid}",
        "text_norm": f"texto {mid}",
        "author_hash": "h",
        "lang": "pt",
    }


def _silver_hardpos():
    """Cache silver sintético da fatia de TREINO cobrindo a regra MEDIDA:
    - c1 = misto-negativo (m1 pos, m2 neg, m12 pos) → fila: m1, m12
    - c2 = misto SEM negativo (m3 pos, m4 neu) → fora
    - c3 = classe única (m5 pos) → fora
    - c4 = misto-negativo (m6 neg, m7 neu, m8 pos) → fila: m8
    - c5 = sem_classe não define classe (m9 sem_classe, m10 pos, m11 neg) →
      misto-negativo → fila: m10
    - m13 = negativo SEM row de mentions → contado no resumo, fora da fila
    """
    silver = pd.DataFrame.from_records(
        [
            _linha_silver("m1", MT, "positivo"),
            _linha_silver("m2", MT, "negativo"),
            _linha_silver("m12", MT, "positivo"),
            _linha_silver("m3", MT, "positivo"),
            _linha_silver("m4", MT, "neutro"),
            _linha_silver("m5", MT, "positivo"),
            _linha_silver("m6", MT, "negativo"),
            _linha_silver("m7", MT, "neutro"),
            _linha_silver("m8", MT, "positivo"),
            _linha_silver("m9", MT, "sem_classe"),
            _linha_silver("m10", MT, "positivo"),
            _linha_silver("m11", MT, "negativo"),
            _linha_silver("m13", MT, "negativo"),  # sem row de mentions
        ],
        columns=list(SILVER_LABEL_COLUMNS),
    )
    mentions = pd.DataFrame.from_records(
        [
            _linha_mention("m1", "c1"),
            _linha_mention("m2", "c1"),
            _linha_mention("m12", "c1"),
            _linha_mention("m3", "c2"),
            _linha_mention("m4", "c2"),
            _linha_mention("m5", "c3"),
            _linha_mention("m6", "c4"),
            _linha_mention("m7", "c4"),
            _linha_mention("m8", "c4"),
            _linha_mention("m9", "c5"),
            _linha_mention("m10", "c5"),
            _linha_mention("m11", "c5"),
        ],
        columns=list(MENTION_COLUMNS),
    )
    return silver, mentions


class TestFilaHardPositivos:
    def test_regra_medida_positivos_de_misto_negativos(self):
        """Fila = SOMENTE os POSITIVOS dos comentários misto-negativos
        (≥2 classes e ≥1 negativo): {m1, m12, m8, m10}; positivos de misto
        sem negativo (m3), de classe única (m5) e os irmãos negativo/neutro
        ficam fora."""
        silver, mentions = _silver_hardpos()
        fila, resumo = fila_hard_positivos(silver, mentions)
        assert set(fila["mention_id"]) == {"m1", "m12", "m8", "m10"}

    def test_fila_somente_positivos_com_o_rotulo_v4_visivel(self):
        """O rótulo auditado (lado B do κ) viaja na fila como label_silver —
        e a fila é 100% positivo (a regra MEDE, não sorteia)."""
        silver, mentions = _silver_hardpos()
        fila, _ = fila_hard_positivos(silver, mentions)
        assert (fila["label_silver"] == "positivo").all()
        assert "confidence" in fila.columns and "justificativa" in fila.columns

    def test_schema_pinado_da_fila(self):
        silver, mentions = _silver_hardpos()
        fila, _ = fila_hard_positivos(silver, mentions)
        assert list(fila.columns) == list(HARDPOS_FILA_COLUMNS)
        assert fila["seed"].nunique() == 1
        assert int(fila["seed"].iloc[0]) == SEED_HARDPOS
        assert fila["ordem"].tolist() == list(range(1, len(fila) + 1))
        assert fila["lote"].tolist() == [
            (o - 1) // GOLD_LOTE_TAMANHO + 1 for o in fila["ordem"]
        ]

    def test_determinismo_mesma_seed_mesma_fila(self):
        silver, mentions = _silver_hardpos()
        f1, _ = fila_hard_positivos(silver, mentions)
        f2, _ = fila_hard_positivos(silver, mentions)
        pd.testing.assert_frame_equal(f1, f2)

    def test_held_out_recusado_loudly(self):
        """Fatia entregue com partida held-out → ValueError ANTES de qualquer
        join (mold build_audit_sample/T-03E-01: a auditoria é do TREINO — a
        união D-37 é o juiz cego do piloto)."""
        silver, mentions = _silver_hardpos()
        silver_ho = pd.concat(
            [silver, pd.DataFrame.from_records([_linha_silver("hx", M_HO, "positivo")])]
        )
        with pytest.raises(ValueError, match="held-out"):
            fila_hard_positivos(silver_ho, mentions)

    def test_mention_id_duplicado_recusado(self):
        silver, mentions = _silver_hardpos()
        silver_dup = pd.concat([silver, silver.iloc[[0]]])
        with pytest.raises(ValueError, match="duplicad"):
            fila_hard_positivos(silver_dup, mentions)

    def test_resumo_carrega_a_contabilidade_da_regra(self):
        """Resumo auditável: mistos, misto-negativos, comentários da fila,
        sem_classe fora e menções do cache sem row de mentions."""
        silver, mentions = _silver_hardpos()
        fila, resumo = fila_hard_positivos(silver, mentions)
        assert resumo["total"] == 4
        assert resumo["n_comentarios_fila"] == 3
        assert resumo["n_comentarios_mistos"] == 4  # c1, c2, c4, c5
        assert resumo["n_misto_negativos"] == 3  # c1, c4, c5
        assert resumo["fora_da_fila_sem_classe"] == 1
        assert resumo["cache_sem_row_de_mentions"] == 1
        assert resumo["seed"] == SEED_HARDPOS


# --- wiring do modo auditoria_hardpos no app -------------------------------------


class TestModoAuditoriaHardpos:
    def _escrever_cache(self, tmp_path, registros):
        from termometro.annotate.silver import silver_cache_path

        cache_dir = silver_cache_path(_paths_stub(tmp_path)).parent
        cache_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame.from_records(registros, columns=list(SILVER_LABEL_COLUMNS)).to_parquet(
            silver_cache_path(_paths_stub(tmp_path))
        )

    def test_fila_hardpos_records_da_fatia_de_treino(self, tmp_path):
        """_fila_hardpos lê o cache ÚNICO, descarta a fatia held-out do piloto
        (o cache é compartilhado por corpora), cruza com os mentions parquets
        de treino e devolve records com spans normalizadas + resumo."""
        from termometro.annotation_app.app import _fila_hardpos

        silver, mentions = _silver_hardpos()
        # o cache real TAMBÉM tem a fatia do piloto (held-out) — o caller
        # filtra; a fila nunca a vê
        pilot = [_linha_silver(f"ho{i:03d}", M_HO, "positivo") for i in range(5)]
        self._escrever_cache(tmp_path, silver.to_dict("records") + pilot)
        interim = _paths_stub(tmp_path).data_interim
        interim.mkdir(parents=True, exist_ok=True)
        mentions.to_parquet(interim / f"mentions_{MT}_x.parquet")

        records, resumo = _fila_hardpos(_paths_stub(tmp_path))

        assert resumo["total"] == 4
        ids = {r["mention_id"] for r in records}
        assert ids == {"m1", "m12", "m8", "m10"}
        assert not any(m.startswith("ho") for m in ids)
        primeiro = records[0]
        assert isinstance(primeiro["spans"], list)
        assert primeiro["label_silver"] == "positivo"

    def test_cache_sem_fatia_de_treino_recusado(self, tmp_path):
        """Cache com SÓ held-out (piloto) → FileNotFoundError honesta (mold
        _fila_auditoria — o app nunca abre sem o que auditar)."""
        from termometro.annotation_app.app import _fila_hardpos

        pilot = [_linha_silver(f"ho{i:03d}", M_HO, "positivo") for i in range(5)]
        self._escrever_cache(tmp_path, pilot)

        with pytest.raises(FileNotFoundError, match="TREINO"):
            _fila_hardpos(_paths_stub(tmp_path))

    def test_store_hardpos_proprio_e_mold_auditoria(self, tmp_path):
        """append_audit reusado no parquet PRÓPRIO da emenda — mesmo schema
        AUDIT_COLUMNS, primeiro vence por mention_id (mold gate_d35)."""
        from termometro.annotation_app.store import (
            AUDIT_COLUMNS,
            append_audit,
            resume_audit,
        )

        assert SILVER_AUDIT_HARDPOS_NAME == "silver_audit_hardpos.parquet"
        parquet = tmp_path / SILVER_AUDIT_HARDPOS_NAME
        append_audit(
            {"mention_id": "m1", "label_silver": "positivo",
             "label_humano": "positivo", "acao": "confirmar"},
            parquet,
        )
        append_audit(
            {"mention_id": "m1", "label_silver": "positivo",
             "label_humano": "negativo", "acao": "corrigir"},
            parquet,
        )
        df = pd.read_parquet(parquet)
        assert len(df) == 1  # primeiro vence — o julgamento é imutável
        assert list(df.columns) == list(AUDIT_COLUMNS)
        assert resume_audit(parquet) == {"m1"}


def _paths_stub(tmp_path):
    """Paths stub (mold test_annotation_app.paths_stub)."""
    from termometro.config import Paths

    return Paths(
        root=tmp_path,
        configs=tmp_path / "configs",
        data_raw=tmp_path / "data" / "raw",
        data_interim=tmp_path / "data" / "interim",
        data_processed=tmp_path / "data" / "processed",
        data_raw_sanitized=tmp_path / "data" / "raw-sanitized",
        logs_cost=tmp_path / "logs" / "cost",
        data_gold=tmp_path / "data" / "gold",
        data_models=tmp_path / "data" / "models",
        data_predictions=tmp_path / "data" / "predictions",
    )
