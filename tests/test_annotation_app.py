"""Testes do mini-app D-32 (03-02): store em arquivo, lógica pura e smoke de import.

Nenhum teste toca o repo real (fixture paths com tmp_path) e NENHUM teste sobe
servidor Streamlit: a lógica de navegação é PURA (sem st.*) e o smoke valida o
import do módulo. A durabilidade em ARQUIVO (Pitfall 1 — st.session_state morre
no reload) é afirmada pelo round-trip do store.
"""

import inspect
import json
import re
from pathlib import Path

import pandas as pd
import pytest

import termometro.annotation_app.app as app_module
from termometro.annotation_app.app import (
    lote_de,
    marcar_spans,
    proxima_pendente,
)
from termometro.annotation_app.sampling import (
    GOLD_LOTE_TAMANHO,
    GOLD_MANIFEST_COLUMNS,
    GOLD_RETEST_ALVO,
    GOLD_SEED,
    SEED_RETEST,
    fila_retest,
)
from termometro.annotation_app.store import (
    ANOTACAO_LOG_NAME,
    AUDIT_COLUMNS,
    DUVIDA_LOG_KEYS,
    GOLD_ANNOTATIONS_NAME,
    GOLD_ANNOTATION_COLUMNS,
    LABEL_DOMAIN,
    append_annotation,
    log_duvida,
    resume_set,
)

# --- schema pinado --------------------------------------------------------------


class TestSchema:
    def test_colunas_de_anotacao_pinadas_na_ordem(self):
        assert GOLD_ANNOTATION_COLUMNS == (
            "mention_id",
            "passada",
            "label",
            "nota_duvida",
            "annotated_at",
            "seed_ordem",
        )
        assert GOLD_ANNOTATION_COLUMNS[0] == "mention_id"

    def test_dominio_de_label_fechado(self):
        """D-26 (3 classes) + D-21 (nao_pontuável → sem_classe). Nenhum outro
        valor entra no parquet — a validação é do store, antes de gravar."""
        assert LABEL_DOMAIN == ("positivo", "neutro", "negativo", "sem_classe")

    def test_nenhum_campo_de_autor_no_schema(self):
        """T-03B-02: o schema de anotação e o log de dúvidas NÃO têm campo de
        autor/identidade (o corpus já chega com author_hash/@_anon — D-10/D-22)."""
        texto = " ".join(GOLD_ANNOTATION_COLUMNS) + " " + " ".join(DUVIDA_LOG_KEYS)
        for proibido in ("author", "handle", "user", "username", "comment_id"):
            assert proibido not in texto.lower()


# --- store: round-trip em arquivo (Pitfall 1) -----------------------------------


class TestStore:
    def test_append_grava_no_arquivo_e_resume_set_le_do_arquivo(self, tmp_path):
        parquet = tmp_path / GOLD_ANNOTATIONS_NAME
        append_annotation(
            {"mention_id": "aaaa", "passada": 1, "label": "positivo", "seed_ordem": GOLD_SEED},
            parquet,
        )
        append_annotation(
            {"mention_id": "bbbb", "passada": 1, "label": "negativo", "seed_ordem": GOLD_SEED},
            parquet,
        )
        append_annotation(
            {"mention_id": "cccc", "passada": 2, "label": "neutro", "seed_ordem": SEED_RETEST},
            parquet,
        )
        # A retomada lê do ARQUIVO — um objeto novo carregado do disco tem o SET.
        anotados = resume_set(1, parquet)
        assert anotados == {"aaaa", "bbbb"}
        assert resume_set(2, parquet) == {"cccc"}

    def test_resume_set_arquivo_ausente_e_conjunto_vazio(self, tmp_path):
        assert resume_set(1, tmp_path / "não-existe.parquet") == set()

    def test_primeiro_vence_nao_duplica_nem_sobrescreve(self, tmp_path):
        """Re-anotar a mesma menção na mesma passada NÃO muda o rótulo às cegas
        (correção de engano é caso de auditoria, não de re-anotação)."""
        parquet = tmp_path / GOLD_ANNOTATIONS_NAME
        append_annotation(
            {"mention_id": "aaaa", "passada": 1, "label": "positivo", "seed_ordem": GOLD_SEED},
            parquet,
        )
        append_annotation(
            {"mention_id": "aaaa", "passada": 1, "label": "negativo", "seed_ordem": GOLD_SEED},
            parquet,
        )
        df = pd.read_parquet(parquet)
        assert len(df) == 1
        assert df["label"].iloc[0] == "positivo"  # o primeiro rótulo permanece
        # A MESMA menção em passada DISTINTA é um registro independente (D-30).
        append_annotation(
            {"mention_id": "aaaa", "passada": 2, "label": "negativo", "seed_ordem": SEED_RETEST},
            parquet,
        )
        assert len(pd.read_parquet(parquet)) == 2

    def test_label_fora_do_dominio_recusado_antes_de_gravar(self, tmp_path):
        parquet = tmp_path / GOLD_ANNOTATIONS_NAME
        with pytest.raises(ValueError, match="domínio"):
            append_annotation({"mention_id": "aaaa", "passada": 1, "label": "muito_bom"}, parquet)
        assert not parquet.exists()

    def test_annotated_at_preenchido_pelo_store(self, tmp_path):
        """100% dos rótulos com timestamp (base do intervalo ≥7 dias da 2ª
        passada, D-30) — o store garante, o app não precisa lembrar."""
        parquet = tmp_path / GOLD_ANNOTATIONS_NAME
        append_annotation({"mention_id": "aaaa", "passada": 1, "label": "neutro"}, parquet)
        df = pd.read_parquet(parquet)
        assert df["annotated_at"].notna().all()
        assert re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", df["annotated_at"].iloc[0]
        )

    def test_nenhum_part_residual_apos_gravacao(self, tmp_path):
        """Gravação atômica (tmp .part + os.replace): crash nunca deixa parquet
        corrompido nem resíduo .part (T-03B-03)."""
        parquet = tmp_path / GOLD_ANNOTATIONS_NAME
        for mid in ("aaaa", "bbbb", "cccc"):
            append_annotation({"mention_id": mid, "passada": 1, "label": "positivo"}, parquet)
        assert list(tmp_path.glob("*.part")) == []
        assert len(pd.read_parquet(parquet)) == 3

    def test_log_duvida_append_only_utf8_ensure_ascii_false(self, tmp_path):
        """Mold cost_ledger: JSONL append-only UTF-8 com ensure_ascii=False —
        🤡 e acentos atravessam sem corrupção (Pitfall 7)."""
        log = tmp_path / ANOTACAO_LOG_NAME
        log_duvida({"mention_id": "aaaa", "passada": 1, "nota": "ironia com 🤡? kkk"}, log)
        log_duvida({"mention_id": "bbbb", "passada": 1, "nota": "colisão de dicionário"}, log)
        linhas = log.read_text(encoding="utf-8").splitlines()
        assert len(linhas) == 2
        assert "🤡" in linhas[0]  # ensure_ascii=False — emoji cru no arquivo
        primeira = json.loads(linhas[0])
        assert set(primeira) == set(DUVIDA_LOG_KEYS)
        assert primeira["ts"] and primeira["mention_id"] == "aaaa"


# --- lógica pura do app (sem streamlit) ------------------------------------------


def _fila(n):
    return [{"mention_id": f"m{i:03d}", "ordem": i + 1} for i in range(n)]


class TestLogicaPura:
    def test_proxima_pendente_pula_anotadas(self):
        fila = _fila(4)
        pendente = proxima_pendente(fila, {"m001"})
        assert pendente["mention_id"] == "m000"
        pendente = proxima_pendente(fila, {"m000", "m001"})
        assert pendente["mention_id"] == "m002"

    def test_proxima_pendente_fila_completa_e_none(self):
        fila = _fila(2)
        assert proxima_pendente(fila, {"m000", "m001"}) is None
        assert proxima_pendente(fila, set())["mention_id"] == "m000"

    def test_lote_de_quebra_a_cada_50(self):
        assert lote_de(1) == 1
        assert lote_de(GOLD_LOTE_TAMANHO) == 1
        assert lote_de(GOLD_LOTE_TAMANHO + 1) == 2
        assert lote_de(2 * GOLD_LOTE_TAMANHO) == 2
        assert lote_de(2 * GOLD_LOTE_TAMANHO + 1) == 3

    def test_marcar_spans_destaca_offsets_do_texto_original(self):
        texto = "O Hulk foi bem demais, mas o Scarpa sumiu"
        marcado = marcar_spans(texto, [[2, 6], [29, 35]])
        assert marcado == "O «Hulk» foi bem demais, mas o «Scarpa» sumiu"

    def test_marcar_spans_com_spans_none_ou_vazios(self):
        assert marcar_spans("texto", None) == "texto"
        assert marcar_spans("texto", []) == "texto"

    def test_marcar_spans_ordem_qualquer_preserva_offsets(self):
        texto = "abcdef"
        assert marcar_spans(texto, [[0, 2], [4, 6]]) == "«ab»cd«ef»"
        assert marcar_spans(texto, [[4, 6], [0, 2]]) == "«ab»cd«ef»"

    def test_marcar_spans_aceita_ndarray_do_parquet(self):
        # regressao T-03B-05: o round-trip parquet devolve spans como ndarray;
        # truthy-check de ndarray levanta ValueError (ambiguidade).
        import numpy as np

        marcado = marcar_spans("abcdef", np.array([[0, 2], [4, 6]]))
        assert marcado == "«ab»cd«ef»"


# --- fila da 2ª passada (D-30: re-embaralhada, nunca mostra rótulo anterior) -----


def _manifest_sintetico(n_dificil=60, n_simples=60, n_naopont=10):
    """Manifest no schema pinado (18 colunas) — 60 difíceis + 60 simples +
    10 nao_pontuáveis, ordem 1..N já na ordem às cegas da 1ª passada."""
    linhas = []
    ordem = 0
    for i in range(n_dificil):
        ordem += 1
        linhas.append({
            "mention_id": f"d{i:03d}", "comment_id": f"c{i}", "match_id": "m",
            "source": "x", "player_slug": f"p{i}", "ambiguous": False,
            "nao_pontuavel": False, "spans": [[0, 1]], "matched_aliases": ["a"],
            "text_original": "t", "text_norm": "t", "author_hash": "h", "lang": "pt",
            "dificil": True, "segunda_passada": False, "lote": (ordem - 1) // GOLD_LOTE_TAMANHO + 1,
            "ordem": ordem, "seed": GOLD_SEED,
        })
    for i in range(n_simples):
        ordem += 1
        linhas.append({
            "mention_id": f"s{i:03d}", "comment_id": f"c{i}", "match_id": "m",
            "source": "x", "player_slug": f"q{i}", "ambiguous": False,
            "nao_pontuavel": False, "spans": [[0, 1]], "matched_aliases": ["a"],
            "text_original": "t", "text_norm": "t", "author_hash": "h", "lang": "pt",
            "dificil": False, "segunda_passada": False,
            "lote": (ordem - 1) // GOLD_LOTE_TAMANHO + 1, "ordem": ordem, "seed": GOLD_SEED,
        })
    for i in range(n_naopont):
        ordem += 1
        linhas.append({
            "mention_id": f"n{i:03d}", "comment_id": f"c{i}", "match_id": "m",
            "source": "x", "player_slug": f"r{i}", "ambiguous": False,
            "nao_pontuavel": True, "spans": [[0, 1]], "matched_aliases": ["a"],
            "text_original": "t", "text_norm": "t", "author_hash": "h", "lang": "pt",
            "dificil": False, "segunda_passada": False,
            "lote": (ordem - 1) // GOLD_LOTE_TAMANHO + 1, "ordem": ordem, "seed": GOLD_SEED,
        })
    return pd.DataFrame.from_records(linhas, columns=list(GOLD_MANIFEST_COLUMNS))


class TestFilaGold:
    def test_fila_do_modo_gold_normaliza_spans_ndarray_do_parquet(self, tmp_path):
        # regressao T-03B-05: o caminho real e manifest -> parquet ->
        # read_parquet -> to_dict("records"); sem normalizacao, spans chega
        # como ndarray e o app quebra ao exibir (ValueError de verdade ambigua).
        man = _manifest_sintetico(n_dificil=2, n_simples=1, n_naopont=1)
        caminho = tmp_path / "gold_manifest.parquet"
        man.to_parquet(caminho)
        lido = pd.read_parquet(caminho)

        fila, passada, seed = app_module._fila_do_modo("gold", lido)

        assert passada == 1 and seed == GOLD_SEED
        assert all(isinstance(r["spans"], list) for r in fila)
        pendente = fila[0]
        assert pendente["ordem"] == 1
        assert marcar_spans(pendente["text_original"], pendente["spans"]) == "«t»"


class TestFilaRetest:
    def test_subconjunto_completo_re_embaralhado_e_deterministico(self):
        man = _manifest_sintetico()
        # marca 100 pontuáveis (50 difíceis + 50 simples) como segunda_passada
        pontuaveis = man.index[~man["nao_pontuavel"].astype(bool)]
        escolha = pontuaveis[: GOLD_RETEST_ALVO]
        man.loc[escolha, "segunda_passada"] = True
        fila1 = fila_retest(man)
        fila2 = fila_retest(man)
        pd.testing.assert_frame_equal(fila1, fila2)  # determinística
        assert len(fila1) == GOLD_RETEST_ALVO
        assert fila1["segunda_passada"].astype(bool).all()
        assert set(fila1["mention_id"]) == set(man.loc[escolha, "mention_id"])

    def test_ordem_da_2a_passada_e_distinta_da_1a(self):
        """D-30: a fila da 2ª passada NÃO repete a ordem da 1ª (re-embaralhada
        com seed própria) — memória de posição não ajuda o anotador."""
        man = _manifest_sintetico()
        pontuaveis = man.index[~man["nao_pontuavel"].astype(bool)]
        man.loc[pontuaveis[: GOLD_RETEST_ALVO], "segunda_passada"] = True
        fila = fila_retest(man)
        ordem_1a = man[man["segunda_passada"].astype(bool)].sort_values("ordem")[
            "mention_id"
        ].tolist()
        assert fila["mention_id"].tolist() != ordem_1a

    def test_fila_nao_tem_nenhum_caminho_para_rotulo_da_1a_passada(self):
        """Prova ESTRUTURAL (T-03B-04/Pitfall 3): a fila vem do manifest, cujo
        schema pinado não tem coluna de classe — exibir o rótulo da passada 1 é
        impossível por construção, não por disciplina."""
        man = _manifest_sintetico()
        pontuaveis = man.index[~man["nao_pontuavel"].astype(bool)]
        man.loc[pontuaveis[: GOLD_RETEST_ALVO], "segunda_passada"] = True
        fila = fila_retest(man)
        assert "label" not in fila.columns
        registro = fila.to_dict("records")[0]
        assert set(registro) <= set(GOLD_MANIFEST_COLUMNS)


# --- modo auditoria RIGOR-05 (03-05): store + fila -------------------------------


class TestStoreAudit:
    def test_append_audit_round_trip_e_resume_audit_le_do_arquivo(self, tmp_path):
        """Julgamento gravado NO CLIQUE em Parquet atômico; a retomada lê do
        ARQUIVO (mold resume_set — Pitfall 1), sem passada (a auditoria é
        single-pass)."""
        from termometro.annotation_app.store import (
            SILVER_AUDIT_NAME,
            append_audit,
            resume_audit,
        )

        parquet = tmp_path / SILVER_AUDIT_NAME
        append_audit(
            {
                "mention_id": "aaaa",
                "label_silver": "positivo",
                "label_humano": "positivo",
                "acao": "confirmar",
            },
            parquet,
        )
        append_audit(
            {
                "mention_id": "bbbb",
                "label_silver": "neutro",
                "label_humano": "negativo",
                "acao": "corrigir",
                "nota_duvida": "ironia com kkk",
            },
            parquet,
        )
        df = pd.read_parquet(parquet)
        assert len(df) == 2
        assert set(df.columns) == set(AUDIT_COLUMNS)
        assert resume_audit(parquet) == {"aaaa", "bbbb"}
        assert resume_audit(tmp_path / "não-existe.parquet") == set()

    def test_append_audit_primeiro_vence_nao_duplica(self, tmp_path):
        from termometro.annotation_app.store import (
            SILVER_AUDIT_NAME,
            append_audit,
        )

        parquet = tmp_path / SILVER_AUDIT_NAME
        rec = {
            "mention_id": "aaaa",
            "label_silver": "positivo",
            "label_humano": "positivo",
            "acao": "confirmar",
        }
        append_audit(rec, parquet)
        append_audit(rec, parquet)  # re-clique / re-render
        assert len(pd.read_parquet(parquet)) == 1

    def test_acao_e_label_humano_fora_do_dominio_recusados(self, tmp_path):
        from termometro.annotation_app.store import (
            SILVER_AUDIT_NAME,
            append_audit,
        )

        parquet = tmp_path / SILVER_AUDIT_NAME
        base = {"mention_id": "aaaa", "label_silver": "positivo"}
        with pytest.raises(ValueError, match="acao"):
            append_audit({**base, "label_humano": "positivo", "acao": "talvez"}, parquet)
        with pytest.raises(ValueError, match="domínio"):
            append_audit(
                {**base, "label_humano": "muito_bom", "acao": "corrigir"}, parquet
            )
        with pytest.raises(ValueError, match="mention_id"):
            append_audit(
                {"label_silver": "positivo", "label_humano": "positivo",
                 "acao": "confirmar"},
                parquet,
            )
        assert not parquet.exists()  # nada foi gravado

    def test_identidade_acao_x_rotulos_recusada(self, tmp_path):
        """confirmar ⇒ rótulos IGUAIS; corrigir ⇒ rótulos DIFERENTES —
        julgamento contraditório é bug de tela, não dado (recusado antes de
        gravar; o κ nunca herda ambiguidade de acao)."""
        from termometro.annotation_app.store import (
            SILVER_AUDIT_NAME,
            append_audit,
        )

        parquet = tmp_path / SILVER_AUDIT_NAME
        with pytest.raises(ValueError, match="confirmar"):
            append_audit(
                {"mention_id": "a", "label_silver": "positivo",
                 "label_humano": "negativo", "acao": "confirmar"},
                parquet,
            )
        with pytest.raises(ValueError, match="corrigir"):
            append_audit(
                {"mention_id": "a", "label_silver": "positivo",
                 "label_humano": "positivo", "acao": "corrigir"},
                parquet,
            )
        assert not parquet.exists()

    def test_append_audit_annotated_at_e_atomico(self, tmp_path):
        from termometro.annotation_app.store import (
            SILVER_AUDIT_NAME,
            append_audit,
        )

        parquet = tmp_path / SILVER_AUDIT_NAME
        for mid in ("aaaa", "bbbb"):
            append_audit(
                {"mention_id": mid, "label_silver": "neutro",
                 "label_humano": "neutro", "acao": "confirmar"},
                parquet,
            )
        df = pd.read_parquet(parquet)
        assert df["annotated_at"].notna().all()
        assert list(tmp_path.glob("*.part")) == []


class TestFilaAuditoria:
    def test_fila_auditoria_somente_treino_com_conteudo_da_tela(self, tmp_path):
        """A fila do modo auditoria vem da fatia de TREINO do cache
        (match_id ∉ HELD_OUT_MATCH_IDS) × mentions — linhas com label_silver,
        confidence, justificativa e spans normalizadas; held-out nunca entra."""
        import termometro.annotation_app.app as app_module
        from termometro.annotate.silver import silver_cache_path
        from termometro.annotation_app.sampling import HELD_OUT_MATCH_IDS

        MT = "2026-09-12-brasileirao-fluminense-casa"
        M_HO = "2026-09-09-sulamericana-santos-fora"

        def _linha_cache(mid, match, label):
            return {
                "mention_id": mid, "match_id": match, "source": "x",
                "model_id": "m", "prompt_version": "v4", "label": label,
                "confidence": 0.9, "justificativa": f"justificativa {mid}",
                "custo_usd": 0.0, "ts": "t", "truncado": False,
            }

        registros = [_linha_cache(f"t{i:03d}", MT, "positivo") for i in range(160)]
        registros += [_linha_cache(f"ho{i:03d}", M_HO, "negativo") for i in range(20)]
        cache_dir = silver_cache_path(paths_stub(tmp_path)).parent
        cache_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame.from_records(registros).to_parquet(silver_cache_path(paths_stub(tmp_path)))

        rows = []
        for i in range(160):
            rows.append({
                "mention_id": f"t{i:03d}", "comment_id": f"c{i}",
                "match_id": MT, "source": "x", "player_slug": "p",
                "ambiguous": False, "nao_pontuavel": False, "spans": [[0, 1]],
                "matched_aliases": ["a"], "text_original": "texto da menção",
                "text_norm": "texto da menção", "author_hash": "h", "lang": "pt",
            })
        interim = paths_stub(tmp_path).data_interim
        interim.mkdir(parents=True, exist_ok=True)
        pd.DataFrame.from_records(rows).to_parquet(
            interim / f"mentions_{MT}_x.parquet"
        )

        fila, resumo = app_module._fila_auditoria(paths_stub(tmp_path))

        assert resumo["total"] >= 150
        ids = {r["mention_id"] for r in fila}
        assert not any(m.startswith("ho") for m in ids)  # held-out fora
        pend = fila[0]
        assert isinstance(pend["spans"], list)  # spans normalizadas (T-03B-05)
        assert pend["label_silver"] == "positivo"
        assert pend["justificativa"].startswith("justificativa")
        assert pend["confidence"] == 0.9


def paths_stub(tmp_path):
    """Paths stub para a fila de auditoria (root/data_gold/data_interim/
    configs/logs_cost)."""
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


# --- smoke de import (sem subir servidor) ----------------------------------------


class TestSmokeImport:
    def test_app_importa_com_entry_point_e_logica_pura(self):
        assert callable(app_module.main)
        assert callable(app_module.render_app)
        assert callable(app_module.proxima_pendente)
        assert callable(app_module.lote_de)
        assert callable(app_module.marcar_spans)

    def test_corpo_do_app_nao_roda_no_import(self):
        """O corpo Streamlit só roda sob `streamlit run` (guard __main__) — o
        import do módulo NÃO sobe servidor nem chama st.*."""
        fonte = inspect.getsource(app_module)
        guard = re.search(r'if __name__ == "__main__":\s*\n\s+(\w+)\(', fonte)
        assert guard is not None
        assert guard.group(1) != "main"  # main() LANÇA o streamlit, não renderiza

    def test_store_e_sampling_importam_sem_streamlit_no_topo(self):
        """store.py e sampling.py não dependem de streamlit (persistência e
        sorteio são puros); app.py importa streamlit SÓ dentro de render_app."""
        assert "streamlit" not in inspect.getsource(
            inspect.getmodule(resume_set)
        )
        fonte_app = inspect.getsource(app_module)
        topo = fonte_app.split("def render_app")[0]
        assert "import streamlit" not in topo
