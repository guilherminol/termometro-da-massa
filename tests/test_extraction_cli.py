r"""Extração em escala: termometro-extract sobre o corpus canônico (02-03, PIPE-03).

O corpus canônico do pré-processador (corpus_<match>_<source>.parquet do
02-02) é o ÚNICO insumo — T-02C-02: o extrator NUNCA lê comments_*.parquet do
collect (carregam handles de terceiros não mascarados). Cada linha vira
0..N linhas de menção via mentions_for_comment (D-24/D-25 do 02-01); a coluna
`lang` é MERGEADA NESTA camada, a partir da row do corpus lida (None quando o
registro IG não tem campo — D-16 schema-tolerante).

O dicionário dos testes é o aliases.yaml CONGELADO do repo (D-23, fonte
única): Everson (player), Vitão (player ambiguous=true), Hulk (ex-jogador do
bloco nao_pontuavel), Scarpa (player).
"""

import pandas as pd
import pytest

from termometro.extract.matching import fold
from termometro.preprocess.pipeline import CORPUS_COLUMNS, record_to_corpus_row

MATCH = "2026-09-12-brasileirao-fluminense-casa"

# As 13 colunas do mentions parquet NA ORDEM (contrato do plano 02-03) —
# pinado aqui e no módulo; qualquer divergência quebra o teste de schema.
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


def _canon(comment_id, text, lang="pt", source="x",
           author_hash="aaaa0000aaaa0000", match=MATCH):
    """Registro canônico (15 colunas) no formato do espelho sanitizado — a row
    de corpus nasce dele via record_to_corpus_row (a MESMA transformação que o
    build_corpus aplica no 02-02)."""
    return {
        "comment_id": comment_id,
        "match_id": match,
        "source": source,
        "post_id": "2098878053413769631",
        "post_url": "https://x.com/Atletico/status/2098878053413769631",
        "text_original": text,
        "author_hash": author_hash,
        "created_at": "Sat Sep 12 21:07:15 +0000 2026",
        "like_count": 2,
        "is_reply": False,
        "lang": lang,
        "collected_at": "2026-09-15T20:23:07Z",
        "run_id": "run-1",
        "actor_id": "actor/1",
        "raw_ref": f"data/raw/{source}/{match}/c1/raw.jsonl",
    }


def _write_corpus(paths, records, match=MATCH, source="x"):
    """Grava um corpus_<match>_<source>.parquet no tmp com as 16 colunas."""
    rows = [record_to_corpus_row(r, r["source"], r["match_id"]) for r in records]
    paths.data_interim.mkdir(parents=True, exist_ok=True)
    p = paths.data_interim / f"corpus_{match}_{source}.parquet"
    pd.DataFrame.from_records(rows, columns=list(CORPUS_COLUMNS)).to_parquet(p)
    return p


def _mentions(paths, match=MATCH, source="x"):
    out = paths.data_interim / f"mentions_{match}_{source}.parquet"
    assert out.exists(), (
        f"extract_corpus deve gravar mentions_<match>_<source>.parquet em "
        f"data/interim — ausente: {out.name}"
    )
    return pd.read_parquet(out)


# ==================== extração: 1 comentário → 0..N menções ====================


class TestExtracaoEscala:
    def test_uma_mencao_uma_linha_com_span_valido(self, paths):
        from termometro.cli import extract_corpus

        _write_corpus(paths, [_canon("1", "o Everson segurou tudo hoje")])
        resumo = extract_corpus(MATCH, "x", paths)
        assert resumo["mencoes"] == 1
        assert resumo["com_mencao"] == 1
        assert resumo["comentarios_lidos"] == 1
        df = _mentions(paths)
        assert len(df) == 1
        linha = df.iloc[0]
        assert linha["player_slug"] == "everson"
        span = list(linha["spans"])[0]
        recorte = linha["text_original"][span[0]:span[1]]
        assert recorte.lower() == "everson"

    def test_acento_e_case_viram_a_mesma_mencao_com_proveniencia(self, paths):
        from termometro.cli import extract_corpus

        _write_corpus(paths, [_canon("1", "o Éverson salvou o time")])
        extract_corpus(MATCH, "x", paths)
        df = _mentions(paths)
        assert df.iloc[0]["player_slug"] == "everson"
        # provenance 1:1 com o texto: a forma EXATA casada ("Éverson", com acento)
        assert list(df.iloc[0]["matched_aliases"]) == ["Éverson"]

    def test_dois_jogadores_no_comentario_vao_duas_linhas(self, paths):
        from termometro.cli import extract_corpus

        _write_corpus(paths, [_canon("1", "o Everson segurou e o Scarpa lançou")])
        extract_corpus(MATCH, "x", paths)
        df = _mentions(paths)
        assert sorted(df.player_slug) == ["everson", "scarpa"]
        assert len(df) == 2  # PIPE-03: 1 comentário → N=2 menções

    def test_d24_mesmo_jogador_duas_vezes_uma_linha_dois_spans(self, paths):
        from termometro.cli import extract_corpus

        _write_corpus(paths, [_canon("1", "o Hulk hoje foi Hulk de verdade")])
        extract_corpus(MATCH, "x", paths)
        df = _mentions(paths)
        assert len(df) == 1  # D-24: 1 linha por jogador×comentário
        linha = df.iloc[0]
        assert linha["player_slug"] == "ex-hulk"
        assert bool(linha["nao_pontuavel"]) is True  # D-21: ex-jogador não pontua
        spans = list(linha["spans"])
        assert len(spans) == 2
        for s in spans:
            assert linha["text_original"][s[0]:s[1]].lower() == "hulk"

    def test_flag_ambiguous_do_dicionario_congelado(self, paths):
        from termometro.cli import extract_corpus

        _write_corpus(paths, [_canon("1", "o Vitão fechou o zagueiro")])
        extract_corpus(MATCH, "x", paths)
        df = _mentions(paths)
        assert df.iloc[0]["player_slug"] == "vitao"
        assert bool(df.iloc[0]["ambiguous"]) is True  # D-20: decisão é da anotação

    def test_comentario_sem_mencao_contribui_zero_linhas(self, paths):
        from termometro.cli import extract_corpus

        _write_corpus(paths, [_canon("1", "que jogo galinha"), _canon("2", "vamo galo")])
        resumo = extract_corpus(MATCH, "x", paths)
        assert resumo["mencoes"] == 0
        assert resumo["com_mencao"] == 0
        df = _mentions(paths)
        assert len(df) == 0  # sem crash, sem linha extra
        assert list(df.columns) == list(MENTION_COLUMNS)  # schema estável mesmo vazio

    def test_texto_none_nao_crasha_e_nao_gera_linha(self, paths):
        from termometro.cli import extract_corpus

        _write_corpus(paths, [_canon("1", None), _canon("2", "o Everson salvou")])
        resumo = extract_corpus(MATCH, "x", paths)
        assert resumo["mencoes"] == 1  # só a linha com texto
        assert len(_mentions(paths)) == 1


# ==================== schema: 13 colunas + merge de lang ========================


class TestSchemaMentions:
    def test_13_colunas_na_ordem(self, paths):
        from termometro.cli import extract_corpus

        _write_corpus(paths, [_canon("1", "o Everson salvou")])
        extract_corpus(MATCH, "x", paths)
        assert list(_mentions(paths).columns) == list(MENTION_COLUMNS)

    def test_lang_mergeada_da_row_do_corpus(self, paths):
        """A coluna lang é completada NESTA camada (mentions_for_comment do
        02-01 não a emite) — cada linha de menção carrega o lang da row lida.
        No round-trip do Parquet, ausente é o nulo do pandas (NaN — Pitfall 10);
        o contrato D-16 é "nunca um lang INVENTADO"."""
        from termometro.cli import extract_corpus

        _write_corpus(paths, [
            _canon("1", "o Everson salvou", lang="pt"),
            _canon("2", "o Everson outra vez", lang=None),
        ])
        extract_corpus(MATCH, "x", paths)
        df = _mentions(paths)
        langs = dict(zip(df.comment_id, df.lang))
        assert langs["1"] == "pt"
        assert langs["2"] is None or pd.isna(langs["2"])

    def test_ig_sem_campo_lang_mergeia_none(self, paths):
        """D-16 schema-tolerante: registro IG sem lang mantém a menção SEM lang
        (nulo do pandas no round-trip) — nunca crash nem preenchimento inventado."""
        from termometro.cli import extract_corpus

        _write_corpus(
            paths,
            [_canon("1", "o Everson salvou", source="instagram", lang=None)],
            source="instagram",
        )
        extract_corpus(MATCH, "instagram", paths)
        df = _mentions(paths, source="instagram")
        assert len(df) == 1
        assert df.iloc[0]["lang"] is None or pd.isna(df.iloc[0]["lang"])
        assert df.iloc[0]["source"] == "instagram"


# ==================== determinismo (cache da Phase 3) ==========================


class TestDeterminismo:
    def test_duas_execucoes_mesmos_mention_ids(self, paths):
        from termometro.cli import extract_corpus
        from termometro.extract.mentions import mention_id

        _write_corpus(paths, [
            _canon("1", "o Éverson salvou e o Vitão fechou"),
            _canon("2", "que jogo galinha"),
            _canon("3", "o Hulk hoje foi Hulk de verdade"),
        ])
        extract_corpus(MATCH, "x", paths)
        primeiro = list(_mentions(paths).mention_id)
        extract_corpus(MATCH, "x", paths)  # re-execução com o mesmo corpus
        segundo = list(_mentions(paths).mention_id)
        assert primeiro == segundo  # determinismo linha a linha
        assert len(primeiro) == 3  # everson+vitao na "1"; hulk na "3"
        assert mention_id("1", "everson") in set(primeiro)  # payload estável


# ==================== spans no text_original (Pitfall 1) ========================


class TestOffsetDrift:
    def test_url_hashtag_e_alongamento_nao_deslocam_span(self, paths):
        """text_norm muda de comprimento ([LINK] D-12, # sai D-13, kkk… → kk
        D-14) — o span AINDA recorta o apelido em text_original (offsets nunca
        derivados do text_norm)."""
        from termometro.cli import extract_corpus

        texto = (
            "https://www.youtube.com/watch?v=abc123456789 "
            "o Éverson salvou #VamoGalo kkkkkkkkkk"
        )
        _write_corpus(paths, [_canon("1", texto)])
        extract_corpus(MATCH, "x", paths)
        df = _mentions(paths)
        linha = df.iloc[0]
        assert len(linha["text_norm"]) != len(linha["text_original"])  # a deriva existe
        span = list(linha["spans"])[0]
        recorte = linha["text_original"][span[0]:span[1]]
        assert recorte == "Éverson"  # recorte exato no texto original
        assert fold(recorte) == "everson"  # a MESMA dobra do matcher casa


# ==================== T-02C-02: insumo exclusivo do pré-processador =============


class TestT02C02InsumoExclusivo:
    def test_comments_parquet_do_collect_nao_e_insumo(self, paths):
        """PIN T-02C-02: o extrator lê SOMENTE corpus_<...>.parquet — um
        comments_*.parquet presente NÃO satisfaz o insumo (é superseded: carrega
        handle de terceiro não mascarado)."""
        from termometro.cli import extract_corpus

        paths.data_interim.mkdir(parents=True, exist_ok=True)
        pd.DataFrame.from_records(
            [_canon("1", "o Everson salvou")], columns=list(CORPUS_COLUMNS)
        ).to_parquet(paths.data_interim / f"comments_{MATCH}_x.parquet")
        with pytest.raises(FileNotFoundError, match="corpus_"):
            extract_corpus(MATCH, "x", paths)
        assert not (paths.data_interim / f"mentions_{MATCH}_x.parquet").exists()

    def test_corpus_ausente_nomeia_o_arquivo_e_o_comando_que_o_produz(self, paths):
        from termometro.cli import extract_corpus

        with pytest.raises(FileNotFoundError, match="termometro-preprocess"):
            extract_corpus(MATCH, "x", paths)


# ==================== CLI termometro-extract ====================================


class TestCliExtract:
    def test_help_documenta_as_tres_flags(self, paths, capsys):
        from termometro.cli import extract

        with pytest.raises(SystemExit) as e:
            extract(["--help"], paths=paths)
        assert e.value.code == 0
        saida = capsys.readouterr().out
        assert "--match" in saida and "--source" in saida and "--all" in saida

    def test_match_sem_corpus_exit_2_nomeando_o_arquivo(self, paths, capsys):
        from termometro.cli import extract

        rc = extract(["--match", MATCH, "--source", "x"], paths=paths)
        assert rc == 2
        captura = capsys.readouterr()
        saida = captura.err + captura.out
        assert "ERRO" in saida
        assert f"corpus_{MATCH}_x.parquet" in saida

    def test_all_produz_sumario_por_par(self, paths, capsys):
        from termometro.cli import extract

        _write_corpus(paths, [_canon("1", "o Everson salvou")])
        _write_corpus(paths, [_canon("2", "que jogo galinha")], source="instagram")
        rc = extract(["--all"], paths=paths)
        assert rc == 0
        saida = capsys.readouterr().out
        for token in (
            "comentarios_lidos", "mencoes", "com_mencao",
            "mencoes_ambiguas", "mencoes_nao_pontuaveis",
        ):
            assert token in saida, f"sumário sem '{token}'"
        assert (paths.data_interim / f"mentions_{MATCH}_x.parquet").exists()
        assert (paths.data_interim / f"mentions_{MATCH}_instagram.parquet").exists()

    def test_match_sem_source_e_recusado(self, paths):
        from termometro.cli import extract

        with pytest.raises(SystemExit) as e:
            extract(["--match", MATCH], paths=paths)
        assert e.value.code == 2

    def test_all_sem_nenhum_corpus_exit_2(self, paths, capsys):
        from termometro.cli import extract

        rc = extract(["--all"], paths=paths)
        assert rc == 2
        assert "ERRO" in capsys.readouterr().err
