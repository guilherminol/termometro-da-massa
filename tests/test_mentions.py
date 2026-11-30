"""PIPE-03/D-24/D-25: 1 linha por jogador×comentário, spans válidos, flags D-20/D-21.

Casos do comportamento pinado no plano: comentário misto com 2 jogadores → 2
linhas; jogador repetido → 1 linha com N spans; matched_aliases registra a
proveniência de cada span; perfil do bloco nao_pontuavel gera linha com
nao_pontuavel=True e NÃO entra nas menções pontuáveis.
"""

from termometro.extract.matching import build_alias_matcher, fold
from termometro.extract.mentions import mention_id, mentions_for_comment

MATCH_ID = "2026-09-12-brasileirao-fluminense-casa"

INDICE_EXEMPLO = {
    "hulk": {"slug": "hulk", "ambiguous": True, "nao_pontuavel": False},
    "givanildo": {"slug": "hulk", "ambiguous": True, "nao_pontuavel": False},
    "everson": {"slug": "everson", "ambiguous": False, "nao_pontuavel": False},
    "var": {"slug": "arbitro", "ambiguous": False, "nao_pontuavel": True},
}


def _registro(comment_id, texto, lang="pt"):
    return {
        "comment_id": comment_id,
        "post_id": "p",
        "post_url": "https://x.com/Atletico/status/1",
        "text_original": texto,
        "author_hash": "hash16hash16hash",
        "created_at": "2026-09-12T16:30:00Z",
        "like_count": 0,
        "is_reply": False,
        "lang": lang,
        "collected_at": "2026-09-12T18:00:00Z",
        "run_id": "r",
        "actor_id": "a",
        "raw_ref": "raw#1",
    }


def _linha_corpus(texto, comment_id="1"):
    from termometro.preprocess.pipeline import record_to_corpus_row

    return record_to_corpus_row(
        _registro(comment_id, texto), source="x", match_id=MATCH_ID
    )


def _extrai(texto, matcher=None, indice=INDICE_EXEMPLO, comment_id="1"):
    matcher = matcher or build_alias_matcher(indice.keys())
    return mentions_for_comment(_linha_corpus(texto, comment_id), matcher, indice)


class TestGranularidadeD24:
    def test_dois_jogadores_duas_linhas(self):
        mentions = _extrai("o hulk fez, o everson salvou")
        assert len(mentions) == 2
        assert {m["player_slug"] for m in mentions} == {"hulk", "everson"}

    def test_jogador_repetido_uma_linha_n_spans(self):
        mentions = _extrai("o Hulk hoje foi Hulk de verdade")
        assert len(mentions) == 1
        (mencao,) = mentions
        assert mencao["player_slug"] == "hulk"
        assert len(mencao["spans"]) == 2
        assert mencao["matched_aliases"] == ["Hulk", "Hulk"]  # proveniência 1:1

    def test_ordem_das_linhas_e_a_do_primeiro_span(self):
        mentions = _extrai("everson salvou, depois o hulk decidiu")
        assert [m["player_slug"] for m in mentions] == ["everson", "hulk"]

    def test_sinonimo_do_mesmo_jogador_colapsa_na_mesma_linha(self):
        """'hulk' e 'givanildo' são o MESMO slug — 1 linha, spans acumulados."""
        mentions = _extrai("hulk e givanildo são a mesma pessoa")
        assert len(mentions) == 1
        assert len(mentions[0]["spans"]) == 2


class TestFlagsD20D21:
    def test_perfil_ambiguous_contamina_a_linha(self):
        (mencao,) = _extrai("o hulk jogou muito")
        assert mencao["ambiguous"] is True

    def test_perfil_limpo_nao_e_flaggado(self):
        (mencao,) = _extrai("o everson defendeu tudo")
        assert mencao["ambiguous"] is False

    def test_nao_pontuavel_true_para_bloco_d21(self):
        (mencao,) = _extrai("o VAR roubou de novo")
        assert mencao["nao_pontuavel"] is True
        assert mencao["player_slug"] == "arbitro"

    def test_pontuavel_e_nao_pontuavel_na_mesma_frase(self):
        mentions = _extrai("o everson salvou mas o VAR anulou")
        por_flag = {m["player_slug"]: m["nao_pontuavel"] for m in mentions}
        assert por_flag == {"everson": False, "arbitro": True}


class TestSpansD25:
    def test_span_recorta_texto_original_e_folda_para_o_alias(self):
        texto = "o ÉVERSON defendeu e o HULK decidiu"
        mentions = _extrai(texto)
        for mencao in mentions:
            for span, alias in zip(mencao["spans"], mencao["matched_aliases"]):
                inicio, fim = span
                assert texto[inicio:fim] == alias
                assert fold(alias) == mencao["player_slug"]

    def test_linha_carrega_o_comentario_inteiro(self):
        texto = "o hulk decidiu"
        (mencao,) = _extrai(texto)
        assert mencao["text_original"] == texto
        assert mencao["text_norm"] == texto  # sem reescritas, text_norm == original
        assert mencao["author_hash"] == "hash16hash16hash"
        assert mencao["match_id"] == MATCH_ID
        assert mencao["source"] == "x"

    def test_spans_validos_com_text_norm_diferente_do_original(self):
        texto = "hulk https://x.com/a #forascarpa"
        (mencao,) = _extrai(texto)
        assert "[LINK]" in mencao["text_norm"]
        for inicio, fim in mencao["spans"]:
            assert fold(texto[inicio:fim]) == "hulk"  # span é no ORIGINAL (D-25)


class TestMentionIdDeterministico:
    def test_mesma_entrada_mesmo_id(self):
        assert mention_id("123", "hulk") == mention_id("123", "hulk")

    def test_truncado_em_16(self):
        assert len(mention_id("123", "hulk")) == 16

    def test_jogadores_diferentes_ids_diferentes(self):
        assert mention_id("123", "hulk") != mention_id("123", "everson")

    def test_estavel_apos_re_extracao_com_dicionario_editado(self):
        """mention_id depende SÓ de (comment_id, slug) — editar apelidos do
        dicionário e re-extrair NÃO invalida a chave do cache (Pitfall 8)."""
        antes = _extrai("o hulk decidiu", comment_id="77")[0]["mention_id"]
        indice_expandido = {
            **INDICE_EXEMPLO,
            "heroi": {"slug": "hulk", "ambiguous": True, "nao_pontuavel": False},
        }
        depois = _extrai(
            "o hulk decidiu",
            matcher=build_alias_matcher(indice_expandido.keys()),
            indice=indice_expandido,
            comment_id="77",
        )[0]["mention_id"]
        assert antes == depois


class TestTolerancia:
    def test_sem_texto_devolve_vazio(self):
        assert _extrai(None) == []
        assert _extrai("") == []

    def test_sem_mencao_devolve_vazio(self):
        assert _extrai("que jogo sem graça") == []

    def test_matcher_none_devolve_vazio(self):
        assert mentions_for_comment(_linha_corpus("o hulk"), None, INDICE_EXEMPLO) == []
