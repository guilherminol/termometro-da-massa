r"""PIPE-02: normalize_text aplica EXATAMENTE as 3 reescritas D-12/D-13/D-14.

Casos de borda do corpus real: emoji com modificador de tom de pele (🙏🏻),
acento ("Éverson"), hashtag-como-sentimento, repetição com ênfase negativa
("sumiuuuu"). O que text_norm NUNCA faz (D-15): lowercase, stemming, stopwords,
substituição de gíria — BERTimbau cased exige caixa/acento/emoji intactos.
"""

import pytest

from termometro.preprocess.normalize import normalize_text


class TestD12UrlViraLink:
    def test_http_e_https(self):
        assert normalize_text("veja http://a.co/x") == "veja [LINK]"
        assert normalize_text("veja https://a.co/x") == "veja [LINK]"

    def test_www_sem_esquema(self):
        assert normalize_text("www.a.co/x") == "[LINK]"

    def test_varias_urls_e_colas_com_pontuacao(self):
        """\S+ do padrão pinado engole pontuação grudada na URL (comportamento
        da shape exata escolhida no RESEARCH — pinado aqui como é)."""
        saida = normalize_text("http://a.co/x,tudo https://b.co/y!")
        assert saida == "[LINK] [LINK]"

    def test_link_no_meio_preserva_vizinhos(self):
        assert normalize_text("antes https://x.com/a depois") == "antes [LINK] depois"


class TestD13HashtagPerdeSoOCerilha:
    def test_corpo_mantido(self):
        assert normalize_text("#forascarpa") == "forascarpa"

    def test_hashtag_com_acento_e_mista(self):
        assert normalize_text("#VamosGalo") == "VamosGalo"  # caixa intacta
        assert normalize_text("#coração") == "coração"  # \w casa acento Unicode

    def test_hashtag_no_meio_da_frase(self):
        assert normalize_text("que jogo #vamosgalo demais") == "que jogo vamosgalo demais"


class TestD14ColapsoRepeticao:
    def test_3_mais_vira_2(self):
        assert normalize_text("gooooool") == "gool"
        assert normalize_text("sumiuuuu") == "sumiuu"  # ênfase negativa preservada
        assert normalize_text("kkkkkkk") == "kk"

    def test_run_de_2_ou_1_intacto(self):
        assert normalize_text("kk kk") == "kk kk"

    def test_digitos_e_letras_misturados(self):
        assert normalize_text("33333") == "33"
        assert normalize_text("abccccc") == "abcc"

    def test_pontuacao_nao_colapsa(self):
        assert normalize_text("sumiu!!!") == "sumiu!!!"  # ! não é \w
        assert normalize_text("...") == "..."


class TestEmojiIntacto:
    def test_run_de_emoji_nao_colapsa(self):
        r"""😅😂😂😂 é o caso real do corpus — emoji não é \w, run fica inteiro."""
        assert normalize_text("😅😂😂😂") == "😅😂😂😂"

    def test_sequencia_com_modificador_de_tom_de_pele(self):
        sequencia = "🙏🏻🙏🏻🙏🏻"
        assert normalize_text(sequencia) == sequencia

    def test_emoji_com_palavra_e_link(self):
        assert normalize_text("gol 🙏🏻 https://x.com/a") == "gol 🙏🏻 [LINK]"


class TestOQueNuncaMuda:
    """Proibição do plano: sem lowercase/stemming/stopword/gíria (D-15)."""

    def test_caixa_e_acento_intactos(self):
        assert normalize_text("O ÉVERSON defendeu TUDO") == "O ÉVERSON defendeu TUDO"

    def test_giria_nao_e_substituida(self):
        assert normalize_text("esse bagre é o craque") == "esse bagre é o craque"

    def test_strip_final(self):
        assert normalize_text("  oi  ") == "oi"


class TestTolerancia:
    @pytest.mark.parametrize("vazio", [None, ""])
    def test_vazio_devolve_a_entrada_sem_crash(self, vazio):
        assert normalize_text(vazio) == vazio
