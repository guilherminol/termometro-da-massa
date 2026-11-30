r"""PIPE-03/D-25: fold preserva offsets e as fronteiras de palavra pinadas.

A decisão de fronteira (?<!\w)…(?!\w) é PINADA EM TESTE (plano 02-01 Task 2):
sublinhado e dígito são caracteres de palavra e bloqueiam o casamento
("hulk_10" NÃO casa "hulk"); @ não é — "@hulk" casa. Nunca \b cru (falha em
sublinhado/dígito) e nunca substring cru ("alan" pegaria "chalan").
"""

import pytest

from termometro.extract.matching import alias_branch, build_alias_matcher, fold


class TestFoldPreservaComprimento:
    @pytest.mark.parametrize(
        "texto",
        [
            "Éverson",
            "ÀÁÂÃÄÇÈÉÊÌÍÒÓÔÕÙÚçãõ",
            "🙏🏻🙏🏻😅😂",  # astral + modificador: 1 code point each, len intacto
            "hulk_10 CHALAN @Arana",
            "",
        ],
    )
    def test_len_preservado_sempre(self, texto):
        assert len(fold(texto)) == len(texto)

    def test_idempotente(self):
        assert fold(fold("ÉVERSON Arana")) == fold("ÉVERSON Arana")

    def test_mapeamentos_1_1(self):
        assert fold("É") == "e"
        assert fold("Ç") == "c"
        assert fold("ç") == "c"
        assert fold("ABC") == "abc"
        assert fold("não") == "nao"

    def test_casos_de_dobra_que_expandem_sao_neutralizados_pela_tabela(self):
        """U+0130 'İ' expande no .lower() (2 code points) — a tabela dobra 1:1 antes."""
        i_dotted = "\u0130"
        dobrado = fold(i_dotted)
        assert len(dobrado) == 1 and dobrado == "i"


class TestFronteirasDePalavra:
    def test_sublinhado_bloqueia(self):
        matcher = build_alias_matcher(["hulk"])
        assert matcher.search(fold("hulk_10")) is None
        assert matcher.search(fold("x_hulk")) is None

    def test_digito_bloqueia(self):
        matcher = build_alias_matcher(["hulk"])
        assert matcher.search(fold("hulk10")) is None
        assert matcher.search(fold("10hulk")) is None

    def test_arroba_nao_bloqueia(self):
        matcher = build_alias_matcher(["hulk"])
        assert matcher.search(fold("@hulk")) is not None

    def test_substring_alheia_nao_casa(self):
        matcher = build_alias_matcher(["alan"])
        assert matcher.search(fold("chalan")) is None
        assert matcher.search(fold("alanis")) is None
        assert matcher.search(fold("o alan jogou")) is not None

    def test_acento_nao_bloqueia(self):
        matcher = build_alias_matcher(["everson"])
        assert matcher.search(fold("o Éverson defendeu")) is not None


class TestLongestFirstEAlternancia:
    def test_mais_longo_vence_na_posicao(self):
        matcher = build_alias_matcher(["Arana", "Guilherme Arana"])
        m = matcher.search(fold("o guilherme arana cruzou"))
        assert m is not None
        assert m.group(0) == "guilherme arana"  # o alias COMPLETO, não "arana"

    def test_alias_curto_casa_quando_longo_nao_esta_na_frase(self):
        matcher = build_alias_matcher(["Arana", "Guilherme Arana"])
        m = matcher.search(fold("o arana cruzou"))
        assert m.group(0) == "arana"

    def test_tokens_multiplos_toleram_espaco_irregular(self):
        matcher = build_alias_matcher(["Guilherme Arana"])
        assert matcher.search(fold("guilherme  arana")) is not None  # 2 espaços
        assert matcher.search(fold("guilherme\narana")) is not None  # quebra de linha

    def test_escape_de_metacaractere(self):
        """Apelido com regex-cru nunca vira sintaxe: re.escape em cada token."""
        matcher = build_alias_matcher(["p.h"])
        assert matcher.search(fold("o p.h jogou")) is not None
        assert matcher.search(fold("o pxh jogou")) is None

    def test_lista_vazia_nunca_casa(self):
        matcher = build_alias_matcher([])
        assert matcher.search(fold("hulk scarpa alan")) is None
        assert list(matcher.finditer(fold("hulk"))) == []


class TestAliasBranch:
    def test_tokens_unidos_por_s_plus(self):
        assert alias_branch("Guilherme Arana") == r"guilherme\s+arana"

    def test_token_unico_escapado(self):
        assert alias_branch("p.h") == r"p\.h"
