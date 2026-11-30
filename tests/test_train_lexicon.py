"""Testes do degrau 1 do ladder — léxico (04-03, RIGOR-07 degrau 1).

Fixtures SINTÉTICAS: o teste cria mini-lexicons em tmp_path e NUNCA lê o
arquivo vendorado real (o vendor é passo único com provenance D-44; o degrau
é determinístico offline — a suíte testa a REGRA §4 aprovada no pacote
docs/evidence/fase4-gate-d44-ladder.md, não um arquivo de terceiros).

Pinos: parse loud do formato REAL do depósito (CSV por vírgula
`termo,classificação,polaridade,origem` — parse pela direita; formato
`;`-separado hipotetizado antes do depósito falha alto), duplicata
conflitante da distribuição oficial resolvida pela regra determinística
(M prefere A; empate de origem → última ocorrência no arquivo), janela do
span (termo fora da janela não conta), fronteiras de palavra (substring
não conta), negação simples inverte, empate/janela sem termo → neutro,
acento/emoji intactos (Pitfall 6), multi-span, e o contrato do
build_lexicon_predictions: parquet (mention_id, pred) com EXATAMENTE as
linhas COM classe do gold, escopo 687 pinado (divergência é emenda),
mention_id sem duplicata, gravação atômica.
"""

import os

os.environ.setdefault("PYTHONUTF8", "1")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from termometro.config import get_paths  # noqa: E402
from termometro.train.ladder import LABELS  # noqa: E402
from termometro.train.lexicon import (  # noqa: E402
    NEGACOES,
    build_lexicon_predictions,
    carregar_lexicon,
    score_span,
)


# --- fixtures sintéticas ---------------------------------------------------


@pytest.fixture
def lex_mini(tmp_path):
    """Mini-lexicon no formato REAL documentado (4 campos CSV vírgula) —
    NUNCA o vendor real."""
    p = tmp_path / "lex_mini.txt"
    p.write_text(
        "excelente,adj,1,A\n"
        "ótimo,adj,1,M\n"
        "ruim,adj,-1,A\n"
        "péssimo,adj,-1,M\n"
        "jogador,n,0,A\n",
        encoding="utf-8",
    )
    return p


@pytest.fixture
def gold_sintetico(tmp_path):
    """Gold sintético: 3 menções com classe + 1 sem_classe (nunca pontua,
    D-20/D-21) — spans calculados sobre text_original no estilo do gold."""
    textos = [
        "olha o Hulk excelente hoje",
        "olha o Hulk ruim demais",
        "olha o Hulk jogando",
        "sem opinao sobre nada",
    ]
    alvos = ["excelente", "ruim", "jogando", "opinao"]
    spans = [_span(t, a) for t, a in zip(textos, alvos)]
    root = tmp_path / "proj"
    d_gold = root / "data" / "gold"
    d_gold.mkdir(parents=True)
    pd.DataFrame(
        {
            "mention_id": ["m1", "m2", "m3", "m4"],
            "match_id": ["p1", "p1", "p2", "p2"],
            "player_slug": ["hulk", "scarpa", "hulk", "scarpa"],
            "label": ["positivo", "negativo", "neutro", "sem_classe"],
            "dificil": [True, False, False, False],
            "spans": spans,
            "text_original": textos,
        }
    ).to_parquet(d_gold / "gold_set.parquet")
    return get_paths(root=root)


def _span(texto: str, trecho: str) -> list[list[int]]:
    """Offsets [ini, fim] de `trecho` em `texto` (exato, primeira ocorrência)."""
    ini = texto.lower().index(trecho.lower())
    return [[ini, ini + len(trecho)]]


# --- parse do formato (loud, T-04C-01) --------------------------------------


def test_parse_quatro_campos(lex_mini):
    lex = carregar_lexicon(lex_mini)
    assert lex == {
        "excelente": 1,
        "ótimo": 1,
        "ruim": -1,
        "péssimo": -1,
        "jogador": 0,
    }


def test_parse_termo_emoticon_primeira_linha_do_vendor(tmp_path):
    # Primeira linha REAL do arquivo depositado: o termo é o EMOTICON `=[`
    # (sem caractere de palavra) — o parse pela direita devolve o termo
    # inteiro como está; no score ele nunca é token (sem \w), e o parser
    # o carrega honestamente como o arquivo oficial traz.
    p = tmp_path / "emot.txt"
    p.write_text("=[,emot,-1,A\nzunir,vb,1,A\n", encoding="utf-8")
    assert carregar_lexicon(p) == {"=[": -1, "zunir": 1}


def test_parse_linha_hashtag_nao_e_comentario(tmp_path):
    # A distribuição oficial NÃO tem convenção de comentário: linhas
    # começando com `#` são termos HASHTAG (classe htag — 471 no depósito).
    # Tratá-las como comentário engoliria entradas oficiais em silêncio.
    p = tmp_path / "htag.txt"
    p.write_text("#cobrar,htag,0,A\nzunir,vb,1,A\n", encoding="utf-8")
    assert carregar_lexicon(p) == {"#cobrar": 0, "zunir": 1}


def test_parse_formato_legado_ponto_virgula_falha_alto(tmp_path):
    # O formato `;`-separado hipotetizado ANTES do depósito NÃO é aceito —
    # parser ajustado ao formato REAL observado, nunca um adivinhador.
    p = tmp_path / "legado.txt"
    p.write_text("bom;adj;1;A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="formato REAL"):
        carregar_lexicon(p)


def test_parse_linha_malformada_e_loud(tmp_path):
    p = tmp_path / "mal.txt"
    p.write_text("bom,adj,1,A\nquebra\n", encoding="utf-8")
    with pytest.raises(ValueError) as e:
        carregar_lexicon(p)
    assert ":2:" in str(e.value)  # nomeia a LINHA — nunca pular em silêncio


def test_parse_polaridade_fora_do_dominio(tmp_path):
    p = tmp_path / "fora.txt"
    p.write_text("bom,adj,2,A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fora do domínio"):
        carregar_lexicon(p)


def test_parse_origem_fora_do_dominio(tmp_path):
    p = tmp_path / "origem.txt"
    p.write_text("bom,adj,1,X\n", encoding="utf-8")
    with pytest.raises(ValueError, match="origem fora do domínio"):
        carregar_lexicon(p)


def test_duplicata_conflitante_M_prefere_A(tmp_path):
    # Regra declarada do módulo (26 termos conflitantes na distribuição
    # oficial): a entrada M (revisão manual dos linguistas) vence a A.
    p = tmp_path / "m_prefere.txt"
    p.write_text("exemplar,vb,0,A\nexemplar,adj,1,M\n", encoding="utf-8")
    assert carregar_lexicon(p) == {"exemplar": 1}


def test_duplicata_conflitante_M_prefere_A_em_ordem_inversa(tmp_path):
    # A preferência por M independe da ordem no arquivo (M pode vir antes).
    p = tmp_path / "m_prefere_inv.txt"
    p.write_text("facil,adj,1,M\nfacil,adj,0,A\n", encoding="utf-8")
    assert carregar_lexicon(p) == {"facil": 1}


def test_duplicata_conflitante_mesma_origem_ultima_vence(tmp_path):
    # Empate de origem (A×A — caso real do termo 'auxiliar' vb 0 / adj -1):
    # vence a ÚLTIMA ocorrência no arquivo — determinístico, nunca silêncio.
    p = tmp_path / "ultima.txt"
    p.write_text("auxiliar,vb,0,A\nauxiliar,adj,-1,A\n", encoding="utf-8")
    assert carregar_lexicon(p) == {"auxiliar": -1}


def test_duplicata_conflitante_ambas_M_ultima_vence(tmp_path):
    # Empate M×M: mesma regra — a última ocorrência no arquivo vence.
    p = tmp_path / "mm.txt"
    p.write_text("cinema,n,0,M\ncinema,n,1,M\n", encoding="utf-8")
    assert carregar_lexicon(p) == {"cinema": 1}


def test_parse_duplicata_mesma_polaridade_ok(tmp_path):
    p = tmp_path / "dup_ok.txt"
    p.write_text("bom,adj,1,A\nbom,adv,1,M\n", encoding="utf-8")
    assert carregar_lexicon(p) == {"bom": 1}


def test_parse_encoding_latin1(tmp_path):
    p = tmp_path / "latin.txt"
    p.write_bytes("aversão,adj,-1,A".encode("latin-1"))
    assert carregar_lexicon(p) == {"aversão": -1}


def test_parse_arquivo_ausente_nomeia_vendor_d44(tmp_path):
    with pytest.raises(FileNotFoundError, match="D-44"):
        carregar_lexicon(tmp_path / "nao_existe.txt")


# --- regra §4: janela, fronteiras, negação, empate ---------------------------


LEX = {"excelente": 1, "ótimo": 1, "ruim": -1, "péssimo": -1}


def test_score_termo_na_janela_positivo():
    texto = "o Hulk foi excelente na partida"
    assert score_span(texto, _span(texto, "excelente"), LEX) == "positivo"


def test_score_termo_fora_da_janela_nao_conta():
    texto = "o Hulk foi excelente na partida"
    janela_sem = _span(texto, "Hulk")
    assert score_span(texto, janela_sem, LEX) == "neutro"


def test_negacao_inverte_o_sinal():
    assert "não" in NEGACOES and "nao" in NEGACOES  # os DOIS grafos, §4
    texto = "o Hulk nao foi excelente"
    assert score_span(texto, _span(texto, "nao foi excelente"), LEX) == "negativo"
    texto2 = "ninguém achou o Hulk ótimo"
    assert (
        score_span(texto2, _span(texto2, "ninguém achou o Hulk ótimo"), LEX)
        == "negativo"
    )


def test_empate_neutro():
    texto = "o Hulk foi ótimo mas o meio é ruim"
    janela = _span(texto, "ótimo mas o meio é ruim")
    assert score_span(texto, janela, LEX) == "neutro"


def test_janela_sem_termo_neutro():
    texto = "o Hulk joga no Santos"
    assert score_span(texto, _span(texto, "Hulk joga"), LEX) == "neutro"


def test_fronteira_de_palavra_substring_nao_conta():
    texto = "maravilhoso demais"
    # "mara" é substring de "maravilhoso" — sem fronteira de palavra NÃO conta
    assert score_span(texto, _span(texto, "maravilhoso"), {"mara": 1}) == "neutro"
    # termo exato na borda conta
    assert score_span(texto, _span(texto, "maravilhoso"), {"maravilhoso": 1}) == (
        "positivo"
    )


def test_acento_e_emoji_intactos_pitfall6():
    texto = "que aversão 😎 ao time"
    janela = _span(texto, "aversão")
    assert score_span(texto, janela, {"aversão": -1}) == "negativo"


def test_multi_span_soma_janelas():
    texto = "o Hulk foi ótimo e o Scarpa péssimo"
    spans = [_span(texto, "ótimo")[0], _span(texto, "péssimo")[0]]
    assert score_span(texto, [spans[0]], LEX) == "positivo"
    assert score_span(texto, [spans[1]], LEX) == "negativo"
    assert score_span(texto, spans, LEX) == "neutro"  # +1 e −1 somam 0


def test_negacao_por_janela_com_multi_span():
    texto = "não foi ótimo e o resto ruim"
    spans = [_span(texto, "não foi ótimo")[0], _span(texto, "resto ruim")[0]]
    # janela 1: +1 invertido → −1; janela 2: −1 → total −2 → negativo
    assert score_span(texto, spans, LEX) == "negativo"


def test_spans_invalidos_levantam():
    with pytest.raises(ValueError, match="fora do texto"):
        score_span("curto", [[0, 999]], LEX)
    with pytest.raises(ValueError, match="sem spans"):
        score_span("curto", None, LEX)


# --- build_lexicon_predictions: contrato do parquet do ladder ---------------


def test_build_grava_parquet_schema_unico(gold_sintetico, lex_mini):
    resumo = build_lexicon_predictions(
        gold_sintetico, escopo_esperado=3, lexicon_path=lex_mini
    )
    pred = pd.read_parquet(gold_sintetico.data_predictions / "ladder-lexico.parquet")
    assert set(pred.columns) == {"mention_id", "pred"}
    assert set(pred["pred"].unique()) <= set(LABELS)
    assert len(pred) == 3  # sem_classe (m4) NUNCA entra (D-20/D-21)
    por_id = dict(zip(pred["mention_id"], pred["pred"]))
    # m1 span [10,19] sobre "excelente" → +1 positivo; m2 "ruim" → negativo;
    # m3 janela sem termo → neutro (número honesto do piso, §4)
    assert por_id == {"m1": "positivo", "m2": "negativo", "m3": "neutro"}
    assert resumo["distribuicao_pred"] == {
        "positivo": 1,
        "negativo": 1,
        "neutro": 1,
    }
    assert resumo["n_pares"] == 3 and resumo["n_dificil_gold"] == 1
    assert resumo["arquivo_lexicon"] == lex_mini.name


def test_build_escopo_divergente_e_emenda(gold_sintetico, lex_mini):
    with pytest.raises(ValueError, match="EMENDA"):
        build_lexicon_predictions(
            gold_sintetico, escopo_esperado=4, lexicon_path=lex_mini
        )


def test_build_mention_id_duplicado_recusa(gold_sintetico, lex_mini, tmp_path):
    d_gold = tmp_path / "proj2" / "data" / "gold"
    d_gold.mkdir(parents=True)
    pd.DataFrame(
        {
            "mention_id": ["m1", "m1", "m2"],
            "label": ["positivo", "positivo", "neutro"],
            "spans": [[[0, 5]], [[0, 5]], [[0, 5]]],
            "text_original": ["ótimo a", "ótimo b", "neutro"],
        }
    ).to_parquet(d_gold / "gold_set.parquet")
    paths2 = get_paths(root=tmp_path / "proj2")
    with pytest.raises(ValueError, match="duplicado"):
        build_lexicon_predictions(paths2, escopo_esperado=3, lexicon_path=lex_mini)


def test_build_lexicon_ausente_falha_alto(gold_sintetico):
    with pytest.raises(FileNotFoundError, match="D-44"):
        build_lexicon_predictions(gold_sintetico)


def test_build_gravacao_atomica_sem_part_residual(gold_sintetico, lex_mini):
    build_lexicon_predictions(
        gold_sintetico, escopo_esperado=3, lexicon_path=lex_mini
    )
    resto = list(gold_sintetico.data_predictions.glob("*.part"))
    assert resto == []  # os.replace consumiu o tmp — nada parcial no destino


def test_negacoes_fixadas_na_regra_aprovada():
    # a regra §4 foi APROVADA COMO ESCRITA pelo dono (D-44, 2026-11-04) —
    # mudar a lista aqui sem novo gate é tampering (T-04C-03)
    assert NEGACOES == frozenset({"não", "nao", "nunca", "nem", "ninguém"})
