"""Testes do build determinístico do manifest do gold (03-02, RIGOR-02).

Nenhum teste toca o repo real: mentions parquet SINTÉTICO + slang.yaml mínimo
em tmp_path (fixture `paths` do conftest). Zero rede, zero leitura de data/.
O determinismo, a estratificação D-31 SEM vazamento e a identidade do funil
são pinados aqui — a matéria-prima da anotação humana às cegas.
"""

import inspect
import re

import pandas as pd
import pytest

from termometro.annotation_app import sampling
from termometro.annotation_app.sampling import (
    GOLD_LOTE_TAMANHO,
    GOLD_MANIFEST_COLUMNS,
    GOLD_RETEST_ALVO,
    GOLD_SEED,
    SEED_RETEST,
    build_gold_manifest,
    marcar_dificeis,
)
from termometro.cli import MENTION_COLUMNS, gold
from termometro.extract.mentions import mention_id

# As 13 colunas de menção + as 5 colunas do gold, EXATAMENTE nesta ordem
# (contrato do plano 03-02) — pinado aqui e no módulo.
COLUNAS_ESPERADAS = (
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
    "dificil",
    "segunda_passada",
    "lote",
    "ordem",
    "seed",
)

SLANG_MINIMO = "slang:\n  bagre: jogador ruim, que erra jogadas fáceis\n"

MATCH = "2026-01-01-teste"
# D-37: a 2ª partida sintética da união (volta) e os match_ids REAIS do
# held-out — os testes do default da CLI escrevem mentions sob estes ids.
MATCH_VOLTA = "2026-02-02-teste-volta"
IDA_REAL = "2026-09-09-sulamericana-santos-fora"
CASA_REAL = "2026-09-16-sulamericana-santos-casa"


# --- fixtures sintéticos -------------------------------------------------------


def _linha(
    i,
    *,
    texto="o jogador fez um bom gol",
    ambiguous=False,
    nao_pontuavel=False,
    comment_id=None,
    match_id=MATCH,
    source="x",
):
    """Linha de mentions parquet com as 13 colunas pinadas (mention_id real —
    a chave de join de TODA a fase, D-24). mention_id é função de
    (comment_id, player_slug) — partidas/fontes distintas com comment_id
    distinto NÃO colidem (D-24)."""
    cid = comment_id if comment_id is not None else f"2099000000000{i:04d}"
    return {
        "mention_id": mention_id(cid, f"jogador-{i}"),
        "comment_id": cid,
        "match_id": match_id,
        "source": source,
        "player_slug": f"jogador-{i}",
        "ambiguous": ambiguous,
        "nao_pontuavel": nao_pontuavel,
        "spans": [[2, 9]],
        "matched_aliases": ["jogador"],
        "text_original": texto,
        "text_norm": texto,
        "author_hash": f"hash{i:04d}",
        "lang": "pt",
    }


def _linhas_padrao():
    r"""130 menções com flags observáveis controladas:
    0-55  gíria "bagre" (slang.yaml)  → dificil
    56    ambiguous=True, texto plano → dificil
    57    kkk                         → dificil
    58    🤡                          → dificil
    59    hashtag #\w+                → dificil
    60-119 texto plano               → dificil=False
    120-129 nao_pontuáveis (texto plano) → nunca na 2ª passada
    → 60 pontuáveis difíceis / 60 pontuáveis simples / 10 nao_pontuáveis."""
    linhas = [
        _linha(i, texto=f"que bagre esse jogador {i}") for i in range(56)
    ]
    linhas.append(_linha(56, texto="jogador comum no jogo", ambiguous=True))
    linhas.append(_linha(57, texto="kkkkk esse jogador me divertiu"))
    linhas.append(_linha(58, texto="olha o jogador ai 🤡"))
    linhas.append(_linha(59, texto="jogador-59 #foragalo"))
    linhas += [_linha(i) for i in range(60, 120)]
    linhas += [
        _linha(i, texto=f"respeito ao ídolo {i}", nao_pontuavel=True)
        for i in range(120, 130)
    ]
    return linhas


def _linhas_volta():
    r"""40 menções da 2ª partida sintética (D-37): 10 difíceis (bagre) + 30
    simples, nenhuma nao_pontuável — comment_id distintos dos da 1ª (mention_id
    é função de comment_id×jogador, D-24: sem colisão entre partidas)."""
    linhas = [
        _linha(
            i,
            texto=f"que bagre esse jogador {i}",
            comment_id=f"3000000000000{i:04d}",
            match_id=MATCH_VOLTA,
        )
        for i in range(10)
    ]
    linhas += [
        _linha(i, comment_id=f"3000000000000{i:04d}", match_id=MATCH_VOLTA)
        for i in range(10, 40)
    ]
    return linhas


def _linhas_ig():
    r"""14 menções da fonte instagram da 2ª partida sintética (D-37: volta
    INTEIRA — X + IG): 4 difíceis + 10 simples, comment_id próprios (fonte
    distinta ⇒ ids distintos — nunca colidem com o pool X da mesma partida)."""
    linhas = [
        _linha(
            i,
            texto=f"que bagre esse jogador {i}",
            comment_id=f"4000000000000{i:04d}",
            match_id=MATCH_VOLTA,
            source="instagram",
        )
        for i in range(4)
    ]
    linhas += [
        _linha(
            i,
            comment_id=f"4000000000000{i:04d}",
            match_id=MATCH_VOLTA,
            source="instagram",
        )
        for i in range(4, 14)
    ]
    return linhas


def _escrever_pools_volta(paths):
    """Grava a 2ª partida sintética nos DOIS pools (x + instagram) — D-37."""
    _escrever_mentions(paths, _linhas_volta(), match_id=MATCH_VOLTA)
    _escrever_mentions(
        paths, _linhas_ig(), match_id=MATCH_VOLTA, source="instagram"
    )


def _escrever_mentions(paths, linhas, match_id=MATCH, source="x"):
    paths.data_interim.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(linhas, columns=list(MENTION_COLUMNS)).to_parquet(
        paths.data_interim / f"mentions_{match_id}_{source}.parquet"
    )


def _escrever_slang(paths):
    paths.configs.mkdir(parents=True, exist_ok=True)
    (paths.configs / "slang.yaml").write_text(SLANG_MINIMO, encoding="utf-8")


@pytest.fixture
def mentions_sinteticas(paths):
    """Fixture completa: mentions parquet (130 linhas) + slang.yaml mínimo em
    tmp configs — o build consome SOMENTE insumos do tmp_path."""
    _escrever_mentions(paths, _linhas_padrao())
    _escrever_slang(paths)
    return paths


# --- constantes do protocolo pinadas -------------------------------------------


class TestConstantes:
    def test_constantes_do_protocolo_pinadas(self):
        """Lote 50 e alvo 100 são alvos operacionais PINADOS (frontmatter do
        plano — mudar é emenda ao §5 do protocolo, nunca edição silenciosa);
        a seed da 2ª passada é PRÓPRIA e distinta da principal (D-30)."""
        assert GOLD_LOTE_TAMANHO == 50
        assert GOLD_RETEST_ALVO == 100
        assert isinstance(GOLD_SEED, int)
        assert SEED_RETEST != GOLD_SEED


# --- schema pinado -------------------------------------------------------------


class TestSchema:
    def test_constante_do_modulo_igual_ao_contrato(self):
        assert GOLD_MANIFEST_COLUMNS == COLUNAS_ESPERADAS

    def test_manifest_gravado_com_as_colunas_na_ordem(self, mentions_sinteticas):
        build_gold_manifest(MATCH, "x", GOLD_SEED, mentions_sinteticas)
        man = pd.read_parquet(mentions_sinteticas.data_gold / "gold_manifest.parquet")
        assert list(man.columns) == list(COLUNAS_ESPERADAS)

    def test_seed_gravada_em_todas_as_linhas(self, mentions_sinteticas):
        build_gold_manifest(MATCH, "x", GOLD_SEED, mentions_sinteticas)
        man = pd.read_parquet(mentions_sinteticas.data_gold / "gold_manifest.parquet")
        assert man["seed"].nunique() == 1
        assert int(man["seed"].iloc[0]) == GOLD_SEED


# --- ordem às cegas + lotes ----------------------------------------------------


class TestOrdemELotes:
    def test_ordem_e_permutacao_completa_1_a_n(self, mentions_sinteticas):
        build_gold_manifest(MATCH, "x", GOLD_SEED, mentions_sinteticas)
        man = pd.read_parquet(mentions_sinteticas.data_gold / "gold_manifest.parquet")
        assert man["ordem"].nunique() == len(man)
        assert set(man["ordem"]) == set(range(1, len(man) + 1))

    def test_ordem_e_embaralhada_nao_canonica(self, mentions_sinteticas):
        """Às cegas (§6): a ordem NÃO é a ordenação canônica por mention_id —
        o shuffle com seed é o que quebra a ordem de coleta/tempo."""
        build_gold_manifest(MATCH, "x", GOLD_SEED, mentions_sinteticas)
        man = pd.read_parquet(mentions_sinteticas.data_gold / "gold_manifest.parquet")
        pela_ordem = man.sort_values("ordem")["mention_id"].tolist()
        canonica = sorted(man["mention_id"].tolist())
        assert pela_ordem != canonica

    def test_lotes_de_50_cobrem_o_total(self, mentions_sinteticas):
        build_gold_manifest(MATCH, "x", GOLD_SEED, mentions_sinteticas)
        man = pd.read_parquet(mentions_sinteticas.data_gold / "gold_manifest.parquet")
        esperado_max = -(-len(man) // GOLD_LOTE_TAMANHO)  # ceil
        assert man["lote"].max() == esperado_max
        assert man.groupby("lote").size().max() <= GOLD_LOTE_TAMANHO
        assert set(man["lote"]) == set(range(1, esperado_max + 1))

    def test_lote_da_ordem_consistente(self, mentions_sinteticas):
        build_gold_manifest(MATCH, "x", GOLD_SEED, mentions_sinteticas)
        man = pd.read_parquet(mentions_sinteticas.data_gold / "gold_manifest.parquet")
        recalculado = (man["ordem"] - 1) // GOLD_LOTE_TAMANHO + 1
        assert (man["lote"] == recalculado).all()


# --- determinismo (prova por teste, não por inspeção) --------------------------


class TestDeterminismo:
    def test_duas_execucoes_produzem_manifesto_idente(self, mentions_sinteticas):
        build_gold_manifest(MATCH, "x", GOLD_SEED, mentions_sinteticas)
        a = pd.read_parquet(mentions_sinteticas.data_gold / "gold_manifest.parquet")
        build_gold_manifest(MATCH, "x", GOLD_SEED, mentions_sinteticas)
        b = pd.read_parquet(mentions_sinteticas.data_gold / "gold_manifest.parquet")
        pd.testing.assert_frame_equal(a, b)

    def test_re_execucao_nao_deixa_part_residual(self, mentions_sinteticas):
        build_gold_manifest(MATCH, "x", GOLD_SEED, mentions_sinteticas)
        build_gold_manifest(MATCH, "x", GOLD_SEED, mentions_sinteticas)
        residuais = list(mentions_sinteticas.data_gold.glob("*.part"))
        assert residuais == []

    def test_seed_diferente_produz_ordem_diferente(self, mentions_sinteticas):
        build_gold_manifest(MATCH, "x", GOLD_SEED, mentions_sinteticas)
        a = pd.read_parquet(mentions_sinteticas.data_gold / "gold_manifest.parquet")
        build_gold_manifest(MATCH, "x", SEED_RETEST, mentions_sinteticas)
        b = pd.read_parquet(mentions_sinteticas.data_gold / "gold_manifest.parquet")
        assert (
            a.sort_values("ordem")["mention_id"].tolist()
            != b.sort_values("ordem")["mention_id"].tolist()
        )


# --- flag dificil: D-31 sem vazamento ------------------------------------------


class TestMarcarDificeis:
    def test_cada_fonte_observavel_marca_isoladamente(self):
        df = pd.DataFrame([
            {"ambiguous": True, "text_norm": "texto plano"},
            {"ambiguous": False, "text_norm": "rir com kkk"},
            {"ambiguous": False, "text_norm": "palhacada 🤡"},
            {"ambiguous": False, "text_norm": "que bagre feio"},
            {"ambiguous": False, "text_norm": "#foragalo de novo"},
            {"ambiguous": False, "text_norm": "bom jogo hoje"},
        ])
        flags = marcar_dificeis(df, ["bagre"])
        assert flags.tolist() == [True, True, True, True, True, False]

    def test_termos_de_slang_vem_do_yaml_injetado_nao_de_lista_no_modulo(self):
        """O consumidor compartilha a MESMA verdade do slang.yaml (mesmo
        princípio D-22/D-23): termo fora do yaml NÃO marca; termo no yaml marca."""
        df = pd.DataFrame([
            {"ambiguous": False, "text_norm": "que perninha feia"},
        ])
        assert marcar_dificeis(df, ["bagre"]).tolist() == [False]
        assert marcar_dificeis(df, ["perninha"]).tolist() == [True]

    def test_regexp_escape_de_termos_com_meta_caractere(self):
        df = pd.DataFrame([
            {"ambiguous": False, "text_norm": "virou (craque)??"},
        ])
        assert marcar_dificeis(df, ["(craque)"]).tolist() == [True]


class TestEstratificacaoSemVazamento:
    def test_flag_do_manifest_derivavel_somente_de_observaveis(
        self, mentions_sinteticas
    ):
        """Reimplementação INDEPENDENTE da regra no teste — se a `dificil` do
        manifest derivar de qualquer coisa além de ambiguous/texto/gíria/
        hashtag, este teste quebra (proibição do frontmatter, Pitfall 3)."""
        build_gold_manifest(MATCH, "x", GOLD_SEED, mentions_sinteticas)
        man = pd.read_parquet(mentions_sinteticas.data_gold / "gold_manifest.parquet")
        texto = man["text_norm"].str.lower()
        esperado = (
            man["ambiguous"].astype(bool)
            | texto.str.contains("kkk", regex=False)
            | texto.str.contains("🤡", regex=False)
            | texto.str.contains("bagre", regex=False)
            | texto.str.contains(r"#\w+", regex=True)
        )
        assert (man["dificil"].astype(bool) == esperado).all()

    def test_nenhuma_funcao_do_sampling_referencia_coluna_fora_do_schema(self):
        """Prova estrutural de que nenhum derivado de rótulo existe no pipeline
        do GOLD: toda coluna acessada em df[...] nas funções do manifest pertence
        ao schema de menção (13) + colunas do gold (5). Um `df["label"]` ou
        similar NEM COMPILA contra este teste (a classe não existe no sorteio).

        Desde o 03-05 (RIGOR-05), `build_audit_sample` é a ÚNICA função do
        módulo com acesso a rótulo silver — exceção registrada no plano (a
        comparação da auditoria é humano-vs-silver; no GOLD continua
        proibido, Pitfall 3). O escaneamento por função mantém a garantia
        para o pipeline do gold E pina que a exceção é exclusiva."""
        permitidas = set(COLUNAS_ESPERADAS)
        funcoes_gold = (
            sampling.marcar_dificeis,
            sampling._subconjunto_retest,
            sampling.fila_retest,
            sampling._ler_pools,
            sampling._montar_manifest,
            sampling.build_gold_manifest,
            sampling.build_gold_manifest_union,
        )
        for funcao in funcoes_gold:
            fonte = inspect.getsource(funcao)
            acessadas = set(re.findall(r'\[[\'"]([a-z_]+)[\'"]\]', fonte))
            fora = acessadas - permitidas
            assert fora == set(), (
                f"{funcao.__name__}: colunas fora do schema pinado: {sorted(fora)}"
            )
        # a exceção da auditoria é EXCLUSIVA: usa rótulo silver e nenhuma
        # função do gold toca 'label' (o loop acima já garante); pina que a
        # função de auditoria existe e é a única citando label_silver
        fonte_audit = inspect.getsource(sampling.build_audit_sample)
        assert "label_silver" in fonte_audit

    def test_fonte_de_marcar_dificeis_nao_cita_rotulo_nem_silver(self):
        fonte = inspect.getsource(sampling.marcar_dificeis)
        for proibido in ("label", "silver", "prediction", "judgment"):
            assert proibido not in fonte, (
                f"marcar_dificeis não pode citar '{proibido}' — estratificação "
                "D-31 usa EXCLUSIVAMENTE flags observáveis (Pitfall 3)"
            )


# --- subconjunto segunda_passada ------------------------------------------------


class TestSegundaPassada:
    def test_somente_pontuaveis_e_alvo_100_50_por_estrato(self, mentions_sinteticas):
        build_gold_manifest(MATCH, "x", GOLD_SEED, mentions_sinteticas)
        man = pd.read_parquet(mentions_sinteticas.data_gold / "gold_manifest.parquet")
        sp = man[man["segunda_passada"].astype(bool)]
        assert not sp["nao_pontuavel"].any()
        assert len(sp) == GOLD_RETEST_ALVO
        assert int(sp["dificil"].sum()) == GOLD_RETEST_ALVO // 2
        assert int((~sp["dificil"].astype(bool)).sum()) == GOLD_RETEST_ALVO // 2

    def test_estrato_curto_topa_ate_o_alvo_incluindo_todo_o_estrato(
        self, paths
    ):
        """Quando o estrato dificil é curto (10 < 50), o subconjunto topa o
        alvo ≈100 com TODAS as difíceis + complemento das simples — nunca
        abaixo de 90, nunca com nao_pontuável."""
        linhas = [
            _linha(i, texto=f"que bagre esse jogador {i}") for i in range(10)
        ]
        linhas += [_linha(i) for i in range(10, 160)]
        linhas += [
            _linha(i, texto=f"respeito ao ídolo {i}", nao_pontuavel=True)
            for i in range(160, 170)
        ]
        _escrever_mentions(paths, linhas)
        _escrever_slang(paths)
        build_gold_manifest(MATCH, "x", GOLD_SEED, paths)
        man = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
        sp = man[man["segunda_passada"].astype(bool)]
        assert not sp["nao_pontuavel"].any()
        assert 90 <= len(sp) <= GOLD_RETEST_ALVO
        assert int(sp["dificil"].sum()) == 10  # todo o estrato curto entra

    def test_subconjunto_nao_vira_da_seed_principal_da_ordem(self, mentions_sinteticas):
        """D-30/D-31: a escolha do subconjunto usa SEED_RETEST — a mesma
        população com seed principal distinta muda o subconjunto sorteado
        (as duas passadas não podem compartilhar conveniência de ordenação)."""
        build_gold_manifest(MATCH, "x", GOLD_SEED, mentions_sinteticas)
        man = pd.read_parquet(mentions_sinteticas.data_gold / "gold_manifest.parquet")
        sp1 = set(man[man["segunda_passada"].astype(bool)]["mention_id"])
        build_gold_manifest(MATCH, "x", SEED_RETEST, mentions_sinteticas)
        man2 = pd.read_parquet(mentions_sinteticas.data_gold / "gold_manifest.parquet")
        sp2 = set(man2[man2["segunda_passada"].astype(bool)]["mention_id"])
        assert sp1 != sp2


# --- D-37: held-out com DUAS partidas — build da UNIÃO --------------------------


class TestD37Constantes:
    def test_held_out_match_ids_exportado_com_as_duas_partidas(self):
        """D-37 (emenda de protocolo, 2026-09-21): o held-out passa a ter DUAS
        partidas — ida D-27 (Santos fora) + volta (Santos casa, inteira). A
        constante é exportada para o assert de disjunção do silver (03-05: a
        volta NUNCA entra no silver)."""
        from termometro.annotation_app.sampling import (
            GOLD_POOLS_DEFAULT,
            HELD_OUT_MATCH_IDS,
        )

        assert HELD_OUT_MATCH_IDS == frozenset({
            "2026-09-09-sulamericana-santos-fora",
            "2026-09-16-sulamericana-santos-casa",
        })
        # Os 3 pools do default (volta INTEIRA: X + instagram) são todos do
        # held-out — nenhum pool de treino vaza para o gold por engano.
        assert GOLD_POOLS_DEFAULT == (
            ("2026-09-09-sulamericana-santos-fora", "x"),
            ("2026-09-16-sulamericana-santos-casa", "x"),
            ("2026-09-16-sulamericana-santos-casa", "instagram"),
        )
        assert {m for m, _ in GOLD_POOLS_DEFAULT} == set(HELD_OUT_MATCH_IDS)


class TestBuildUniao:
    """Build multi-partida (D-37): UNIÃO dos pools do held-out com UM shuffle
    GLOBAL (a ordem às cegas nunca clusteriza por partida — o resultado do
    jogo vazaria pela posição), estratificação D-31 recomputada sobre a união
    e schema do manifest preservado."""

    def _construir_uniao(self, paths, seed=GOLD_SEED):
        _escrever_mentions(paths, _linhas_padrao())
        _escrever_pools_volta(paths)
        _escrever_slang(paths)
        from termometro.annotation_app.sampling import build_gold_manifest_union

        return build_gold_manifest_union(
            [(MATCH, "x"), (MATCH_VOLTA, "x"), (MATCH_VOLTA, "instagram")],
            seed,
            paths,
        )

    def test_uniao_total_e_a_soma_e_ordem_global_1_a_n(self, paths):
        resumo = self._construir_uniao(paths)
        man = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
        # total = soma dos 3 pools (130 + 40 + 14) — nada descartado, nada duplicado
        assert resumo["total"] == 184 == len(man)
        assert man["mention_id"].nunique() == len(man)
        # ordem às cegas GLOBAL: 1..N contígua sobre a UNIÃO inteira
        assert man["ordem"].nunique() == len(man)
        assert set(man["ordem"]) == set(range(1, len(man) + 1))
        assert set(man["match_id"]) == {MATCH, MATCH_VOLTA}
        assert set(man["source"]) == {"x", "instagram"}
        assert int(man["seed"].iloc[0]) == GOLD_SEED

    def test_uniao_ordem_e_um_shuffle_global_nao_bloco_por_partida(self, paths):
        """D-37: NUNCA concatenar bloco-ida → bloco-volta — a ordem embaralhada
        mistura as partidas em toda a extensão (determinístico com GOLD_SEED)."""
        self._construir_uniao(paths)
        man = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
        pela_ordem = man.sort_values("ordem", kind="stable")
        metade = len(pela_ordem) // 2
        assert set(pela_ordem.head(metade)["match_id"]) == {MATCH, MATCH_VOLTA}
        assert set(pela_ordem.tail(metade)["match_id"]) == {MATCH, MATCH_VOLTA}
        # e a sequência NÃO é a concatenação canônica dos blocos por pool:
        blocos = sorted(l["mention_id"] for l in _linhas_padrao()) + sorted(
            l["mention_id"] for l in _linhas_volta() + _linhas_ig()
        )
        assert pela_ordem["mention_id"].tolist() != blocos

    def test_uniao_determinista_mesma_seed_e_ordem_muda_com_outra_seed(
        self, paths
    ):
        self._construir_uniao(paths)
        a = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
        self._construir_uniao(paths)
        b = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
        pd.testing.assert_frame_equal(a, b)
        # mesma população, outra seed → outra ordem global (e nada mais muda)
        self._construir_uniao(paths, seed=SEED_RETEST)
        c = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
        assert len(c) == len(a)
        assert (
            a.sort_values("ordem")["mention_id"].tolist()
            != c.sort_values("ordem")["mention_id"].tolist()
        )

    def test_uniao_stratificacao_recomputada_union_wide(self, paths):
        """dificil (D-31) é flag OBSERVÁVEL recomputada sobre a UNIÃO (nunca
        herdada por pool) e a 2ª passada topa 100 = 50/50 dentro das
        pontuáveis da união — reimplantação independente da regra no teste."""
        self._construir_uniao(paths)
        man = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
        texto = man["text_norm"].str.lower()
        esperado = (
            man["ambiguous"].astype(bool)
            | texto.str.contains("kkk", regex=False)
            | texto.str.contains("🤡", regex=False)
            | texto.str.contains("bagre", regex=False)
            | texto.str.contains(r"#\w+", regex=True)
        )
        assert (man["dificil"].astype(bool) == esperado).all()
        # 60 difíceis da 1ª + 10 da volta-x + 4 da volta-ig = 74 na união
        assert int(man["dificil"].sum()) == 74
        sp = man[man["segunda_passada"].astype(bool)]
        assert not sp["nao_pontuavel"].any()
        assert len(sp) == GOLD_RETEST_ALVO
        assert int(sp["dificil"].sum()) == GOLD_RETEST_ALVO // 2
        assert int((~sp["dificil"].astype(bool)).sum()) == GOLD_RETEST_ALVO // 2
        # o subconjunto bebe das DUAS partidas (estratos da união, D-37)
        assert set(sp["match_id"]) == {MATCH, MATCH_VOLTA}

    def test_uniao_schema_do_manifest_preservado(self, paths):
        """A emenda D-37 NÃO estende o schema: as 18 colunas do contrato
        permanecem exatas (a store/app/κ continuam lendo o mesmo manifest)."""
        self._construir_uniao(paths)
        man = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
        assert list(man.columns) == list(COLUNAS_ESPERADAS)

    def test_uniao_mention_id_duplicado_entre_pools_recusado(self, paths):
        """Mesma menção (mesmo comment_id×jogador ⇒ mesmo mention_id, D-24)
        em dois pools viola a identidade 1 linha = 1 menção sobre a UNIÃO —
        nada é gravado (T-02C-01)."""
        _escrever_mentions(paths, _linhas_padrao())
        _escrever_slang(paths)
        colidindo = dict(_linhas_padrao()[0])
        colidindo["match_id"] = MATCH_VOLTA  # "outra partida", mesmo conteúdo
        _escrever_mentions(
            paths, _linhas_volta() + [colidindo], match_id=MATCH_VOLTA
        )
        from termometro.annotation_app.sampling import build_gold_manifest_union

        with pytest.raises(ValueError, match="identidade"):
            build_gold_manifest_union(
                [(MATCH, "x"), (MATCH_VOLTA, "x")], GOLD_SEED, paths
            )
        assert not (paths.data_gold / "gold_manifest.parquet").exists()

    def test_uniao_pool_ausente_recusado_e_nada_gravado(self, paths):
        _escrever_mentions(paths, _linhas_padrao())
        _escrever_slang(paths)
        from termometro.annotation_app.sampling import build_gold_manifest_union

        with pytest.raises(FileNotFoundError, match="termometro-extract"):
            build_gold_manifest_union(
                [(MATCH, "x"), (MATCH_VOLTA, "instagram")], GOLD_SEED, paths
            )
        assert not (paths.data_gold / "gold_manifest.parquet").exists()

    def test_pool_unico_vazio_na_uniao_recusado(self, paths):
        _escrever_mentions(paths, _linhas_padrao())
        _escrever_slang(paths)
        _escrever_mentions(paths, [], match_id=MATCH_VOLTA)
        from termometro.annotation_app.sampling import build_gold_manifest_union

        with pytest.raises(ValueError, match="0 linhas"):
            build_gold_manifest_union(
                [(MATCH, "x"), (MATCH_VOLTA, "x")], GOLD_SEED, paths
            )
        assert not (paths.data_gold / "gold_manifest.parquet").exists()


# --- recusas (entrada vazia / ausente / identidade violada) ---------------------


class TestRecusas:
    def test_mentions_ausente_erro_nomeando_o_produtor(self, paths):
        _escrever_slang(paths)
        with pytest.raises(FileNotFoundError, match="termometro-extract"):
            build_gold_manifest(MATCH, "x", GOLD_SEED, paths)
        assert not (paths.data_gold / "gold_manifest.parquet").exists()

    def test_partida_sem_mencoes_recusada_e_nada_gravado(self, paths):
        _escrever_mentions(paths, [])
        _escrever_slang(paths)
        with pytest.raises(ValueError, match="0 linhas"):
            build_gold_manifest(MATCH, "x", GOLD_SEED, paths)
        assert not (paths.data_gold / "gold_manifest.parquet").exists()

    def test_identidade_violada_nada_gravado(self, paths):
        """mention_id duplicado viola a identidade 1 linha = 1 menção (D-24) —
        o manifest nunca nasce com granularidade re-derivada (T-02C-01)."""
        linhas = _linhas_padrao()
        duplicada = dict(linhas[0])
        linhas.append(duplicada)
        _escrever_mentions(paths, linhas)
        _escrever_slang(paths)
        with pytest.raises(ValueError, match="identidade"):
            build_gold_manifest(MATCH, "x", GOLD_SEED, paths)
        assert not (paths.data_gold / "gold_manifest.parquet").exists()


# --- CLI termometro-gold --------------------------------------------------------


class TestCliGold:
    def test_build_exit_0_grava_manifest_e_sumario(self, mentions_sinteticas, capsys):
        rc = gold(["build", "--match", MATCH, "--source", "x"], paths=mentions_sinteticas)
        assert rc == 0
        saida = capsys.readouterr().out
        assert "130" in saida  # total
        assert "10" in saida  # nao_pontuaveis
        assert f"seed={GOLD_SEED}" in saida
        assert (mentions_sinteticas.data_gold / "gold_manifest.parquet").exists()

    def test_build_com_defaults_da_held_out_d27(self, mentions_sinteticas):
        """Defaults fixados na partida held-out (D-27) — o comando nu
        `termometro-gold build` aponta para Santos/x sem flags."""
        from termometro.annotation_app.sampling import (
            GOLD_MATCH_DEFAULT,
            GOLD_SOURCE_DEFAULT,
        )

        assert GOLD_MATCH_DEFAULT == "2026-09-09-sulamericana-santos-fora"
        assert GOLD_SOURCE_DEFAULT == "x"

    def test_insumo_ausente_exit_2(self, paths, capsys):
        _escrever_slang(paths)
        rc = gold(["build", "--match", MATCH, "--source", "x"], paths=paths)
        assert rc == 2
        assert "termometro-extract" in capsys.readouterr().err

    def test_partida_vazia_exit_2_e_nada_gravado(self, paths):
        _escrever_mentions(paths, [])
        _escrever_slang(paths)
        rc = gold(["build", "--match", MATCH, "--source", "x"], paths=paths)
        assert rc == 2
        assert not (paths.data_gold / "gold_manifest.parquet").exists()

    def test_cli_grava_com_a_seed_do_protocolo(self, mentions_sinteticas):
        rc = gold(["build", "--match", MATCH, "--source", "x"], paths=mentions_sinteticas)
        assert rc == 0
        man = pd.read_parquet(mentions_sinteticas.data_gold / "gold_manifest.parquet")
        assert int(man["seed"].iloc[0]) == GOLD_SEED

    # --- D-37: default da CLI = UNIÃO do held-out inteiro ------------------

    def test_cli_sem_flags_constroi_a_uniao_do_held_out_d37(self, paths, capsys):
        """`termometro-gold build` nu (sem flags) constrói a UNIÃO dos pools
        do held-out (D-37): ida D-27 + volta inteira (X + instagram) — os
        mentions sintéticos usam os match_ids REAIS do held-out."""
        _escrever_mentions(
            paths, [dict(l, match_id=IDA_REAL) for l in _linhas_padrao()],
            match_id=IDA_REAL,
        )
        _escrever_mentions(
            paths,
            [
                dict(l, match_id=CASA_REAL)
                for l in _linhas_volta()
            ],
            match_id=CASA_REAL,
        )
        _escrever_mentions(
            paths,
            [dict(l, match_id=CASA_REAL) for l in _linhas_ig()],
            match_id=CASA_REAL,
            source="instagram",
        )
        _escrever_slang(paths)
        rc = gold(["build"], paths=paths)
        assert rc == 0
        saida = capsys.readouterr().out
        assert "184" in saida  # 130 + 40 + 14
        assert IDA_REAL in saida and CASA_REAL in saida  # composição por pool
        man = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
        assert len(man) == 184
        assert set(man["match_id"]) == {IDA_REAL, CASA_REAL}
        assert set(man["source"]) == {"x", "instagram"}
        assert int(man["seed"].iloc[0]) == GOLD_SEED

    def test_cli_override_um_pool_reproduz_build_singular(self, paths):
        """D-37 preserva o override --match/--source: reprodutibilidade de um
        pool único (o caminho antigo D-27 continua funcionando por flag)."""
        _escrever_mentions(paths, _linhas_padrao())
        _escrever_slang(paths)
        rc = gold(["build", "--match", MATCH, "--source", "x"], paths=paths)
        assert rc == 0
        man = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
        assert len(man) == 130
        assert set(man["match_id"]) == {MATCH}

    def test_cli_flags_parciais_erro_de_uso(self, paths):
        """--match sem --source (ou vice-versa) é uso inválido — a união é o
        default; o override exige o PAR completo (nunca um pool implícito)."""
        _escrever_slang(paths)
        with pytest.raises(SystemExit):
            gold(["build", "--match", MATCH], paths=paths)


# --- 03-06: termometro-gold finalize — gold_set.parquet final -------------------

GOLD_SET_ESPERADAS = (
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

LABELS_CICLO = ("positivo", "neutro", "negativo")


def _anotar_manifest(
    paths, override=None, orfaos=(), faltando=(), annotated_at="2026-09-21T21:00:00Z"
):
    """Escreve gold_annotations.parquet de passada 1 cobrindo o manifest do
    tmp_path: nao_pontuáveis → sem_classe (D-21), pontuáveis → ciclo
    pos/neu/neg; `override` troca rótulos por mention_id (casos D-36/B),
    `orfaos` anexa linhas FORA do manifest (emenda D-36 — o store tolera),
    `faltando` omite mention_ids (simula anotação incompleta)."""
    man = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
    registros = []
    for _, row in man.iterrows():
        mid = row["mention_id"]
        if mid in faltando:
            continue
        if bool(row["nao_pontuavel"]):
            label = "sem_classe"
        else:
            label = LABELS_CICLO[len(registros) % 3]
        if override and mid in override:
            label = override[mid]
        registros.append({
            "mention_id": mid,
            "passada": 1,
            "label": label,
            "nota_duvida": None,
            "annotated_at": annotated_at,
            "seed_ordem": len(registros),
        })
    for oid in orfaos:
        registros.append({
            "mention_id": oid,
            "passada": 1,
            "label": "sem_classe",
            "nota_duvida": None,
            "annotated_at": annotated_at,
            "seed_ordem": len(registros),
        })
    paths.data_gold.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(registros).to_parquet(
        paths.data_gold / "gold_annotations.parquet"
    )


def _montar_manifest_basico(paths):
    """Mencoes + slang + build do manifest (130 linhas) — sem anotações."""
    _escrever_mentions(paths, _linhas_padrao())
    _escrever_slang(paths)
    build_gold_manifest(MATCH, "x", GOLD_SEED, paths)


def _montar_gold_anotado(paths, **kwargs):
    """Manifest (130 linhas) + anotações de passada 1 cobrindo-o — o mundo
    mínimo do finalize."""
    _escrever_mentions(paths, _linhas_padrao())
    _escrever_slang(paths)
    build_gold_manifest(MATCH, "x", GOLD_SEED, paths)
    _anotar_manifest(paths, **kwargs)


class TestGoldSetColumns:
    def test_constante_do_modulo_igual_ao_contrato(self):
        """GOLD_SET_COLUMNS é o contrato do artefato final (plano 03-06): as
        11 colunas pinadas NESTA ordem — o que a Fase 4 consome."""
        from termometro.cli import GOLD_SET_COLUMNS

        assert GOLD_SET_COLUMNS == GOLD_SET_ESPERADAS


class TestFinalize:
    """`termometro-gold finalize` (03-06): join manifest × annotations de
    passada 1 por mention_id → data/gold/gold_set.parquet com identidade
    AFIRMADA antes de gravar (T-02C-01) e o órfão da emenda D-36 FORA."""

    def test_finalize_exit_0_grava_gold_set_com_colunas_pinadas(
        self, paths, capsys
    ):
        _montar_gold_anotado(paths)
        rc = gold(["finalize"], paths=paths)
        assert rc == 0
        saida = capsys.readouterr().out
        assert "130" in saida  # total do join
        gs = pd.read_parquet(paths.data_gold / "gold_set.parquet")
        assert list(gs.columns) == list(GOLD_SET_ESPERADAS)
        assert len(gs) == 130
        # join 1:1 — todo mention_id do manifest está no gold_set, sem duplicata
        man = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
        assert set(gs["mention_id"]) == set(man["mention_id"])
        assert gs["mention_id"].nunique() == len(gs)

    def test_finalize_rotulo_cobre_manifest_e_identidade_fecha(self, paths):
        """Identidade do gold_set AFIRMADA: total == com classe + sem_classe;
        TODA nao_pontuável (D-21) é sem_classe; labels no domínio fechado."""
        _montar_gold_anotado(paths)
        assert gold(["finalize"], paths=paths) == 0
        gs = pd.read_parquet(paths.data_gold / "gold_set.parquet")
        com_classe = int(gs["label"].isin(LABELS_CICLO).sum())
        sem = int((gs["label"] == "sem_classe").sum())
        assert com_classe + sem == len(gs)
        nao_pont = gs[gs["nao_pontuavel"].astype(bool)]
        assert (nao_pont["label"] == "sem_classe").all()
        assert set(gs["label"]) <= {"positivo", "neutro", "negativo", "sem_classe"}

    def test_finalize_orfao_da_emenda_fica_fora_do_parquet(self, paths):
        """O órfão registrado da emenda D-36 (linha anotada fora do manifest)
        NUNCA entra no gold_set — o parquet é o join com o manifest 1:1."""
        _montar_gold_anotado(paths, orfaos=("orfa000", "orfa001"))
        ann = pd.read_parquet(paths.data_gold / "gold_annotations.parquet")
        assert len(ann) == 132  # 130 do manifest + 2 órfãos
        assert gold(["finalize"], paths=paths) == 0
        gs = pd.read_parquet(paths.data_gold / "gold_set.parquet")
        assert len(gs) == 130
        assert "orfa000" not in set(gs["mention_id"])

    def test_finalize_sem_classe_em_pontuavel_ambiguous_aceito_d36b(self, paths):
        """D-36/B: sem_classe em PONTUÁVEL é legítimo quando ambiguous — a
        emenda do app (botão sem_classe para referente que escapa) preservada
        no artefato final."""
        _montar_manifest_basico(paths)
        man = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
        amb_pont = man[
            man["ambiguous"].astype(bool) & ~man["nao_pontuavel"].astype(bool)
        ]["mention_id"]
        assert len(amb_pont) >= 1
        _anotar_manifest(paths, override={amb_pont.iloc[0]: "sem_classe"})
        assert gold(["finalize"], paths=paths) == 0
        gs = pd.read_parquet(paths.data_gold / "gold_set.parquet")
        linha = gs[gs["mention_id"] == amb_pont.iloc[0]].iloc[0]
        assert linha["label"] == "sem_classe"
        assert bool(linha["ambiguous"]) is True

    def test_finalize_sem_classe_em_pontuavel_nao_ambiguous_exit_1_sem_arquivo(
        self, paths, capsys
    ):
        """Um sem_classe em pontuável NÃO-ambiguous é violação real (a regra
        D-36/B exige ambiguous) — exit 1 e NENHUM arquivo gravado (T-02C-01)."""
        _montar_manifest_basico(paths)
        man = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
        pont_plana = man[
            ~man["ambiguous"].astype(bool) & ~man["nao_pontuavel"].astype(bool)
        ]["mention_id"].iloc[0]
        _anotar_manifest(paths, override={pont_plana: "sem_classe"})
        rc = gold(["finalize"], paths=paths)
        assert rc == 1
        assert "ambiguous" in capsys.readouterr().err
        assert not (paths.data_gold / "gold_set.parquet").exists()

    def test_finalize_anotacao_ausente_exit_1_sem_arquivo(self, paths, capsys):
        """Manifest com menção SEM rótulo de passada 1 → identidade do join
        violada: exit 1 SEM gravar (o gold_set nunca nasce de join furado)."""
        _montar_manifest_basico(paths)
        man = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
        _anotar_manifest(paths, faltando={man["mention_id"].iloc[0]})
        rc = gold(["finalize"], paths=paths)
        assert rc == 1
        assert "sem rótulo" in capsys.readouterr().err
        assert not (paths.data_gold / "gold_set.parquet").exists()

    def test_finalize_label_fora_do_dominio_exit_1_sem_arquivo(self, paths, capsys):
        """Label fora do domínio fechado (store LABEL_DOMAIN) → exit 1 sem
        gravar — o parquet final não herda rótulo inválido do anotador."""
        _montar_manifest_basico(paths)
        man = pd.read_parquet(paths.data_gold / "gold_manifest.parquet")
        _anotar_manifest(paths, override={man["mention_id"].iloc[0]: "talvez"})
        rc = gold(["finalize"], paths=paths)
        assert rc == 1
        assert not (paths.data_gold / "gold_set.parquet").exists()

    def test_finalize_deterministico_re_execucao_idente_sem_part(
        self, paths
    ):
        """Re-execução determinística (behavior do plano): finalize regrava o
        MESMO parquet — o join é determinístico e annotated_at NÃO entra."""
        _montar_gold_anotado(paths)
        assert gold(["finalize"], paths=paths) == 0
        a = pd.read_parquet(paths.data_gold / "gold_set.parquet")
        assert gold(["finalize"], paths=paths) == 0
        b = pd.read_parquet(paths.data_gold / "gold_set.parquet")
        pd.testing.assert_frame_equal(a, b)
        assert list(paths.data_gold.glob("*.part")) == []

    def test_finalize_nao_vaza_annotated_nem_seed_no_parquet(self, paths):
        """Colunas de PROCESSO (annotated_at, seed_ordem, passada, ordem,
        lote) ficam FORA do artefato final — GOLD_SET_COLUMNS é fechado."""
        _montar_gold_anotado(paths)
        assert gold(["finalize"], paths=paths) == 0
        gs = pd.read_parquet(paths.data_gold / "gold_set.parquet")
        for proibida in ("annotated_at", "seed_ordem", "passada", "ordem", "lote", "seed"):
            assert proibida not in gs.columns

    def test_finalize_sem_annotations_exit_2(self, paths, capsys):
        """Sem gold_annotations.parquet → exit 2 nomeando o produtor (mold
        build: insumo ausente é erro de uso, não de identidade)."""
        _montar_manifest_basico(paths)
        rc = gold(["finalize"], paths=paths)
        assert rc == 2
        assert "termometro-annotate-app" in capsys.readouterr().err

    def test_finalize_sem_manifest_exit_2(self, paths, capsys):
        """Sem gold_manifest.parquet → exit 2 nomeando o produtor."""
        paths.data_gold.mkdir(parents=True, exist_ok=True)
        rc = gold(["finalize"], paths=paths)
        assert rc == 2
        assert "termometro-gold build" in capsys.readouterr().err
