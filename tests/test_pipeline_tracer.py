r"""Tracer e2e da Fase 2 (plano 02-01 Task 1): espelho → corpus → menções → funil.

Um ÚNICO caminho ponta a ponta, produção: registro de espelho sanitizado
sintético → linha de corpus (15 colunas canônicas + text_norm) → N linhas de
menção com spans válidos em text_original → contadores do funil com a
identidade fechando. Pina as decisões D-12/D-13/D-14 (text_norm), D-16/D-19
(filtros), D-20/D-21/D-24/D-25 (menções) e o invariante de fold
(len preservado → spans 1:1 com text_original).
"""

import pytest

from termometro.aliases import (
    AliasesFile,
    build_alias_index,
    load_aliases,
    load_slang_lexicon,
    load_spam_config,
)
from termometro.collect.dedupe import dedupe_by_comment_id
from termometro.extract.matching import build_alias_matcher, fold
from termometro.extract.mentions import mention_id, mentions_for_comment
from termometro.preprocess import filters
from termometro.preprocess.normalize import normalize_text
from termometro.preprocess.pipeline import (
    CORPUS_COLUMNS,
    funnel_counters,
    record_to_corpus_row,
)

MATCH_ID = "2026-09-12-brasileirao-fluminense-casa"

# Registro de espelho sanitizado sintético — texto hostil de verdade: handle,
# acento, pontuação repetida, URL, hashtag e emoji com modificador de tom de pele.
TEXTO_PRINCIPAL = (
    "O @hulk foi bem demais, mas o Éverson sumiu!!! "
    "https://x.com/a #forascarpa gooooool 🙏🏻"
)


def _registro(comment_id, texto, lang="pt"):
    return {
        "comment_id": comment_id,
        "post_id": "post-1",
        "post_url": "https://x.com/Atletico/status/1",
        "text_original": texto,
        "author_hash": "abc123def4567890",
        "created_at": "2026-09-12T16:30:00Z",
        "like_count": 3,
        "is_reply": False,
        "lang": lang,
        "collected_at": "2026-09-12T18:00:00Z",
        "run_id": "run-1",
        "actor_id": "actor-1",
        "raw_ref": "raw/x/" + MATCH_ID + "/cache/raw.jsonl#1",
    }


def _corpus_e_funil():
    """Roda o caminho completo e devolve (corpus_rows, mentions, contadores)."""
    registros = [
        _registro("1", TEXTO_PRINCIPAL),                      # mantido (lang pt)
        _registro("1", TEXTO_PRINCIPAL),                      # duplicado → dedupe
        _registro("2", "🙏🏻🙏🏻"),                             # só emoji → D-19
        _registro("3", "que golazo muchachos", lang="es"),    # não-pt → D-16
        _registro("4", "o Arana cruzou muito hoje", lang=None),  # IG: mantido
    ]
    coletados = len(registros)
    unicos = dedupe_by_comment_id(registros)
    descartes = {"dedupe_comment_id": coletados - len(unicos)}

    corpus_rows = []
    lang_ausente = 0
    for registro in unicos:
        if not filters.has_usable_text(registro.get("text_original")):
            descartes["sem_texto_utilizavel"] = (
                descartes.get("sem_texto_utilizavel", 0) + 1
            )
            continue
        manteve, contador = filters.filter_lang_pt(registro)
        if registro.get("lang") is None:
            lang_ausente += 1  # D-16: sub-contagem de MANTIDOS (IG sem lang)
        if not manteve:
            descartes[contador] = descartes.get(contador, 0) + 1
            continue
        corpus_rows.append(
            record_to_corpus_row(registro, source="x", match_id=MATCH_ID)
        )

    aliases = load_aliases()
    matcher = build_alias_matcher(build_alias_index(aliases).keys())
    indice = build_alias_index(aliases)
    mentions = []
    com_mencao = 0
    for linha in corpus_rows:
        linhas = mentions_for_comment(linha, matcher, indice)
        if linhas:
            com_mencao += 1
        mentions.extend(linhas)

    contadores = funnel_counters(
        coletados=coletados,
        descartes=descartes,
        relevantes=len(corpus_rows),
        lang_ausente=lang_ausente,
        com_mencao=com_mencao,
        mencoes=len(mentions),
        mencoes_ambiguas=sum(1 for m in mentions if m["ambiguous"]),
        mencoes_nao_pontuaveis=sum(1 for m in mentions if m["nao_pontuavel"]),
    )
    return corpus_rows, mentions, contadores


class TestTracerEndToEnd:
    """O caminho inteiro num só teste de integração — a fatia vertical do tracer."""

    def test_espelho_para_funil_fechando(self):
        corpus_rows, mentions, contadores = _corpus_e_funil()

        # Corpus: 2 linhas (registro principal + Arana sem lang), 16 colunas
        assert len(corpus_rows) == 2
        for linha in corpus_rows:
            assert tuple(linha.keys()) == CORPUS_COLUMNS
            assert len(linha) == 16
            assert linha["match_id"] == MATCH_ID

        # text_norm: D-12 [LINK], D-13 cerilha sai, D-14 colapso 3+→2;
        # caixa/acento/emoji/caixa-alta intactos.
        principal = corpus_rows[0]
        assert principal["text_original"] == TEXTO_PRINCIPAL
        assert "[LINK]" in principal["text_norm"]
        assert "https" not in principal["text_norm"]
        assert "#forascarpa" not in principal["text_norm"]
        assert "forascarpa" in principal["text_norm"]
        assert "gooooool" not in principal["text_norm"]
        assert "gool" in principal["text_norm"]
        assert "Éverson" in principal["text_norm"]  # acento/caixa intocados
        assert "sumiu!!!" in principal["text_norm"]  # pontuação não colapsa
        assert "🙏🏻" in principal["text_norm"]  # emoji composto intacto

        # Menções: 1 comentário citando 2 jogadores → 2 linhas (D-24), spans
        # que recortados do text_original foldam para o apelido (D-25).
        assert len(mentions) == 3
        por_slug = {m["player_slug"]: m for m in mentions}
        assert set(por_slug) == {"ex-hulk", "everson", "ex-arana"}

        # D-23 (freeze 2026-09-17): Hulk saiu do clube — "@hulk" casa o perfil
        # ex-hulk do bloco nao_pontuavel (D-21): menção registrada, não pontua.
        ex_hulk = por_slug["ex-hulk"]
        assert ex_hulk["nao_pontuavel"] is True
        assert len(ex_hulk["spans"]) == 1
        for span in ex_hulk["spans"]:
            inicio, fim = span
            assert fold(TEXTO_PRINCIPAL[inicio:fim]) == "hulk"
        assert ex_hulk["text_original"] == TEXTO_PRINCIPAL  # D-25: comentário inteiro
        assert ex_hulk["text_norm"] == principal["text_norm"]
        assert ex_hulk["comment_id"] == "1"
        assert ex_hulk["mention_id"] == mention_id("1", "ex-hulk")

        everson = por_slug["everson"]
        assert everson["ambiguous"] is False
        assert everson["nao_pontuavel"] is False
        for span in everson["spans"]:
            inicio, fim = span
            assert fold(TEXTO_PRINCIPAL[inicio:fim]) == "everson"
        assert everson["matched_aliases"] == ["Éverson"]

        ex_arana = por_slug["ex-arana"]
        assert ex_arana["spans"] == [[2, 7]]  # "o Arana…" — offset no texto original
        assert ex_arana["comment_id"] == "4"
        assert ex_arana["nao_pontuavel"] is True  # D-21: ex-jogador (freeze D-23)

        # Funil: identidade coletados == relevantes + soma(descartes) (COLETA-05)
        assert contadores["coletados"] == 5
        assert contadores["descartes"] == {
            "dedupe_comment_id": 1,
            "near_dup_autor_texto": 0,
            "sem_texto_utilizavel": 1,
            "lang_nao_pt": 1,
            "spam_promocional": 0,
        }
        assert contadores["lang_ausente"] == 1  # MANTIDO (IG), fora da soma
        assert contadores["relevantes"] == 2
        assert contadores["coletados"] == (
            contadores["relevantes"] + sum(contadores["descartes"].values())
        )
        assert contadores["com_mencao"] == 2
        assert contadores["mencoes"] == 3
        # Pós-freeze D-23: a amostra do tracer cita 2 ex-jogadores (nao_pontuável)
        # e nenhum perfil ambiguous — a propagação do flag D-20 (ambiguous) é
        # pinada nas suítes com índice sintético (TestMencaoD24/test_mentions).
        assert contadores["mencoes_ambiguas"] == 0
        assert contadores["mencoes_nao_pontuaveis"] == 2
        assert contadores["pontuados"] is None  # populado na Phase 5

    def test_identidade_violada_levanta(self):
        """A identidade do funil é afirmada EM CÓDIGO — violação levanta ValueError."""
        with pytest.raises(ValueError, match="identidade do funil"):
            funnel_counters(coletados=5, descartes={"lang_nao_pt": 3}, relevantes=3)

    def test_contador_descarte_desconhecido_levanta(self):
        with pytest.raises(ValueError, match="desconhecido"):
            funnel_counters(coletados=2, descartes={"motivo_inventado": 1}, relevantes=1)


class TestFoldPreservaOffsets:
    """Invariante central do extrator: len(fold(t)) == len(t) (D-25)."""

    @pytest.mark.parametrize(
        "texto",
        [
            "Éverson",
            "ÀÈÌÒÙ á é í ó ú â ê ô ç ã õ",
            "🙏🏻 oração com modificador de tom de pele",
            "😅😂😂😂 #forascarpa https://x.com/a",
            "CHALAN hulk_10 guilherme  arana",
            "",
        ],
    )
    def test_len_preservado(self, texto):
        assert len(fold(texto)) == len(texto)

    def test_fold_acento_e_caixa(self):
        assert fold("Éverson") == "everson"
        assert fold("HULK") == "hulk"
        assert fold("çÇãÃ") == "ccaa"

    def test_span_recorta_texto_original_apos_ate_bordas(self):
        """Span medido no fold aponta o lugar EXATO em text_original."""
        texto = "o ÉVERSON defendeu, o hulk_10 não"
        matcher = build_alias_matcher(["Hulk", "Éverson"])
        spans = [(m.start(), m.end()) for m in matcher.finditer(fold(texto))]
        alvos = [fold(texto[i:j]) for i, j in spans]
        assert alvos == ["everson"]  # hulk_10 NÃO casa (fronteira (?<!\w)…(?!\w))


class TestNormalizeTextDecisoes:
    """D-12/D-13/D-14 pinadas — e o que text_norm NUNCA faz (D-15)."""

    def test_d12_url_vira_link(self):
        assert normalize_text("veja http://a.co/x agora") == "veja [LINK] agora"
        assert normalize_text("www.a.co/x") == "[LINK]"

    def test_d13_hashtag_perde_só_o_cerilha(self):
        assert normalize_text("#forascarpa") == "forascarpa"

    def test_d14_colapso_3_mais_para_2(self):
        # "3+ → 2" é a REGRA pinada (D-14 em 02-CONTEXT/RESEARCH/plano) e o regex
        # pinado r"(\w)\1{2,}" → r"\1\1". O exemplo "kkkkkkk → kkk" do plano
        # contradiz a própria regra (colapso para 2 nunca produz 3) — desvio
        # documentado no SUMMARY [Rule 1]; o comportamento pinado é "kk".
        assert normalize_text("gooooool") == "gool"
        assert normalize_text("kkkkkkk") == "kk"
        assert normalize_text("sumiuuuu") == "sumiuu"  # ênfase preservada

    def test_emoji_com_modificador_atravessa_inalterado(self):
        sequencia = "🙏🏻🙏🏻🙏🏻😅"
        assert normalize_text(sequencia) == sequencia

    def test_nao_aplica_lowercase_nem_substitui_giria(self):
        assert normalize_text("o Bagre foi CRAQUE") == "o Bagre foi CRAQUE"

    @pytest.mark.parametrize("vazio", [None, ""])
    def test_vazio_devolve_entrada_sem_crash(self, vazio):
        assert normalize_text(vazio) == vazio


class TestMencaoD24:
    """Unidade de menção: 1 linha por jogador×comentário com TODOS os spans."""

    def test_jogador_repetido_1_linha_2_spans(self):
        texto = "o Hulk hoje foi Hulk de verdade"
        linha = record_to_corpus_row(
            _registro("9", texto), source="x", match_id=MATCH_ID
        )
        matcher = build_alias_matcher(["Hulk"])
        mentions = mentions_for_comment(linha, matcher, {"hulk": {"slug": "hulk", "ambiguous": True, "nao_pontuavel": False}})
        assert len(mentions) == 1
        (mencao,) = mentions
        assert len(mencao["spans"]) == 2
        assert [texto[i:j] for i, j in mencao["spans"]] == ["Hulk", "Hulk"]
        assert mencao["matched_aliases"] == ["Hulk", "Hulk"]

    def test_mention_id_deterministico(self):
        a = mention_id("123", "hulk")
        b = mention_id("123", "hulk")
        assert a == b and len(a) == 16
        assert mention_id("123", "everson") != a

    def test_sem_texto_ou_sem_matcher_devolve_vazio(self):
        linha = record_to_corpus_row(
            _registro("10", None), source="x", match_id=MATCH_ID
        )
        assert mentions_for_comment(linha, build_alias_matcher(["hulk"]), {}) == []
        assert mentions_for_comment(linha, None, {}) == []


class TestFronteirasDePalavra:
    r"""Pinagem da decisão de fronteira (?<!\w)…(?!\w) — nunca \b cru nem substring."""

    def test_sublinhado_e_digito_bloqueiam_casamento(self):
        matcher = build_alias_matcher(["hulk"])
        assert matcher.search(fold("hulk_10")) is None
        assert matcher.search(fold("hulk10")) is None
        assert matcher.search(fold("10hulk")) is None
        assert matcher.search(fold("@hulk")) is not None  # @ não é palavra

    def test_substring_alheia_nao_casa(self):
        matcher = build_alias_matcher(["scarpa"])
        assert matcher.search(fold("forascarpa")) is None
        assert matcher.search(fold("escarpa")) is None

    def test_mais_longo_vence_na_posicao(self):
        """'guilherme arana' casa o alias completo — não engole span de outro."""
        indice = {
            "arana": {"slug": "arana", "ambiguous": True, "nao_pontuavel": False},
            "guilherme arana": {
                "slug": "arana",
                "ambiguous": True,
                "nao_pontuavel": False,
            },
        }
        matcher = build_alias_matcher(indice.keys())
        texto = "o guilherme arana cruzou"
        mentions = mentions_for_comment(
            record_to_corpus_row(_registro("11", texto), "x", MATCH_ID),
            matcher,
            indice,
        )
        assert len(mentions) == 1
        (mencao,) = mentions
        assert mencao["player_slug"] == "arana"
        assert mencao["spans"] == [[2, 17]]  # o alias COMPLETO, não só "arana"


class TestConfigsRascunhoValidam:
    """Os 3 YAML carregam via os loaders pydantic (insumo 02-02/02-04).

    aliases.yaml está CONGELADO desde o gate D-23 (2026-09-17); spam/slang
    seguem rascunhos até os planos 02-02/02-04 os revisarem.
    """

    def test_aliases_congelado_carrega(self):
        """O congelado carrega e carrega as decisões do dono registradas no D-23."""
        aliases = load_aliases()
        assert len(aliases.players) >= 20  # elenco 2026 completo (32 perfis)
        por_slug = {p.slug: p for p in aliases.players}
        # D-23: vitão = camisa 40 confirmado pelo dono; flag mantida pela
        # colisão de escrita com Vitor Hugo (decisão fina é da anotação, D-20).
        assert por_slug["vitao"].ambiguous is True
        assert por_slug["vitao"].aliases == ["Vitão", "Vitao"]
        # D-23: "Alan" = geralmente Alan Franco (colisão real com Alan Minda) e
        # a unicidade do apelido é respeitada — "Alan" só no alan-franco.
        assert por_slug["alan-franco"].ambiguous is True
        assert "Alan" in por_slug["alan-franco"].aliases
        assert "Alan" not in {
            a for p in aliases.players if p.slug != "alan-franco" for a in p.aliases
        }
        # A4: handles verificados 3/32 — whitelist D-22 não nasce vazia.
        assert por_slug["everson"].handles == ["@goleiroeverson"]
        assert por_slug["scarpa"].handles == ["@gustavoscarpa10"]
        assert por_slug["bernard"].handles == ["@bernard"]
        assert sum(1 for p in aliases.players if p.handles) == 3
        # D-23: Hulk/Deyverson/Arana saíram do clube — kind ex-jogador.
        por_entrada = {e.slug: e for e in aliases.nao_pontuavel}
        for ex in ("ex-hulk", "ex-deyverson", "ex-arana"):
            assert por_entrada[ex].kind == "ex-jogador"
        assert "Hulk" in por_entrada["ex-hulk"].aliases
        assert aliases.nao_pontuavel  # D-21: bloco presente
        assert any(e.kind == "idolo" for e in aliases.nao_pontuavel)

    def test_spam_e_slang_rascunho_carregam(self):
        spam = load_spam_config()
        assert spam.patterns and all(p.regex for p in spam.patterns)
        assert spam.allowlist == []  # entrada de exemplo está COMENTADA (D-17)
        slang = load_slang_lexicon()
        assert "bagre" in slang.slang and "kkk" in slang.slang

    def test_apelido_duplicado_entre_jogadores_erro_na_carga(self):
        """Sobreposição é ERRO DE CONFIGURAÇÃO na carga, nomeando os dois slugs."""
        dados = {
            "players": [
                {"slug": "a", "name": "A", "aliases": ["hulk"]},
                {"slug": "b", "name": "B", "aliases": ["HULK"]},  # fold colide
            ]
        }
        with pytest.raises(Exception) as exc:
            AliasesFile.model_validate(dados)
        mensagem = str(exc.value).lower()
        assert "hulk" in mensagem and "'a'" in mensagem and "'b'" in mensagem
