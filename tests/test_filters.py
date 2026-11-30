"""Filtros D-18 (near-dup autor+texto) e D-17 (spam com allowlist) — 02-02.

Complementam has_usable_text (D-19) e filter_lang_pt (D-16) já pinados no
tracer (02-01). Mesmo estilo `collect/dedupe.py`: funções puras, nenhum
descarte silencioso, contador nomeado por descarte.
"""

import pytest

from termometro.aliases import SpamConfig, SpamPattern
from termometro.preprocess.filters import (
    filter_near_duplicates,
    filter_spam,
)


def _rec(cid, author=None, text=None, **extra):
    return {"comment_id": cid, "author_hash": author, "text_original": text, **extra}


def _cfg(pairs, allowlist=()):
    return SpamConfig(
        patterns=[SpamPattern(name=n, regex=r) for n, r in pairs],
        allowlist=list(allowlist),
    )


# ==================== D-18: near-dup por autor + texto foldado ==================


class TestNearDuplicatesD18:
    def test_segundo_texto_identico_mesmo_autor_cai(self):
        """Mesma partida + mesmo author_hash + texto foldado idêntico → a 2ª+
        ocorrência é descartada; PRIMEIRO vence (D-18)."""
        recs = [
            _rec("1", "autor-a", "Vamooo GALO que jogo"),
            _rec("2", "autor-a", "vamooo galo que jogo"),
        ]
        out = filter_near_duplicates(recs, "m1")
        assert [r["comment_id"] for r in out] == ["1"]

    def test_fold_cobre_caixa_e_acento(self):
        """Texto foldado (caixa/acento-insensível) — a MESMA chave do extrator."""
        recs = [
            _rec("1", "a", "Éverson monstro"),
            _rec("2", "a", "éverson MONSTRO"),
        ]
        assert [r["comment_id"] for r in filter_near_duplicates(recs, "m1")] == ["1"]

    def test_mesmo_texto_autores_diferentes_nao_colapsam(self):
        recs = [
            _rec("1", "autor-a", "time sem vergonha"),
            _rec("2", "autor-b", "time sem vergonha"),
        ]
        assert len(filter_near_duplicates(recs, "m1")) == 2

    def test_sem_author_hash_nunca_colapsa(self):
        """Registros sem author_hash nunca colapsam (mesmo texto idêntico)."""
        recs = [_rec("1", None, "frase igual"), _rec("2", None, "frase igual")]
        assert len(filter_near_duplicates(recs, "m1")) == 2

    def test_sem_texto_nunca_colapsa(self):
        recs = [_rec("1", "a", None), _rec("2", "a", None)]
        assert len(filter_near_duplicates(recs, "m1")) == 2

    def test_ordem_preservada_com_intercalado(self):
        recs = [
            _rec("1", "a", "x"),
            _rec("2", "b", "y"),
            _rec("3", "a", "x"),  # duplicata do 1º
            _rec("4", "c", "z"),
            _rec("5", "b", "y"),  # duplicata do 2º
        ]
        out = filter_near_duplicates(recs, "m1")
        assert [r["comment_id"] for r in out] == ["1", "2", "4"]

    def test_puro_nao_muta_a_entrada(self):
        recs = [_rec("1", "a", "x"), _rec("2", "a", "x")]
        filtro = list(recs)
        filter_near_duplicates(recs, "m1")
        assert recs == filtro  # entrada intacta (raw é imutável por contrato)

    def test_alcance_dentro_da_partida(self):
        """A função é chamada POR PARTIDA (build_corpus constrói por par) — o
        match_id é o escopo auditável do contador near_dup_autor_texto."""
        recs = [_rec("1", "a", "x"), _rec("2", "a", "x")]
        out = filter_near_duplicates(recs, "m1")
        assert len(out) == 1


# ==================== D-17: spam por padrão com allowlist =======================


class TestSpamD17:
    CFG = _cfg(
        [
            ("sorteio_com_link", r"(?i)(sorteio|participem)[^\n]*(https?://|www\.)"),
            ("siga_de_volta", r"(?i)siga\s+(de\s+)?volta|follow\s+back"),
        ]
    )

    def test_padrao_sorteio_com_link_descarta_com_contador(self):
        recs = [_rec("1", "a", "PARTICIPEM do sorteio em https://promo.xyz")]
        kept, counters = filter_spam(recs, self.CFG)
        assert kept == []
        assert counters == {"spam_sorteio_com_link": 1}

    def test_siga_de_volta_descarta(self):
        recs = [_rec("1", "a", "me siga de volta que eu te sigo")]
        kept, counters = filter_spam(recs, self.CFG)
        assert kept == []
        assert counters == {"spam_siga_de_volta": 1}

    def test_texto_normal_passa_sem_contador(self):
        recs = [_rec("1", "a", "Hulk gigante hoje, que homem")]
        kept, counters = filter_spam(recs, self.CFG)
        assert kept == recs
        assert counters == {}

    def test_contador_por_padrao_acumula(self):
        recs = [
            _rec("1", "a", "sorteio em www.promo1.xyz"),
            _rec("2", "b", "sorteio em www.promo2.xyz"),
            _rec("3", "c", "siga de volta"),
        ]
        kept, counters = filter_spam(recs, self.CFG)
        assert kept == []  # os 3 casam padrões
        assert counters == {"spam_sorteio_com_link": 2, "spam_siga_de_volta": 1}

    def test_primeiro_padrao_que_casar_reivindica_o_descarte(self):
        """Registro que casa 2 padrões cai em EXATAMENTE 1 contador (nada é
        contado 2x — identidade do funil)."""
        cfg = _cfg(
            [
                ("padrao_a", r"(?i)sorteio"),
                ("padrao_b", r"(?i)https?://"),
            ]
        )
        kept, counters = filter_spam(
            [_rec("1", "a", "sorteio https://x.y")], cfg
        )
        assert kept == []
        assert list(counters) == ["spam_padrao_a"]
        assert sum(counters.values()) == 1

    def test_allowlist_vence_qualquer_padrao(self):
        """Salvaguarda do usuário (D-17): texto contendo hashtag/tOKEN da
        allowlist NUNCA é descartado — nem por padrão que casaria."""
        cfg = _cfg(
            [("sorteio_com_link", r"(?i)(sorteio|participem)[^\n]*(https?://|www\.)")],
            allowlist=["#VamoGalo"],
        )
        recs = [_rec("1", "a", "#VamoGalo participem do sorteio www.galo.xyz")]
        kept, counters = filter_spam(recs, cfg)
        assert kept == recs
        assert counters == {}

    def test_allowlist_sem_match_nao_protege(self):
        cfg = _cfg(
            [("siga_de_volta", r"(?i)siga\s+de\s+volta")], allowlist=["#VamoGalo"]
        )
        kept, counters = filter_spam([_rec("1", "a", "siga de volta")], cfg)
        assert kept == []
        assert counters == {"spam_siga_de_volta": 1}

    def test_registro_sem_texto_nunca_e_spam(self):
        recs = [_rec("1", "a", None)]
        kept, counters = filter_spam(recs, self.CFG)
        assert kept == recs
        assert counters == {}

    def test_puro_nao_muta_a_entrada(self):
        recs = [_rec("1", "a", "sorteio www.x.y"), _rec("2", "b", "normal")]
        filtro = [dict(r) for r in recs]
        filter_spam(recs, self.CFG)
        assert recs == filtro

    def test_config_real_do_repo_carrega_e_aplica(self):
        """O spam.yaml do repositório (D-17) aplica ponta a ponta: padrão
        promocional descartado, comentário da torcida preservado."""
        from termometro.aliases import load_spam_config

        cfg = load_spam_config()
        recs = [
            _rec("1", "a", "participe do sorteio em https://promo.xyz"),
            _rec("2", "b", "que jogo, galinho 🐔"),
        ]
        kept, counters = filter_spam(recs, cfg)
        assert [r["comment_id"] for r in kept] == ["2"]
        assert sum(counters.values()) == 1
        assert all(n.startswith("spam_") for n in counters)
