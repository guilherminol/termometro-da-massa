"""build_corpus: espelhos sanitizados → corpus_<match>_<source>.parquet (02-02).

As fixtures pinam as formas REAIS sondadas dos espelhos (1 por fonte — plano
02-02 Task 2): payload X com `author` já colapsado em {"author_hash"} pelo
passe R1 e `conversationId` carimbado; payload IG dedicado com `owner` em
author_hash, `postUrl`/`commentUrl` e respostas EMBUTIDAS na lista `replies`.
`author_hash` vem DIRETO do payload sanitizado — NUNCA re-hasheado.
"""

import json

import pandas as pd
import pytest

from termometro.aliases import SpamConfig, SpamPattern
from termometro.preprocess.pipeline import CORPUS_COLUMNS


# ==================== fixtures: formas reais sondadas ===========================


def _x_item(comment_id="2093800000000000001", text="que jogo galinha", lang="pt",
            author_hash="aaaa0000aaaa0000", conversation_id="2098878053413769631"):
    return {
        "id": comment_id,
        "text": text,
        "createdAt": "Sat Sep 12 21:07:15 +0000 2026",
        "likeCount": 2,
        "isReply": True,
        "conversationId": conversation_id,
        "lang": lang,
        "author": {"author_hash": author_hash},
    }


def _ig_reply(comment_id="1801111222233334444", text="resposta ao pai",
              author_hash="cccc0000cccc0000"):
    return {
        "id": comment_id,
        "text": text,
        "timestamp": "2026-09-12T21:30:00.000Z",
        "likesCount": 1,
        "mentions": [],
        "hashtags": [],
        "depth": 1,
        "parentCommentId": "18115065526977698",
        "replies": [],
        "commentUrl": f"https://www.instagram.com/p/abc123XYZ_/c/{comment_id}/",
        "postUrl": "https://www.instagram.com/p/abc123XYZ_/",
        "owner": {"author_hash": author_hash},
    }


def _ig_item(comment_id="18115065526977698", text="Vitão titular quarta em?",
             author_hash="bbbb0000bbbb0000", replies=None, with_urls=True):
    item = {
        "id": comment_id,
        "text": text,
        "timestamp": "2026-09-12T20:57:57.000Z",
        "likesCount": 203,
        "repliesCount": 0 if replies is None else len(replies),
        "mentions": [],
        "hashtags": [],
        "depth": 0,
        "parentCommentId": None,
        "replies": replies or [],
        "mediaId": "3984810892971966224",
        "owner": {"author_hash": author_hash},
    }
    if with_urls:
        item["commentUrl"] = f"https://www.instagram.com/p/abc123XYZ_/c/{comment_id}/"
        item["postUrl"] = "https://www.instagram.com/p/abc123XYZ_/"
    return item


def _ig_post_item():
    """Metadado do POST (type/caption/latestComments) — formato REAL sondado
    no espelho dc9bd8bdac2f: tem id PRÓPRIO mas não é comentário."""
    return {
        "id": "3984810892971966224",
        "type": "Image",
        "shortCode": "abc123XYZ_",
        "caption": "FIM DE JOGO! #VamoGalo",
        "url": "https://www.instagram.com/p/abc123XYZ_/",
    }


def _write_mirror(paths, source, match, cache, items, run_meta=None):
    d = paths.data_raw_sanitized / source / match / cache
    d.mkdir(parents=True, exist_ok=True)
    with (d / "raw-sanitized.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    if run_meta is not None:
        (d / "run_meta.json").write_text(
            json.dumps(run_meta, ensure_ascii=False), encoding="utf-8"
        )
    return d / "raw-sanitized.jsonl"


def _spam_cfg():
    return SpamConfig(
        patterns=[SpamPattern(name="siga_de_volta", regex=r"(?i)siga\s+de\s+volta")],
        allowlist=[],
    )


MATCH = "2026-09-12-brasileirao-fluminense-casa"


# ==================== mapeamento espelho → registro canônico ====================


class TestMapeamentoEspelho:
    def test_payload_x_vira_registro_canonico(self, paths):
        """Forma REAL sondada do espelho X: author_hash DIRETO do payload
        sanitizado (nunca re-hashear — o salt não entra no build), post_id =
        conversationId, campos sobreviventes mapeados 1:1."""
        from termometro.preprocess.build_corpus import mirror_item_to_record

        rec = mirror_item_to_record(
            _x_item(), MATCH, "x",
            {"post_url": "https://x.com/Atletico/status/2098878053413769631",
             "run_id": "run-1", "actor_id": "actor/1", "collected_at": "2026-09-15T20:23:07Z",
             "raw_ref": f"data/raw/x/{MATCH}/c1/raw.jsonl"},
        )
        assert rec["comment_id"] == "2093800000000000001"
        assert rec["text_original"] == "que jogo galinha"
        assert rec["author_hash"] == "aaaa0000aaaa0000"  # direto, sem re-hash
        assert rec["created_at"] == "Sat Sep 12 21:07:15 +0000 2026"
        assert rec["like_count"] == 2
        assert rec["is_reply"] is True
        assert rec["lang"] == "pt"
        assert rec["post_id"] == "2098878053413769631"
        assert rec["source"] == "x" and rec["match_id"] == MATCH

    def test_payload_ig_vira_registro_com_post_do_posturl(self, paths):
        from termometro.preprocess.build_corpus import mirror_item_to_record

        rec = mirror_item_to_record(
            _ig_item(), MATCH, "instagram",
            {"post_url": None, "run_id": "run-2", "actor_id": "actor/2",
             "collected_at": "2026-09-15T20:23:07Z", "raw_ref": "x"},
        )
        assert rec["post_id"] == "abc123XYZ_"  # shortcode derivado do postUrl
        assert rec["post_url"] == "https://www.instagram.com/p/abc123XYZ_/"
        assert rec["author_hash"] == "bbbb0000bbbb0000"
        assert rec["lang"] is None  # IG sem campo lang (D-16 → lang_ausente)
        assert rec["is_reply"] is False

    def test_resposta_ig_flatten_com_is_reply(self, paths):
        from termometro.preprocess.build_corpus import mirror_item_to_record

        rec = mirror_item_to_record(
            _ig_reply(), MATCH, "instagram",
            {"post_url": None, "run_id": "r", "actor_id": "a", "collected_at": None,
             "raw_ref": "x"},
        )
        assert rec["is_reply"] is True  # parentCommentId preenchido
        assert rec["comment_id"] == "1801111222233334444"

    def test_placeholder_x_sem_id_nao_e_comentario(self, paths):
        """Formato real sondado: actor devolve {"demo": true} / {"noResults":
        true} — sem id, não é comentário (assembly exclui com log)."""
        from termometro.preprocess.build_corpus import mirror_item_to_record

        assert mirror_item_to_record(
            {"demo": True}, MATCH, "x", {}
        ) is None
        assert mirror_item_to_record(
            {"noResults": True}, MATCH, "x", {}
        ) is None

    def test_metadado_post_ig_nao_e_comentario(self, paths):
        """Formato real sondado (dc9bd8bdac2f): item do POST tem id próprio mas
        não tem postUrl/commentUrl — não é comentário."""
        from termometro.preprocess.build_corpus import mirror_item_to_record

        assert mirror_item_to_record(
            _ig_post_item(), MATCH, "instagram", {}
        ) is None

    def test_respostas_embutidas_sao_achatadas(self, paths):
        """O mesmo achatamento do collect (extract_ig_replies): a conversa
        aninhada vira registro individual (passo do 01-04)."""
        from termometro.preprocess.build_corpus import read_mirror_records

        f = _write_mirror(paths, "instagram", MATCH, "c1",
                          [_ig_item(replies=[_ig_reply()])])
        recs, excluidos = read_mirror_records(f, "instagram", MATCH, {})
        assert len(recs) == 2
        assert {r["comment_id"] for r in recs} == {
            "18115065526977698", "1801111222233334444",
        }
        assert excluidos == 0

    def test_run_meta_alimenta_proveniencia(self, paths):
        """run_id/actor_id vêm do run_meta.json irmão; collected_at =
        fetched_at (o now do collect não sobrevive no espelho — a marca de
        busca do cache é a proveniência honesta disponível); raw_ref deriva do
        caminho do espelho (o raw gêmeo é reconstruível)."""
        from termometro.preprocess.build_corpus import build_pair_corpus

        f = _write_mirror(
            paths, "x", MATCH, "c1", [_x_item()],
            run_meta={"run_id": "run-9", "actor_id": "actor/9",
                      "fetched_at": "2026-09-15T20:23:07Z"},
        )
        build_pair_corpus("x", MATCH, [f], paths.data_interim, _spam_cfg())
        linha = pd.read_parquet(
            paths.data_interim / f"corpus_{MATCH}_x.parquet"
        ).iloc[0]
        assert linha["run_id"] == "run-9"
        assert linha["actor_id"] == "actor/9"
        assert linha["collected_at"] == "2026-09-15T20:23:07Z"
        assert linha["raw_ref"] == f"data/raw/x/{MATCH}/c1/raw.jsonl"


# ==================== assembly: não-comentário fora, dedupe dentro ==============


class TestAssembly:
    def test_placeholders_e_post_fora_e_dedupe_dentro(self, paths):
        """2 cache_keys do MESMO par: placeholders excluídos, duplicata entre
        cache_keys cai no dedupe (primeiro vence), coletados = distintos."""
        from termometro.preprocess.build_corpus import build_pair_corpus

        f1 = _write_mirror(paths, "x", MATCH, "c1",
                           [{"demo": True}] + [_x_item(comment_id="1", text="a")])
        f2 = _write_mirror(paths, "x", MATCH, "c2",
                           [{"noResults": True}] + [_x_item(comment_id="1", text="a"),
                                                    _x_item(comment_id="2", text="b")])
        resumo = build_pair_corpus("x", MATCH, [f2, f1], paths.data_interim, _spam_cfg())
        assert resumo["coletados"] == 2  # ids distintos {1, 2}

    def test_post_ig_excluido_conta_no_sem_texto(self, paths):
        """O metadado do post IG (com id real, sem texto) saiu na ASSEMBLY —
        nunca entra em coletados (o congelado nunca o teve)."""
        from termometro.preprocess.build_corpus import build_pair_corpus

        f = _write_mirror(paths, "instagram", MATCH, "c1",
                          [_ig_post_item(), _ig_item()])
        resumo = build_pair_corpus("instagram", MATCH, [f], paths.data_interim, _spam_cfg())
        assert resumo["coletados"] == 1
        assert resumo["relevantes"] == 1  # IG sem lang é mantido (lang_ausente=1)


# ==================== funil A8: primeiro filtro que casar leva o drop ============


class TestFunilA8:
    def test_ordem_pinada_um_descarte_por_registro(self, paths):
        """Registro que casaria em 2 filtros (near-dup E lang≠pt) conta em
        APENAS 1 descarte — dedupe → near-dup → sem-texto → lang → spam."""
        from termometro.preprocess.build_corpus import build_pair_corpus

        f = _write_mirror(paths, "x", MATCH, "c1", [
            _x_item(comment_id="1", text="primeiro", lang="pt"),
            _x_item(comment_id="2", text="primeiro", lang="es"),   # near-dup (antes do lang)
            _x_item(comment_id="3", text="🙏🏻🐔🙏🏻", lang="pt"),  # sem-texto (só emoji)
            _x_item(comment_id="4", text="hola amigo", lang="es"),  # lang_nao_pt
            _x_item(comment_id="5", text="siga de volta", lang="pt"),  # spam
        ])
        resumo = build_pair_corpus("x", MATCH, [f], paths.data_interim, _spam_cfg())
        d = resumo["descartes"]
        assert d["near_dup_autor_texto"] == 1
        assert d["sem_texto_utilizavel"] == 1
        assert d["lang_nao_pt"] == 1
        assert d["spam_siga_de_volta"] == 1
        assert d["dedupe_comment_id"] == 0  # assembly é upstream do funil
        assert resumo["coletados"] == 5
        assert resumo["relevantes"] == 1

    def test_lang_ausente_fora_dos_descartes(self, paths):
        """D-16: lang ausente (IG) MANTÉM o registro e conta em lang_ausente —
        sub-contagem de relevantes, FORA da soma de descartes."""
        from termometro.preprocess.build_corpus import build_pair_corpus

        f = _write_mirror(paths, "instagram", MATCH, "c1",
                          [_ig_item(), _ig_item(comment_id="2", text="outro")])
        resumo = build_pair_corpus("instagram", MATCH, [f], paths.data_interim, _spam_cfg())
        assert resumo["relevantes"] == 2
        assert resumo["lang_ausente"] == 2
        assert "lang_ausente" not in resumo["descartes"]
        assert resumo["coletados"] == resumo["relevantes"] + sum(resumo["descartes"].values())


# ==================== Parquet (16 colunas) + counters.json ======================


class TestParquetECounters:
    def _pair(self, paths):
        from termometro.preprocess.build_corpus import build_pair_corpus

        f = _write_mirror(paths, "x", MATCH, "c1", [
            _x_item(comment_id="1", text="Hulk gigante 🙏🏻 #VamoGalo"),
            _x_item(comment_id="2", text="segundo comentário"),
        ])
        return build_pair_corpus("x", MATCH, [f], paths.data_interim, _spam_cfg())

    def test_parquet_16_colunas_na_ordem_canonica(self, paths):
        self._pair(paths)
        pq = paths.data_interim / f"corpus_{MATCH}_x.parquet"
        assert pq.exists()
        df = pd.read_parquet(pq)
        assert list(df.columns) == list(CORPUS_COLUMNS)
        assert len(list(CORPUS_COLUMNS)) == 16  # 15 canônicas + text_norm
        linha = df.iloc[0]
        assert linha["text_original"] == "Hulk gigante 🙏🏻 #VamoGalo"  # emoji intacto
        assert linha["text_norm"] == "Hulk gigante 🙏🏻 VamoGalo"  # D-13: só o # sai

    def test_counters_json_com_identidade_fechando(self, paths):
        resumo = self._pair(paths)
        cj = paths.data_interim / f"corpus_{MATCH}_x.counters.json"
        assert cj.exists()
        counters = json.loads(cj.read_text(encoding="utf-8"))
        assert set(counters) == {
            "match_id", "source", "coletados", "relevantes", "descartes",
            "lang_ausente",
        }
        assert counters["coletados"] == counters["relevantes"] + sum(
            counters["descartes"].values()
        )
        assert counters == resumo["counters"]

    def test_identidade_violada_levanta(self, paths):
        """A identidade é AFIRMADA (ValueError, não assert sumido com -O)."""
        import termometro.preprocess.build_corpus as bc

        with pytest.raises(ValueError, match="identidade"):
            bc._afirma_identidade(10, 9, {"near_dup_autor_texto": 0})


# ==================== CLI termometro-preprocess ==================================


def _write_spam_yaml(paths):
    """spam.yaml mínimo no configs do tmp — o CLI exige o config validável
    (D-17) do paths injetado."""
    import yaml

    paths.configs.mkdir(parents=True, exist_ok=True)
    (paths.configs / "spam.yaml").write_text(
        yaml.safe_dump(
            {
                "patterns": [
                    {"name": "siga_de_volta", "regex": r"(?i)siga\s+de\s+volta"},
                ],
                "allowlist": [],
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )


class TestCliPreprocess:
    def test_help_documenta_as_tres_flags(self, paths, capsys):
        from termometro.cli import preprocess

        with pytest.raises(SystemExit) as e:
            preprocess(["--help"], paths=paths)
        assert e.value.code == 0
        saida = capsys.readouterr().out
        assert "--match" in saida and "--source" in saida and "--all" in saida

    def test_par_inexistente_exit_2_com_mensagem(self, paths, capsys):
        from termometro.cli import preprocess

        rc = preprocess(["--match", MATCH, "--source", "x"], paths=paths)
        assert rc == 2
        captura = capsys.readouterr()
        assert "ERRO" in (captura.err + captura.out)

    def test_all_constroi_os_pares_e_sai_zero(self, paths, capsys):
        from termometro.cli import preprocess

        _write_mirror(paths, "x", MATCH, "c1", [_x_item(comment_id="1")])
        _write_mirror(paths, "instagram", MATCH, "c2", [_ig_item()])
        _write_spam_yaml(paths)
        rc = preprocess(["--all"], paths=paths)
        assert rc == 0
        saida = capsys.readouterr().out
        assert "corpus" in saida and "coletados" in saida
        assert (paths.data_interim / f"corpus_{MATCH}_x.parquet").exists()
        assert (paths.data_interim / f"corpus_{MATCH}_instagram.parquet").exists()

    def test_match_sem_source_e_recusado(self, paths):
        from termometro.cli import preprocess

        with pytest.raises(SystemExit) as e:
            preprocess(["--match", MATCH], paths=paths)
        assert e.value.code == 2

    def test_identidade_violada_exit_1(self, paths, capsys, monkeypatch):
        """Quebra na identidade do funil → exit 1 (gate reprovado), não 2."""
        import termometro.preprocess.build_corpus as bc
        from termometro.cli import preprocess

        def _spam_mentindo(records, cfg):
            return records[:-1], {}  # descarta SEM contar (quebra a identidade)

        monkeypatch.setattr(bc, "filter_spam", _spam_mentindo)
        _write_mirror(paths, "x", MATCH, "c1",
                      [_x_item(comment_id="1"), _x_item(comment_id="2")])
        _write_spam_yaml(paths)
        rc = preprocess(["--all"], paths=paths)
        assert rc == 1
        assert "ERRO" in capsys.readouterr().err
