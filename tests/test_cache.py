"""COLETA-03: cache-first — hit ⇒ ZERO chamadas ao cliente; miss ⇒ raw + run_meta + ledger.

Suite inteira com cliente SIMULADO (FakeApifyClient) — nenhuma chamada de rede.
"""

import json

import pandas as pd
import pytest

from conftest import FakeApifyClient
from termometro.collect.cache import MissingCapError, cache_key, collect_post, read_run_meta
from termometro.collect.cost_ledger import LEDGER_KEYS
from termometro.collect.x_twitter import CANONICAL_COLUMNS, x_payload_to_canonical
from termometro.cli import merge_canonical_corpus, run_sanitized_mirror, write_canonical_parquet
from termometro.sanitize import author_hash

RUN_INPUT = {
    "searchTerms": ["conversation_id:1829000000000000000"],
    "tweetLanguage": "pt",
    "maxItems": 50,
}
ACTOR = "apidojo/tweet-scraper"


def _ledger_lines(paths):
    f = paths.logs_cost / "runs.jsonl"
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_run_input_sem_teto_e_recusado_antes_de_qualquer_chamada(fake_client, paths):
    """Pitfall 1 (default do actor é Infinity) / T-01-05: sem teto explícito, recusa."""
    with pytest.raises(MissingCapError):
        collect_post(
            fake_client, ACTOR, {"searchTerms": ["conversation_id:1"]},
            "m1", "x", paths.data_raw, ledger_path=paths.logs_cost / "runs.jsonl",
        )
    assert fake_client.call_count == 0  # recusa ANTES de qualquer chamada
    if paths.data_raw.exists():
        assert list(paths.data_raw.rglob("raw.jsonl")) == []


def test_cache_miss_grava_raw_run_meta_e_ledger(fake_client, paths, tweet_payload):
    out, _ = collect_post(
        fake_client, ACTOR, RUN_INPUT, "m1", "x", paths.data_raw,
        ledger_path=paths.logs_cost / "runs.jsonl",
    )
    assert fake_client.call_count == 1
    assert out.exists()
    itens = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert itens == [tweet_payload]  # raw 1:1 com o payload (write-once, utf-8)

    meta = json.loads((out.parent / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["run_id"] == "fake-run-001"
    assert meta["actor_id"] == ACTOR
    assert meta["input"] == RUN_INPUT
    assert meta["usage_total_usd"] == pytest.approx(0.0042)
    assert meta["fetched_at"].endswith("Z")

    linhas = _ledger_lines(paths)
    assert len(linhas) == 1
    linha = linhas[0]
    assert set(linha.keys()) == set(LEDGER_KEYS)
    assert linha["cache"] == "miss"
    assert linha["match_id"] == "m1"
    assert linha["source"] == "x"
    assert linha["n_items"] == 1
    assert linha["max_items"] == 50
    assert linha["usage_total_usd"] == pytest.approx(0.0042)


def test_cache_hit_nao_invoca_o_cliente_nenhuma_vez(fake_client, paths):
    primeiro, _ = collect_post(
        fake_client, ACTOR, RUN_INPUT, "m1", "x", paths.data_raw,
        ledger_path=paths.logs_cost / "runs.jsonl",
    )
    assert fake_client.call_count == 1
    segundo, _ = collect_post(
        fake_client, ACTOR, RUN_INPUT, "m1", "x", paths.data_raw,
        ledger_path=paths.logs_cost / "runs.jsonl",
    )
    # COLETA-03: re-execução lê do cache — ZERO novas chamadas ao cliente
    assert fake_client.call_count == 1
    assert segundo == primeiro
    assert segundo.exists()
    assert [l["cache"] for l in _ledger_lines(paths)] == ["miss", "hit"]


class _CrashMidIterationClient:
    """Cliente que falha no MEIO da iteração do dataset — reproduz o crash real
    registrado no x-spike.md (run 5LkThCe2tSrITlF0G) que motiva o CR-03: a
    conexão cai depois de alguns itens, não antes do download."""

    def __init__(self, items, run_payload):
        self._items = list(items)
        self._run_payload = run_payload
        self.call_count = 0

    def actor(self, actor_id):
        client = self

        class _Actor:
            def call(self, run_input):
                client.call_count += 1
                return dict(client._run_payload)

        return _Actor()

    def dataset(self, dataset_id):
        client = self

        class _Dataset:
            def iterate_items(self):
                yield client._items[0]
                raise RuntimeError("conexão interrompida no meio do download (CR-03)")

        return _Dataset()


def test_download_interrompido_nao_deixa_raw_parcial(paths, tweet_payload):
    """CR-03 / Gap 2 (missing a): crash no meio do download NUNCA deixa
    raw.jsonl no destino — gravação atômica (tmp + os.replace) com run_meta
    só DEPOIS do replace; a execução seguinte re-coleta do zero (o cache
    NÃO foi envenenado com dado parcial)."""
    client = _CrashMidIterationClient(
        items=[tweet_payload],
        run_payload={
            "id": "crash-run-001",
            "defaultDatasetId": "ds-crash",
            "usageTotalUsd": 0.0042,
        },
    )
    with pytest.raises(RuntimeError, match="interrompida"):
        collect_post(
            client, ACTOR, RUN_INPUT, "m1", "x", paths.data_raw,
            ledger_path=paths.logs_cost / "runs.jsonl",
        )

    run_dir = paths.data_raw / "x" / "m1" / cache_key(ACTOR, RUN_INPUT)
    assert not (run_dir / "raw.jsonl").exists()  # nenhum raw parcial no destino
    assert not (run_dir / "run_meta.json").exists()

    # execução seguinte, cliente saudável, MESMO run_input: re-coleta do zero
    saudavel = FakeApifyClient(items=[tweet_payload])
    out, status = collect_post(
        saudavel, ACTOR, RUN_INPUT, "m1", "x", paths.data_raw,
        ledger_path=paths.logs_cost / "runs.jsonl",
    )
    assert saudavel.call_count == 1  # cache não envenenado — re-coletou
    assert status == "miss"
    itens = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert itens == [tweet_payload]


class _RunSemDatasetClient:
    """Actor respondeu o run SEM defaultDatasetId/default_dataset_id — o
    download não tem de onde baixar (CR-03: cache.py:120 sem validação)."""

    def __init__(self):
        self.call_count = 0

    def actor(self, actor_id):
        client = self

        class _Actor:
            def call(self, run_input):
                client.call_count += 1
                return {"id": "run-sem-dataset", "usageTotalUsd": 0.0}

        return _Actor()

    def dataset(self, dataset_id):
        raise AssertionError(
            "client.dataset não deve ser chamado sem dataset_id válido"
        )


def test_run_sem_dataset_id_falha_antes_do_download(paths):
    """CR-03: dataset_id ausente/vazio falha com erro claro (citando run_id e
    actor_id) ANTES de qualquer gravação — nunca client.dataset(None) dentro
    do bloco de escrita; nenhum arquivo criado no run_dir."""
    client = _RunSemDatasetClient()
    with pytest.raises(RuntimeError) as exc_info:
        collect_post(
            client, ACTOR, RUN_INPUT, "m1", "x", paths.data_raw,
            ledger_path=paths.logs_cost / "runs.jsonl",
        )
    mensagem = str(exc_info.value)
    assert "run-sem-dataset" in mensagem  # cita o run_id
    assert "apidojo/tweet-scraper" in mensagem  # cita o actor_id

    run_dir = paths.data_raw / "x" / "m1" / cache_key(ACTOR, RUN_INPUT)
    assert not (run_dir / "raw.jsonl").exists()
    assert not (run_dir / "run_meta.json").exists()
    if run_dir.exists():
        assert list(run_dir.iterdir()) == []  # nenhum arquivo criado


def test_raw_orfao_sem_run_meta_e_descartado_e_recoletado(fake_client, paths, tweet_payload):
    """CR-03 / Gap 2 (missing b): raw.jsonl ÓRFÃO (sem run_meta.json irmão —
    era pré-fix) NUNCA é classificado como HIT — é removido e a coleta
    re-executa do zero; o ledger registra UMA linha (cache = miss, da
    re-coleta) e nenhuma linha para o estado órfão em si."""
    run_dir = paths.data_raw / "x" / "m1" / cache_key(ACTOR, RUN_INPUT)
    run_dir.mkdir(parents=True)
    orfao = run_dir / "raw.jsonl"
    orfao.write_text(
        json.dumps({"id": "linha-parcial-do-crash"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    out, status = collect_post(
        fake_client, ACTOR, RUN_INPUT, "m1", "x", paths.data_raw,
        ledger_path=paths.logs_cost / "runs.jsonl",
    )

    assert status == "miss"  # órfão é MISS, nunca HIT
    assert fake_client.call_count == 1  # re-coleta disparou
    assert out == run_dir / "raw.jsonl"
    itens = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert itens == [tweet_payload]  # conteúdo órfão descartado — raw 1:1 com o fixture
    assert (run_dir / "run_meta.json").exists()  # meta irmão agora existe
    linhas = _ledger_lines(paths)
    assert len(linhas) == 1  # nenhuma linha para o estado órfão em si
    assert linhas[0]["cache"] == "miss"


def test_cache_key_estavel_deterministico_e_por_actor():
    invertido = dict(reversed(list(RUN_INPUT.items())))
    k1 = cache_key(ACTOR, RUN_INPUT)
    assert k1 == cache_key(ACTOR, invertido)  # ordem das chaves não muda a chave
    assert len(k1) == 12
    assert cache_key("outro/actor", RUN_INPUT) != k1


def test_limit_per_source_conta_como_teto_e_vai_pro_ledger(fake_client, paths):
    """Teto explícito do actor IG DEDICADO (G-2): `limitPerSource` é o cap key
    do input-schema REAL — run_input com ele é aceito (recusado sem) e o
    ledger carrega o teto em `max_items` (auditoria T-01-05)."""
    run_input_ig = {"urls": ["https://www.instagram.com/p/abc/"], "limitPerSource": 22}
    out, _ = collect_post(
        fake_client, "supreme_coder/instagram-comments-scraper", run_input_ig,
        "m1", "instagram", paths.data_raw, ledger_path=paths.logs_cost / "runs.jsonl",
    )
    assert fake_client.call_count == 1
    linha = _ledger_lines(paths)[0]
    assert linha["max_items"] == 22

    with pytest.raises(MissingCapError):
        collect_post(
            fake_client, "supreme_coder/instagram-comments-scraper",
            {"urls": ["https://www.instagram.com/p/abc/"]},
            "m1", "instagram", paths.data_raw, ledger_path=paths.logs_cost / "runs.jsonl",
        )


def test_ledger_nunca_contem_o_valor_do_token(fake_client, paths, monkeypatch):
    """T-01-01: com o token presente no ambiente, nenhuma linha do ledger o contém."""
    monkeypatch.setenv("APIFY_TOKEN", "sk-secret-token-value")
    from termometro.config import Settings

    settings = Settings(_env_file=None)
    assert settings.apify_token == "sk-secret-token-value"

    collect_post(
        fake_client, ACTOR, RUN_INPUT, "m1", "x", paths.data_raw,
        ledger_path=paths.logs_cost / "runs.jsonl",
    )
    conteudo = (paths.logs_cost / "runs.jsonl").read_text(encoding="utf-8")
    assert "sk-secret-token-value" not in conteudo


def test_fluxo_integrado_coleta_adapter_parquet_sanitizado_ledger(
    fake_client, paths, tweet_payload, salt
):
    """O caminho inteiro do Walking Skeleton com paths em tmp_path:
    collect_post → adapter → Parquet canônico → espelho sanitizado → ledger."""
    out, _ = collect_post(
        fake_client, ACTOR, RUN_INPUT, "m1", "x", paths.data_raw,
        ledger_path=paths.logs_cost / "runs.jsonl",
    )
    meta = read_run_meta(out)
    assert meta["run_id"] == "fake-run-001"

    itens = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    ctx = {
        "source": "x",
        "post_id": "1829000000000000000",
        "post_url": "https://x.com/Atletico/status/1829000000000000000",
        "run_id": meta["run_id"],
        "actor_id": ACTOR,
        "raw_ref": out.relative_to(paths.root).as_posix(),
        "salt": salt,
    }
    records = [x_payload_to_canonical(item, "m1", ctx) for item in itens]

    parquet = write_canonical_parquet(
        records, paths.data_interim / "comments_m1_x.parquet"
    )
    assert parquet.exists()
    df = pd.read_parquet(parquet)
    assert list(df.columns) == list(CANONICAL_COLUMNS)  # exatamente as 15 pinadas
    assert "author_platform_id" not in df.columns  # D-10: handle nunca no canônico
    assert df.iloc[0]["match_id"] == "m1"
    assert df.iloc[0]["author_hash"] == author_hash("x", "999888777", salt)

    espelho = run_sanitized_mirror(
        out, "x", "m1", salt, paths.data_raw_sanitized
    )
    assert espelho.exists()
    conteudo = espelho.read_text(encoding="utf-8")
    assert "@scarpaoficial" not in conteudo  # nenhum handle sobrevive no sanitizado
    assert "@galo_doido" not in conteudo
    assert "galo_fan_10" not in conteudo  # username do autor é trocado pelo hash
    assert author_hash("x", "999888777", salt) in conteudo
    assert (espelho.parent / "run_meta.json").exists()  # run_meta copiado (rastreável)

    # exatamente UMA linha de ledger para o run (nenhuma escrita extra no fluxo)
    linhas = _ledger_lines(paths)
    assert len(linhas) == 1 and linhas[0]["cache"] == "miss"


class _RunResource:
    """Imita o objeto pydantic Run devolvido pelo apify-client 3.x REAL (spike
    01-02, A2 confirmada): model_dump() em snake_case, sem método .get()."""

    def __init__(self, payload):
        self._payload = payload

    def model_dump(self):
        return dict(self._payload)


class PydanticRunClient:
    """Mesma interface do FakeApifyClient, mas .call() devolve objeto-recursos
    em vez de dict — trava o comportamento do wrapper com o cliente real."""

    def __init__(self, items, run_payload):
        self._items = list(items)
        self._run_payload = run_payload
        self.call_count = 0

    def actor(self, actor_id):
        client = self

        class _Actor:
            def call(self, run_input):
                client.call_count += 1
                return _RunResource(client._run_payload)

        return _Actor()

    def dataset(self, dataset_id):
        client = self

        class _Dataset:
            def iterate_items(self):
                return iter(list(client._items))

        return _Dataset()


def test_collect_post_aceita_objeto_run_do_cliente_real(fake_client, paths, tweet_payload):
    """Bug exposto no 1º run real do spike 01-02: o apify-client 3.x devolve
    pydantic Run (snake_case, sem .get()) — o wrapper normaliza antes de ler
    id/usage/dataset; cliente simulado (dict) continua funcionando."""
    run_payload = {
        "id": "real-run-9F9",
        "default_dataset_id": "ds-1",
        "usage_total_usd": 0.0079,
        "usage_usd": {"actorComputeUnits": 0.0009},
        "usage": {},
    }
    client = PydanticRunClient(items=[tweet_payload], run_payload=run_payload)
    out, _ = collect_post(
        client, ACTOR, RUN_INPUT, "m1", "x", paths.data_raw,
        ledger_path=paths.logs_cost / "runs.jsonl",
    )
    assert client.call_count == 1
    meta = json.loads((out.parent / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["run_id"] == "real-run-9F9"
    assert meta["usage_total_usd"] == pytest.approx(0.0079)
    assert meta["usage_usd"] == {"actorComputeUnits": 0.0009}

    linha = _ledger_lines(paths)[0]
    assert linha["run_id"] == "real-run-9F9"
    assert linha["usage_total_usd"] == pytest.approx(0.0079)
    assert linha["cache"] == "miss"


def test_espelho_sanitizado_mascara_handles_aninhados_de_payload_real(paths, salt):
    """Regressão do espelho D-11 sobre payload REAL (leaks provados no spike
    01-02, run ggYLjMNeclVPnDxfZ): o handle do comentarista sobrevivia em
    qualquer profundidade — extendedEntities.media[].expanded_url,
    inReplyToUsername, entities.user_mentions.{screen_name,name} e
    reply_to_user_results.result.core.screen_name. O handle do CLUBE (@Atletico,
    D-01a) é o único mantido — sujeito da pesquisa (D-01/D-03)."""
    raw_dir = paths.data_raw / "x" / "m1" / "abc123def456"
    raw_dir.mkdir(parents=True)
    payload = {
        "id": "2099140706866438607",
        "text": "olha o @scarpaoficial aí",
        "author": {"id": "999888777", "userName": "galo_fan_10"},
        "url": "https://x.com/galo_fan_10/status/2099140706866438607",
        "twitterUrl": "https://x.com/galo_fan_10/status/2099140706866438607",
        "inReplyToUsername": "colega_galo",
        "entities": {
            "user_mentions": [
                {"name": "colega_galo", "screen_name": "colega_galo", "id": "555"},
            ]
        },
        "reply_to_user_results": {
            "result": {"core": {"screen_name": "colega_galo", "id": "555"}}
        },
        "extendedEntities": {
            "media": [
                {
                    "type": "photo",
                    "expanded_url": "https://x.com/galo_fan_10/status/2099140706866438607/photo/1",
                }
            ]
        },
        # clube citado no texto estruturado: o ÚNICO handle que pode sobreviver
        "quoted_tweet": {
            "url": "https://x.com/Atletico/status/2098878053413769631",
            "author": {"userName": "Atletico", "id": "90676816"},
        },
    }
    raw_file = raw_dir / "raw.jsonl"
    raw_file.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")

    espelho = run_sanitized_mirror(raw_file, "x", "m1", salt, paths.data_raw_sanitized)
    conteudo = espelho.read_text(encoding="utf-8")

    for handle in ("galo_fan_10", "colega_galo", "@scarpaoficial"):
        assert handle not in conteudo  # nenhum handle de terceiros sobrevive
    assert "x.com/anon/status" in conteudo  # URLs com handle viram anon
    # contrato mais forte (01-06/CR-02): a menção COM id colapsa por inteiro em
    # author_hash — nada de screen_name sobrevivendo com valor mascarado
    assert author_hash("x", "555", salt) in conteudo
    assert '"screen_name"' not in conteudo
    assert "Atletico" in conteudo  # handle do clube é mantido (D-01a/D-03)
    assert author_hash("x", "999888777", salt) in conteudo  # autor segue pseudônimo


def test_espelho_sanitizado_mascara_bio_e_display_url_de_terceiros(paths, salt):
    """Regressão da ESCALA 01-04 (varredura pós-run de ~1.4k itens, T-01-02):
    formas de payload que os spikes não continham vazavam identidade de
    terceiros no espelho D-11 — (a) bios de perfil em qualquer profundidade
    (profile_bio.description de autor de tweet CITADO e de source_user de
    mídia) carregam @handles vivos em texto livre; (b) display_url embute o
    handle na URL de exibição ('x.com/<handle>/…')."""
    raw_dir = paths.data_raw / "x" / "m1" / "probe01d04aa"
    raw_dir.mkdir(parents=True)
    payload = {
        "id": "2099000000000000001",
        "text": "comentário normal",
        "author": {"id": "111222333", "userName": "torcedor_x"},
        "entities": {
            "urls": [
                {
                    # display_url da citação embute o handle do autor citado
                    "display_url": "x.com/PelotaIQStats/…",
                    "expanded_url": "https://x.com/PelotaIQStats/status/1",
                }
            ]
        },
        "quoted_tweet": {
            "author": {
                "userName": "clube_rival",
                "profile_bio": {
                    "description": "conta oficial do rival | @patrocinador",
                },
            }
        },
        "extendedEntities": {
            "media": [
                {
                    "additional_media_info": {
                        "source_user": {
                            "user_results": {
                                "result": {
                                    "core": {"screen_name": "setorista_do_galo"},
                                    "legacy": {
                                        "profile_bio": {
                                            "description": (
                                                "Repórter do @clube no @canal, "
                                                "há anos no @em_outro"
                                            )
                                        },
                                        "entities": {
                                            "url": {
                                                "urls": [
                                                    {
                                                        "display_url": (
                                                            "youtube.com/setorista_do_galo"
                                                        )
                                                    }
                                                ]
                                            }
                                        },
                                    },
                                }
                            }
                        }
                    }
                }
            ]
        },
    }
    raw_file = raw_dir / "raw.jsonl"
    raw_file.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")

    espelho = run_sanitized_mirror(raw_file, "x", "m1", salt, paths.data_raw_sanitized)
    conteudo = espelho.read_text(encoding="utf-8")

    # nenhum handle de terceiros sobrevive — nem em bio, nem em display_url
    for fragmento in (
        "PelotaIQStats",
        "clube_rival",
        "@patrocinador",
        "setorista_do_galo",
        "@em_outro",
        "@canal",
        "@clube",
    ):
        assert fragmento not in conteudo
    assert "x.com/anon/" in conteudo  # display_url com handle → anon
    assert "youtube.com/anon" in conteudo  # display_url de bio com handle → anon
    assert "@_anon" in conteudo  # bios passaram pela máscara de texto
    assert author_hash("x", "111222333", salt) in conteudo


def test_espelho_sanitizado_mascara_identidade_ig(paths, salt):
    """Regressão do piloto IG (D-08, T-01-02): payloads do actor
    apify/instagram-scraper carregam a identidade do comentarista em
    ownerUsername/ownerProfilePicUrl no TOPO do item, no OBJETO owner
    (username/profile_pic_url/full_name — formato REAL capturado no run
    EZLLtrloGsGYZUrqS) e replicam a conversa dentro da lista replies.
    O espelho D-11 tem que trocar essa identidade pelo author_hash por
    PLATAFORMA (D-10), como faz com o author object do X — handles/nomes/
    avatares nunca versionados."""
    raw_dir = paths.data_raw / "instagram" / "m1" / "ig456"
    raw_dir.mkdir(parents=True)

    def _comentario(comment_id, owner_id, username, nome):
        return {
            "id": comment_id,
            "text": "@Atletico comentário real de torcedor",
            "timestamp": "2026-09-12T21:07:15.000Z",
            "likesCount": 1,
            "repliesCount": 0,
            "replies": None,
            "owner": {
                "username": username,
                "profile_pic_url": f"https://cdn.exemplo/{username}/foto.jpg",
                "is_verified": False,
                "id": owner_id,
                "full_name": nome,
            },
            "ownerUsername": username,
            "ownerProfilePicUrl": f"https://cdn.exemplo/{username}/foto.jpg",
            "metaData": {"id": "DdM5GUMs38Q"},
            "commentUrl": f"https://www.instagram.com/p/DdM5GUMs38Q/c/{comment_id}/",
            "postUrl": "https://www.instagram.com/p/DdM5GUMs38Q/",
        }

    payload = _comentario("1829000000000000001", "999888777", "galo_fan_10", "Fã Anônimo")
    payload["replies"] = [
        _comentario("1801111222233334444", "555444333", "outro_fa_22", "Outro Fã")
    ]
    # variante legada (outros actors/versões com addParentData): objeto pai
    payload["parentComment"] = {
        "id": "1801111222233334445",
        "text": "comentário pai do thread",
        "ownerId": "222333444",
        "ownerUsername": "terceiro_fa_33",
        "fullName": "Terceiro Fã",
    }
    raw_file = raw_dir / "raw.jsonl"
    raw_file.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")

    espelho = run_sanitized_mirror(
        raw_file, "instagram", "m1", salt, paths.data_raw_sanitized
    )
    conteudo = espelho.read_text(encoding="utf-8")

    # NENHUMA identidade de comentarista sobrevive — nem handle, nem nome de
    # exibição, nem avatar (URL do perfil pode embutir id), nem a chave que
    # as carrega (chave ou valor vazando = fail)
    for vazamento in (
        "galo_fan_10", "outro_fa_22", "terceiro_fa_33",
        "Fã Anônimo", "Outro Fã", "Terceiro Fã",
        "ownerUsername", "ownerId", "fullName", "full_name",
        "profilePicUrl", "profile_pic_url", "cdn.exemplo",
        "username",
    ):
        assert vazamento not in conteudo, f"vazou identidade IG: {vazamento}"
    # identidade trocada por author_hash POR PLATAFORMA (D-10) — incluindo o
    # autor da reply aninhada e do parentComment legado
    assert author_hash("instagram", "999888777", salt) in conteudo
    assert author_hash("instagram", "555444333", salt) in conteudo
    assert author_hash("instagram", "222333444", salt) in conteudo


def test_espelho_sanitizado_mascara_identidade_ig_dedicado(paths, salt):
    """Regressão do mini-spike G-2 (run sdTub6wgkxVaRQhtK, actor dedicado
    supreme_coder, 2026-09-15): o formato REAL do dedicado trouxe respostas
    EMBUTIDAS na lista `replies` com (a) @handles no TEXTO da resposta e
    (b) `mentions` como lista de STRINGS — dois vetores que o espelho da
    época do piloto não cobria (sanitização de texto só no topo; máscara
    genérica só por CHAVE de identidade). Varredura pós-run provou 11
    usernames sobrevivendo no espelho versionado — T-01-02 exige 0."""
    raw_dir = paths.data_raw / "instagram" / "m1" / "ded456"
    raw_dir.mkdir(parents=True)
    reply = {
        "id": "1801111222233334444",
        "text": "@alvinegrocitou Cuello, Vitão e mais 9",
        "timestamp": "2026-09-12T21:30:00.000Z",
        "likesCount": 2,
        "repliesCount": 0,
        "mentions": ["alvinegrocitou"],
        "hashtags": [],
        "depth": 1,
        "parentCommentId": "18115065526977698",
        "replies": [],
        "mediaId": "3984810892971966224",
        "commentUrl": "https://www.instagram.com/p/DdM5GUMs38Q/c/1801111222233334444/",
        "postUrl": "https://www.instagram.com/p/DdM5GUMs38Q/",
        "inputUrl": "https://www.instagram.com/p/DdM5GUMs38Q/",
        "ownerId": "555444333",
        "ownerUsername": "artr_000",
        "owner": {
            "id": "555444333",
            "username": "artr_000",
            "fullName": "Arte Rolê",
            "isVerified": False,
            "isPrivate": True,
            "profilePicUrl": "https://cdn.exemplo/artr_000/foto.jpg",
        },
    }
    payload = {
        "id": "18115065526977698",
        "text": "@Atletico comentário real de torcedor",
        "timestamp": "2026-09-12T20:57:57.000Z",
        "likesCount": 203,
        "repliesCount": 1,
        "mentions": [],
        "hashtags": [],
        "depth": 0,
        "parentCommentId": None,
        "replies": [reply],
        "mediaId": "3984810892971966224",
        "commentUrl": "https://www.instagram.com/p/DdM5GUMs38Q/c/18115065526977698/",
        "postUrl": "https://www.instagram.com/p/DdM5GUMs38Q/",
        "inputUrl": "https://www.instagram.com/p/DdM5GUMs38Q/",
        "ownerId": "999888777",
        "ownerUsername": "kayckpedro10",
        "owner": {
            "id": "999888777",
            "username": "kayckpedro10",
            "fullName": "Kayck Pedro",
            "isVerified": False,
            "isPrivate": True,
            "profilePicUrl": "https://cdn.exemplo/kayckpedro10/foto.jpg",
        },
    }
    raw_file = raw_dir / "raw.jsonl"
    raw_file.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")

    espelho = run_sanitized_mirror(
        raw_file, "instagram", "m1", salt, paths.data_raw_sanitized
    )
    conteudo = espelho.read_text(encoding="utf-8")

    # NENHUM handle/nome sobrevive — nem do autor do comentário, nem do autor
    # da reply, nem dos handles CITADOS no texto e na lista mentions
    for vazamento in (
        "kayckpedro10", "artr_000", "alvinegrocitou",
        "Kayck Pedro", "Arte Rolê", "cdn.exemplo",
        "ownerId", "ownerUsername", "fullName", "username", "profilePicUrl",
    ):
        assert vazamento not in conteudo, f"vazou identidade IG dedicado: {vazamento}"
    # handle citado no TEXTO da reply → @_anon (em QUALQUER profundidade)
    assert "@_anon Cuello" in conteudo
    # lista `mentions` (strings) → anon
    assert '"mentions"' in conteudo and "alvinegrocitou" not in conteudo
    # identidade → author_hash POR PLATAFORMA nos dois níveis
    assert author_hash("instagram", "999888777", salt) in conteudo
    assert author_hash("instagram", "555444333", salt) in conteudo


def test_merge_corpus_canonico_mantem_runs_anteriores_na_recoleta(
    fake_client, paths, tweet_payload, salt
):
    """Regressão do mini-spike G-2 (2026-09-15): re-executar a coleta da MESMA
    partida+fonte com outro actor/run_input (nova cache key) sobrescrevia o
    Parquet canônico só com os registros novos — o corpus da partida PERDIA os
    comentários dos runs anteriores (o audit trail do matches.yaml já acumula;
    o corpus tem que acumular junto). Primeira ocorrência vence: registros já
    congelados prevalecem sobre os novos (dedupe por comment_id)."""
    parquet = paths.data_interim / "comments_m1_x.parquet"

    # 1ª coleta: corpus congelado com 1 comentário (id 1829000000000000001)
    out, _ = collect_post(
        fake_client, ACTOR, RUN_INPUT, "m1", "x", paths.data_raw,
        ledger_path=paths.logs_cost / "runs.jsonl",
    )
    itens = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    ctx = {
        "source": "x", "post_id": "1829000000000000000",
        "post_url": "https://x.com/Atletico/status/1829000000000000000",
        "run_id": "run-1", "actor_id": ACTOR,
        "raw_ref": "data/raw/x/m1/run-1/raw.jsonl", "salt": salt,
    }
    records_1 = [x_payload_to_canonical(i, "m1", ctx) for i in itens]
    write_canonical_parquet(records_1, parquet)

    # 2ª coleta (outro run): 1 comentário NOVO (id ...002) + o MESMO ...001 de volta
    novo = dict(tweet_payload, id="1829000000000000002")
    client_2 = FakeApifyClient(items=[tweet_payload, novo], run_id="run-2")
    out2, _ = collect_post(
        client_2, "outro/actor", RUN_INPUT, "m1", "x", paths.data_raw,
        ledger_path=paths.logs_cost / "runs.jsonl",
    )
    itens2 = [json.loads(l) for l in out2.read_text(encoding="utf-8").splitlines() if l.strip()]
    ctx2 = dict(ctx, run_id="run-2", actor_id="outro/actor")
    records_2 = [x_payload_to_canonical(i, "m1", ctx2) for i in itens2]

    merged = merge_canonical_corpus(records_2, parquet)
    ids = [r["comment_id"] for r in merged]
    # ...001 (do run anterior) NÃO é perdido; ...002 (novo) entra; sem duplicata
    assert ids.count("1829000000000000001") == 1
    assert ids.count("1829000000000000002") == 1
    # primeira ocorrência vence: o registro congelado do run-1 prevalece
    reg_1 = next(r for r in merged if r["comment_id"] == "1829000000000000001")
    assert reg_1["run_id"] == "run-1"

    # Parquet inexistente: merge é o próprio corpus novo dedupicado
    merged_fresh = merge_canonical_corpus(records_2, paths.data_interim / "novo.parquet")
    assert [r["comment_id"] for r in merged_fresh] == [
        "1829000000000000001", "1829000000000000002",
    ]


def test_collect_registra_proveniencia_real_do_cache_no_audit_trail(
    paths, fake_client, salt, monkeypatch
):
    """WR-01: o bloco `collection:` do matches.yaml registra o valor REAL de
    hit/miss devolvido por collect_post — nunca mais um literal fixado.
    1ª execução = miss (cached false); 2ª (mesmo run_input) = hit (cached
    true), coerente com o ledger (uma linha miss + uma linha hit)."""
    import yaml

    from termometro import cli
    from termometro.config import Settings, load_matches

    # mesmo padrão de test_ledger_nunca_contem_o_valor_do_token: segredo via
    # ambiente + Settings sem .env (get_settings injetado — singleton do módulo)
    monkeypatch.setenv("AUTHOR_HASH_SALT", salt)
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))

    paths.configs.mkdir(parents=True)
    partida = {
        "match_id": "m1",
        "date": "2026-09-12",
        "opponent": "Fluminense",
        "venue": "casa",
        "result": "V",
        "competition": "Brasileirão",
        "fixture_id": None,
        "kickoff_local": "2026-09-12T16:00:00-03:00",
        "collection_window": {
            "start": "2026-09-12T14:00:00-03:00",
            "end": "2026-09-13T14:00:00-03:00",
        },
        "posts": {
            "x": [
                {
                    "url": "https://x.com/Atletico/status/1829000000000000000",
                    "kind": "pos_jogo",
                }
            ],
            "instagram": [],
        },
        "limits": {"max_items_total": 50},
    }
    (paths.configs / "matches.yaml").write_text(
        yaml.safe_dump({"matches": [partida]}, allow_unicode=True), encoding="utf-8"
    )

    def _entrada_cached():
        dados = yaml.safe_load(
            (paths.configs / "matches.yaml").read_text(encoding="utf-8")
        )
        return dados["matches"][0]["collection"]["x"][0]["cached"]

    argv = ["--match", "m1", "--source", "x"]
    matches_file = load_matches(paths.configs / "matches.yaml")

    assert cli.collect(argv, client=fake_client, paths=paths, matches_file=matches_file) == 0
    assert _entrada_cached() is False  # 1ª execução: miss REAL

    assert cli.collect(argv, client=fake_client, paths=paths, matches_file=matches_file) == 0
    assert _entrada_cached() is True  # 2ª execução (mesmo run_input): hit REAL

    # proveniência coerente com o ledger de custo (fonte da verdade)
    assert [l["cache"] for l in _ledger_lines(paths)] == ["miss", "hit"]
    assert fake_client.call_count == 1  # a 2ª passada veio do cache (COLETA-03)


def test_espelho_sanitizado_colapsa_autores_aninhados_x(paths, salt):
    """Gap 1 / CR-02 (01-06): estruturas REAIS vazantes dos espelhos
    contaminados (valores sintéticos) — quoted_tweet.author com id+nome+imagens
    (evidência Cruzeiro 0b49118e32a1), user_mentions com id_str+name (Santos
    862f0c9e9c7f), card com user_value/user_refs_results/card_platform,
    reply_to_user_results com rest_id, source_user de mídia, note_tweet e
    quoted_tweet com @handle no texto. O espelho tem que colapsar TODO autor
    aninhado em author_hash (D-10), remover ids estruturais (id_str/rest_id),
    mascarar nomes de terceiros e remover URLs de imagem em QUALQUER
    profundidade — o sanizador da época só tratava o author do TOPO."""
    raw_dir = paths.data_raw / "x" / "m1" / "cr02x0000001"
    raw_dir.mkdir(parents=True)
    citado_id = "1887529574919000000"
    mencao_id = "1139628718979000000"
    reply_id = "555000111222000"
    fonte_id = "777000111000"
    payload = {
        "id": "2099140706866438610",
        "text": "citando @fa_qualquer aqui",
        "author": {"id": "999888777", "userName": "galo_fan_10", "name": "Fã Teste"},
        "quoted_tweet": {
            "id": "2098878053413769699",
            "text": "post citado do @fa_citado",
            "author": {
                "id": citado_id,
                "userName": "imprensa_x",
                "name": "Imprensa X",
                "profilePicture": f"https://pbs.twimg.com/profile_images/{citado_id}/img.jpg",
                "coverPicture": f"https://pbs.twimg.com/profile_banners/{citado_id}/capa",
            },
        },
        "entities": {
            "user_mentions": [
                {
                    "id_str": mencao_id,
                    "name": "Lucas Terceiro",
                    "screen_name": "lucas_terceiro",
                    "indices": [3, 10],
                },
            ],
        },
        "card": {
            "id": "9000000000000001",
            "name": "summary",
            "binding_values": [
                {
                    "key": "tweet",
                    "value": {
                        "user_value": {
                            "id_str": "2223334445550000",
                            "screen_name": "autor_card",
                        }
                    },
                },
            ],
            "user_refs_results": {
                "rest_id": "3334445556660000",
                "result": {"core": {"screen_name": "ref_card", "id": "3334445556660000"}},
            },
            "card_platform": {
                "platform": {"audience": {"name": "Torcedor"}, "device": {"name": "web"}}
            },
        },
        "reply_to_user_results": {
            "rest_id": reply_id,
            "result": {
                "__typename": "User",
                "core": {"screen_name": "responder_fa", "id": reply_id},
            },
        },
        "extendedEntities": {
            "media": [
                {
                    "id_str": "1500000000000001",
                    "type": "photo",
                    "additional_media_info": {
                        "source_user": {
                            "user_results": {
                                "rest_id": fonte_id,
                                "result": {
                                    # estruturas REAIS do Cruzeiro 0b49118e32a1
                                    # (regeneração 01-06): banner container com
                                    # id embutido na URL + user_id_str legado
                                    "banner": {
                                        "image_url": (
                                            "https://pbs.twimg.com/profile_banners/"
                                            f"{fonte_id}/1787340381"
                                        )
                                    },
                                    "core": {
                                        "name": "Fonte Midia",
                                        "screen_name": "fonte_midia",
                                        "id": fonte_id,
                                    },
                                    "legacy": {"user_id_str": fonte_id},
                                },
                            }
                        }
                    },
                }
            ]
        },
        "note_tweet": {
            "note_tweet_results": {"result": {"text": "resposta longa citando @fa_nota"}}
        },
    }
    raw_file = raw_dir / "raw.jsonl"
    raw_file.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")

    espelho = run_sanitized_mirror(raw_file, "x", "m1", salt, paths.data_raw_sanitized)
    conteudo = espelho.read_text(encoding="utf-8")

    # todo autor aninhado virou o author_hash esperado (D-10) — e o id cru não
    # sobrevive em lugar algum (nem dentro de URL de imagem)
    for pid in (
        "999888777", citado_id, mencao_id,
        "2223334445550000", "3334445556660000", reply_id, fonte_id,
    ):
        assert author_hash("x", pid, salt) in conteudo, f"sem hash do autor {pid}"
        assert pid not in conteudo, f"id de autor sobreviveu: {pid}"
    # nenhum id estrutural sobrevive em qualquer profundidade
    assert '"id_str"' not in conteudo
    assert '"rest_id"' not in conteudo
    # nenhuma URL de avatar/banner sobrevive (chave ou conteúdo)
    for vazou in (
        "coverPicture", "profilePicture", "pbs.twimg.com", '"banner"',
        '"user_id_str"', "profile_banners",
    ):
        assert vazou not in conteudo, f"imagem/id de perfil sobreviveu: {vazou}"
    # nenhum nome de exibição de terceiro sobrevive (inclui card/place —
    # over-masking aceito pelo review) nem o nome do autor do topo (colapsado)
    for nome in ("Imprensa X", "Lucas Terceiro", "Fonte Midia", "Torcedor", "Fã Teste"):
        assert nome not in conteudo, f"nome de terceiro sobreviveu: {nome}"
    assert '"name": "anon"' in conteudo  # nomes estruturais saem mascarados
    # texto livre aninhado sai mascarado (quoted_tweet.text e note_tweet…text)
    assert "@fa_citado" not in conteudo
    assert "@fa_nota" not in conteudo
    assert "@_anon" in conteudo


def test_espelho_sanitizado_ig_post_preserva_clube_no_topo_e_anonimiza_latest_comments(
    paths, salt
):
    """Gap 1 / CR-01+CR-02 (01-06): estrutura REAL do piloto D-08
    (dc9bd8bdac2f — verificado no raw): o post do clube carrega ownerUsername
    PLANA no TOPO (a ÚNICA ocorrência do handle do clube no arquivo — D-01a) e
    a conversa aninhada em `latestComments`, cujos owners são TORCIDA (owner
    dict + ownerProfilePicUrl plana). A recursão antiga só visitava
    replies/parentComment e NUNCA entrou em latestComments — 13 URLs reais de
    avatar do CDN do Instagram vazaram no espelho versionado. O clube no topo
    permanece; cada owner de fã vira author_hash (ou {"anon": true} sem id)."""
    raw_dir = paths.data_raw / "instagram" / "m1" / "cr02ig0000001"
    raw_dir.mkdir(parents=True)
    avatar = "https://scontent.cdninstagram.com/v/t51.2885-15/fa_um.jpg"
    fa1 = {
        "id": "3618000000000000001",
        "text": "vamos galinho",
        "timestamp": "2026-09-12T21:10:00.000Z",
        "likesCount": 3,
        "owner": {
            "id": "777000111",
            "username": "fa_um",
            "full_name": "Fã Um",
            "profile_pic_url": avatar,
        },
        "ownerUsername": "fa_um",
        "ownerProfilePicUrl": avatar,
    }
    fa2 = {
        "id": "3618000000000000002",
        "text": "isso aí time",
        "owner": {
            "username": "fa_dois",
            "full_name": "Fã Dois",
            "profile_pic_url": avatar,
        },
        "ownerUsername": "fa_dois",
        "ownerProfilePicUrl": avatar,
    }
    payload = {
        "id": "3432100000000000000",
        "ownerUsername": "atletico",
        "ownerFullName": "Atlético",
        "latestComments": [fa1, fa2],
    }
    raw_file = raw_dir / "raw.jsonl"
    raw_file.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")

    espelho = run_sanitized_mirror(
        raw_file, "instagram", "m1", salt, paths.data_raw_sanitized
    )
    conteudo = espelho.read_text(encoding="utf-8")

    # o clube sobrevive na posição REAL (ownerUsername plana do TOPO — D-01a);
    # o código antigo apagava a chave no colapso do owner (VERMELHO antes do fix)
    assert '"ownerUsername": "atletico"' in conteudo
    assert '"ownerFullName": "Atlético"' in conteudo
    # owner de fã COM id → author_hash por plataforma
    assert author_hash("instagram", "777000111", salt) in conteudo
    # owner de fã SEM id (só handle) → {"anon": true}; ownerUsername plana de
    # fã → anon (máscara de handles coletados)
    assert '"anon": true' in conteudo
    assert '"ownerUsername": "anon"' in conteudo
    # NENHUMA identidade de fã sobrevive — nem handle, nem nome, nem avatar
    for vazou in (
        "fa_um", "fa_dois", "Fã Um", "Fã Dois",
        "ownerProfilePicUrl", "profile_pic_url", "scontent.cdninstagram.com",
        "full_name",
    ):
        assert vazou not in conteudo, f"vazou identidade de fã: {vazou}"


def test_espelho_sanitizado_mascara_nomes_incondicionalmente_preservando_clube(
    paths, salt
):
    """Gap 1 / CR-02 R4 (01-06): toda chave name/fullName/full_name vira a
    string anon — string de terceiro, null e nomes estruturais de card/place
    (over-masking aceito pelo review). Única exceção: o nome do CLUBE
    (Atlético/Atletico — D-01a), sujeito da pesquisa (D-03)."""
    raw_dir = paths.data_raw / "x" / "m1" / "cr02nome00001"
    raw_dir.mkdir(parents=True)
    payload = {
        "id": "2099140706866438611",
        "text": "comentário normal",
        "author": {"id": "111222333", "userName": "torcedor_x"},
        "place": {"name": "Minas Gerais", "fullName": "Estado de Minas Gerais"},
        "legacy": {"name": "João Silva", "fullName": None, "full_name": "Maria"},
        "club": {"name": "Atlético", "screen_name": "Atletico"},
    }
    raw_file = raw_dir / "raw.jsonl"
    raw_file.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")

    espelho = run_sanitized_mirror(raw_file, "x", "m1", salt, paths.data_raw_sanitized)
    conteudo = espelho.read_text(encoding="utf-8")

    # nomes de terceiro, null e estruturais → anon
    for nome in ("João Silva", "Maria", "Minas Gerais", "Estado de Minas Gerais"):
        assert nome not in conteudo, f"nome sobreviveu: {nome}"
    assert '"name": "anon"' in conteudo
    assert '"fullName": "anon"' in conteudo  # inclui o valor null
    assert '"full_name": "anon"' in conteudo
    # o nome do clube sobrevive quando é o valor (D-01a)
    assert '"name": "Atlético"' in conteudo
    assert '"screen_name": "Atletico"' in conteudo
    assert author_hash("x", "111222333", salt) in conteudo


def test_espelho_sanitizado_colapsa_residuo_de_identidade_sem_id(paths, salt):
    """Gap 1 / CR-02 regra 1 (01-06): dict aninhado de identidade SEM nenhuma
    chave de id (resíduo só-handle) vira {"anon": true} — não sobrevive como
    objeto carregando chave de handle. Exceção D-01a: o dict cujo único valor
    de identidade é o handle do clube é preservado como está."""
    raw_dir = paths.data_raw / "x" / "m1" / "cr02semid0001"
    raw_dir.mkdir(parents=True)
    payload = {
        "id": "2099140706866438612",
        "text": "resposta ao post",
        "author": {"id": "111222333", "userName": "torcedor_x"},
        "result": {"core": {"screen_name": "fa_sem_id"}},
        "club_ref": {"username": "atletico"},
    }
    raw_file = raw_dir / "raw.jsonl"
    raw_file.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")

    espelho = run_sanitized_mirror(raw_file, "x", "m1", salt, paths.data_raw_sanitized)
    conteudo = espelho.read_text(encoding="utf-8")

    # resíduo só-handle de terceiro colapsa — nem o valor nem a chave sobrevivem
    assert "fa_sem_id" not in conteudo
    assert '"screen_name"' not in conteudo
    assert '"anon": true' in conteudo
    # o dict do clube é preservado como está (D-01a)
    assert '"username": "atletico"' in conteudo
    assert author_hash("x", "111222333", salt) in conteudo


def test_espelho_sanitizado_url_case_insensitive_e_segmentos_estruturais(paths, salt):
    """WR-03/WR-04 (01-06, mesmo caminho do CR-02): a máscara de handle em URL
    passa a ser case-insensitive e ancorada ao segmento — handle coletado como
    'foo' mascara x.com/Foo/status mesmo com capitalização diferente; e os
    segmentos estruturais web/shorts/embed/clip/live não são colhidos como
    handle nem corrompidos (a denylist antiga não os cobria — 'shorts' era
    colhido e a URL virava youtube.com/anon/<id>)."""
    raw_dir = paths.data_raw / "x" / "m1" / "cr02url000001"
    raw_dir.mkdir(parents=True)
    payload = {
        "id": "2099140706866438613",
        "text": "olha os links",
        "author": {"id": "999888777", "userName": "foo"},
        "entities": {
            "urls": [
                {
                    "expanded_url": "https://X.com/Foo/status/987",
                    "display_url": "X.com/Foo/status/987",
                },
                {"expanded_url": "https://x.com/i/web/status/1"},
                {"expanded_url": "https://www.youtube.com/shorts/abc123"},
                {"expanded_url": "https://www.youtube.com/embed/xyz"},
                {"expanded_url": "https://www.youtube.com/live/abc9"},
                {"expanded_url": "https://www.youtube.com/clip/def"},
            ]
        },
    }
    raw_file = raw_dir / "raw.jsonl"
    raw_file.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")

    espelho = run_sanitized_mirror(raw_file, "x", "m1", salt, paths.data_raw_sanitized)
    conteudo = espelho.read_text(encoding="utf-8")

    # WR-03: handle com capitalização diferente dentro de URL é mascarado
    assert "Foo" not in conteudo
    assert "X.com/anon/status/987" in conteudo
    assert author_hash("x", "999888777", salt) in conteudo
    # WR-04: segmentos estruturais permanecem íntegros (não são handle)
    assert "x.com/i/web/status/1" in conteudo
    assert "youtube.com/shorts/abc123" in conteudo
    assert "youtube.com/embed/xyz" in conteudo
    assert "youtube.com/live/abc9" in conteudo
    assert "youtube.com/clip/def" in conteudo
    for corrompeu in ("youtube.com/anon/abc123", "youtube.com/anon/xyz", "x.com/i/anon"):
        assert corrompeu not in conteudo, f"URL estrutural corrompida: {corrompeu}"
