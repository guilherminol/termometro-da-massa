"""Fixtures do núcleo de coleta.

Payloads REAIS capturados no spike do plano 01-02 (run ggYLjMNeclVPnDxfZ,
kaitoeasyapi/twitter-x-data-tweet-scraper-pay-per-result-cheapest, 2026-09-14)
com valores de PII SANITIZADOS (T-01-02): author.id/userName e URLs de
comentaristas são fictícios; @handles de comentaristas mascarados (@_anon).
O handle do CLUBE (@Atletico, assunto da pesquisa e já presente na URL oficial
em configs/matches.yaml) é mantido — é o objeto de rastreabilidade D-01/D-03.

Fixture IG (instagram): payload REAL do actor DEDICADO capturado no
mini-spike G-2 (run sdTub6wgkxVaRQhtK, supreme_coder/
instagram-comments-scraper, 2026-09-15) no formato observado (objeto owner +
ownerUsername/ownerId no topo + parentCommentId + depth + mentions + lista
replies), com PII sanitizado; os valores canônicos (id do comentário,
id do autor, texto) são IGUAIS aos do fixture X — é isso que permite o MESMO
corpo de teste parametrizado validar as duas fontes contra o mesmo contrato
canônico.

FakeApifyClient SIMULA o cliente Apify (zero rede): conta chamadas em
.call_count e serve os itens de fixture — prova COLETA-03 (hit ⇒ 0 chamadas).
"""

import pytest

from termometro.config import Paths

TEST_SALT = "0123456789abcdef"
TEST_RUN_ID = "fake-run-001"


def _param_source(request, default="x"):
    """Source parametrizado do teste corrente (`@parametrize("source", ...)`);
    default "x" para testes não-parametrizados (chamado fora do parametrize)."""
    callspec = getattr(request.node, "callspec", None)
    if callspec is not None:
        return callspec.params.get("source", default)
    return default


class FakeApifyClient:
    """Mesma interface do cliente real: actor(actor_id).call(run_input) → run dict;
    dataset(id).iterate_items() → itens. Nenhuma chamada de rede."""

    def __init__(self, items=None, usage_total_usd=0.0042, run_id=TEST_RUN_ID):
        self._items = list(items) if items is not None else []
        self._usage_total_usd = usage_total_usd
        self._run_id = run_id
        self.call_count = 0

    def actor(self, actor_id):
        client = self

        class _Actor:
            def call(self, run_input):
                client.call_count += 1
                return {
                    "id": client._run_id,
                    "defaultDatasetId": "fake-dataset-1",
                    "usageTotalUsd": client._usage_total_usd,
                }

        return _Actor()

    def dataset(self, dataset_id):
        client = self

        class _Dataset:
            def iterate_items(self):
                return iter(list(client._items))

        return _Dataset()


@pytest.fixture
def salt():
    return TEST_SALT


def _ig_comment_payload():
    """Payload IG REAL do actor DEDICADO (formato capturado no mini-spike
    G-2, run sdTub6wgkxVaRQhtK de supreme_coder/instagram-comments-scraper,
    2026-09-15 — o actor default pós-G-2): identidade em objeto `owner`
    (username/fullName/isVerified/isPrivate/profilePicUrl) + espelhos
    `ownerUsername`/`ownerId` no TOPO, `parentCommentId` presente (null no
    comentário de 1º nível), `depth`, `mentions` (lista de strings) e
    conversa aninhada na lista `replies` ([] quando não tem respostas).
    PII SANITIZADO (T-01-02): username/nome fictícios, URL de avatar removida
    (pode embutir id). Os valores canônicos (id do comentário, id do autor,
    texto) permanecem IGUAIS aos do fixture X — é isso que permite o MESMO
    corpo de teste parametrizado validar as duas fontes contra o mesmo
    contrato canônico. Divergências do formato do actor OFICIAL (piloto
    D-08, run EZLLtrloGsGYZUrqS — sem parentCommentId/depth/mentions, com
    metaData e ownerProfilePicUrl no topo) documentadas em
    docs/evidence/ig-pilot.md §"Mini-spike do dedicado — G-2"."""
    return {
        "id": "1829000000000000001",
        "text": "@Atletico @_anon o Hulk foi bem demais hoje, mas o @_anon sumiu",
        "timestamp": "2026-09-12T21:07:15.000Z",
        "createdAtTimestamp": 1789246677000,
        "likesCount": 1,
        "repliesCount": 0,
        "mentions": [],
        "hashtags": [],
        "depth": 0,
        "parentCommentId": None,
        "isEdited": False,
        "isRanked": True,
        "isLikedByOwner": None,
        "didReportAsSpam": False,
        "replies": [],
        "mediaId": "3984810892971966224",
        "owner": {
            "id": "999888777",
            "username": "galo_fan_10",
            "fullName": None,
            "isVerified": False,
            "isPrivate": True,
            "profilePicUrl": None,  # URL real removida (T-01-02)
        },
        "ownerId": "999888777",
        "ownerUsername": "galo_fan_10",
        "commentUrl": "https://www.instagram.com/p/abc123XYZ_/c/1829000000000000001/",
        "postUrl": "https://www.instagram.com/p/abc123XYZ_/",
        "inputUrl": "https://www.instagram.com/p/abc123XYZ_/",
    }


@pytest.fixture
def tweet_payload(request):
    """Payload por fonte (parametrize "source"): estrutura REAL do actor
    kaitoeasyapi para o X (campos 1:1, ver x-spike.md) e A4 sintético para o
    Instagram. PII sanitizado (T-01-02).

    Descoberta A3 do spike: `createdAt` do X vem em formato legacy
    ("Sat Sep 12 21:07:15 +0000 2026"), NÃO ISO-8601 — normalização de data é
    etapa do plano 01-03; o canônico preserva o formato cru. O IG já traz
    `timestamp` ISO-8601."""
    if _param_source(request) == "instagram":
        return _ig_comment_payload()
    return {
        "id": "1829000000000000001",
        "text": "@Atletico @_anon o Hulk foi bem demais hoje, mas o @_anon sumiu",
        "createdAt": "Sat Sep 12 21:07:15 +0000 2026",
        "likeCount": 1,
        "isReply": True,
        "inReplyToId": "1829000000000000000",
        "inReplyToUserId": "90676816",
        "inReplyToUsername": "Atletico",
        "conversationId": "1829000000000000000",
        "lang": "pt",
        "viewCount": 225,
        "replyCount": 0,
        "retweetCount": 0,
        "quoteCount": 0,
        "bookmarkCount": 0,
        "isPinned": False,
        "isConversationControlled": False,
        "type": "tweet",
        "source": "",
        "url": "https://x.com/galo_fan_10/status/1829000000000000001",
        "twitterUrl": "https://twitter.com/galo_fan_10/status/1829000000000000001",
        "entities": {
            "user_mentions": [
                {"id_str": "90676816", "name": "Atlético", "screen_name": "Atletico", "indices": [0, 9]}
            ]
        },
        "extendedEntities": {},
        "place": {},
        "card": None,
        "quoted_tweet": None,
        "quoted_tweet_results": None,
        "retweeted_tweet": None,
        "reply_to_user_results": {
            "rest_id": "90676816",
            "result": {
                "__typename": "User",
                "core": {"screen_name": "Atletico"},
                "rest_id": "90676816",
            },
        },
        "author": {
            "id": "999888777",
            "userName": "galo_fan_10",
            "name": "Fã Anônimo",
            "isVerified": False,
            "isBlueVerified": False,
            "followers": 123,
            "statusesCount": 4567,
            "createdAt": "Tue Mar 31 12:00:00 +0000 2015",
            "type": "user",
        },
    }


@pytest.fixture
def ig_comment_payload():
    """Payload IG de 1º nível (parentCommentId presente e vazio) — fixture
    dedicada para os testes do contrato IG (is_reply derivado do pai)."""
    return _ig_comment_payload()


@pytest.fixture
def ig_reply_payload(ig_comment_payload):
    """Resposta a outro comentário no IG: parentCommentId preenchido (com
    addParentData o actor traz a referência do pai)."""
    return dict(ig_comment_payload, parentCommentId="1801111222233334444")


@pytest.fixture
def real_thread_reply_payload(tweet_payload):
    """Resposta DENTRO da thread (18% do corpus do spike): `inReplyToId` aponta
    para OUTRO comentário da conversa, não para o post raiz — `conversationId`
    continua sendo o post do clube. Estrutura real, PII sanitizado (T-01-02)."""
    return dict(
        tweet_payload,
        id="1829000000000000002",
        text="@_anon concordo demais, o @_anon segurou o meio-campo",
        createdAt="Sat Sep 12 21:15:44 +0000 2026",
        inReplyToId="1829000000000000001",
        inReplyToUserId="999888777",
        inReplyToUsername="galo_fan_10",
        likeCount=3,
        url="https://x.com/outro_fa_22/status/1829000000000000002",
        twitterUrl="https://twitter.com/outro_fa_22/status/1829000000000000002",
        author=dict(tweet_payload["author"], id="555444333", userName="outro_fa_22", name="Outro Fã"),
    )


@pytest.fixture
def fake_client(tweet_payload):
    return FakeApifyClient(items=[tweet_payload])


@pytest.fixture
def source_ctx(request, salt):
    """Contexto de fonte para os adapters — a chave `source` segue o
    parametrize do teste (x | instagram) para o author_hash ser por plataforma
    (D-10) em AMBOS os caminhos do teste compartilhado."""
    source = _param_source(request)
    return {
        "source": source,
        "post_id": (
            "1829000000000000000"
            if source == "x"
            else "abc123XYZ_"  # shortcode do post IG
        ),
        "post_url": (
            "https://x.com/Atletico/status/1829000000000000000"
            if source == "x"
            else "https://www.instagram.com/p/abc123XYZ_/"
        ),
        "run_id": TEST_RUN_ID,
        "actor_id": (
            "apidojo/tweet-scraper"
            if source == "x"
            else "supreme_coder/instagram-comments-scraper"
        ),
        "raw_ref": (
            "data/raw/x/m1/abc123/raw.jsonl"
            if source == "x"
            else "data/raw/instagram/m1/abc123/raw.jsonl"
        ),
        "collected_at": "2026-09-14T12:00:00Z",
        "salt": salt,
    }


@pytest.fixture
def source_ctx_ig(salt):
    """Contexto IG explícito para testes IG-only (fora do parametrize) —
    actor default pós-G-2: dedicado supreme_coder (G-2, 2026-09-15)."""
    return {
        "source": "instagram",
        "post_id": "abc123XYZ_",
        "post_url": "https://www.instagram.com/p/abc123XYZ_/",
        "run_id": TEST_RUN_ID,
        "actor_id": "supreme_coder/instagram-comments-scraper",
        "raw_ref": "data/raw/instagram/m1/abc123/raw.jsonl",
        "collected_at": "2026-09-14T12:00:00Z",
        "salt": salt,
    }


@pytest.fixture
def paths(tmp_path):
    """Paths do projeto com tmp_path injetado — nenhum teste toca o repo real."""
    return Paths(
        root=tmp_path,
        configs=tmp_path / "configs",
        data_raw=tmp_path / "data" / "raw",
        data_interim=tmp_path / "data" / "interim",
        data_processed=tmp_path / "data" / "processed",
        data_raw_sanitized=tmp_path / "data" / "raw-sanitized",
        data_gold=tmp_path / "data" / "gold",
        logs_cost=tmp_path / "logs" / "cost",
        data_models=tmp_path / "data" / "models",
        data_predictions=tmp_path / "data" / "predictions",
    )
