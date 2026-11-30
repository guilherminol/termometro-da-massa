"""Adapter payload → registro canônico (COLETA-01/02, Pattern 2).

Parametrizado por source via registro ADAPTERS: X e Instagram compartilham O
MESMO corpo de teste (D-07) — a invariante provada é que as duas fontes
produzem EXATAMENTE as mesmas 15 colunas canônicas (assumption_delta do
01-01). O fixture por fonte vive no conftest (payload real do X, A4 do IG).
"""

import pytest

from termometro.collect.instagram import (
    IG_ACTOR,
    IG_DEDICATED_ACTOR,
    IG_OFFICIAL_ACTOR,
    build_ig_run_input,
    extract_ig_replies,
    ig_payload_to_canonical,
    ig_post_id_from_url,
)
from termometro.collect.x_twitter import CANONICAL_COLUMNS, x_payload_to_canonical
from termometro.sanitize import author_hash

# Registro de adapters por source — X (spike 01-02) e IG (este plano 01-03).
ADAPTERS = {"x": x_payload_to_canonical, "instagram": ig_payload_to_canonical}

IG_POST_URL = "https://www.instagram.com/p/abc123XYZ_/"


@pytest.mark.parametrize("source", sorted(ADAPTERS))
def test_payload_para_canonico_colunas_exatas(source, tweet_payload, source_ctx):
    adapter = ADAPTERS[source]
    record = adapter(tweet_payload, "2026-08-30-brasileirao-cruzeiro-fora", source_ctx)
    assert len(CANONICAL_COLUMNS) == 15  # as colunas canônicas são pinadas em 15
    assert set(record.keys()) == set(CANONICAL_COLUMNS)
    assert "author_platform_id" not in record  # D-10: handle NUNCA vai para o canônico
    assert record["comment_id"] == "1829000000000000001"
    assert record["match_id"] == "2026-08-30-brasileirao-cruzeiro-fora"
    assert record["source"] == source
    assert record["author_hash"] == author_hash(source, "999888777", source_ctx["salt"])
    assert record["text_original"] == tweet_payload["text"]
    assert record["raw_ref"] == source_ctx["raw_ref"]
    assert record["run_id"] == source_ctx["run_id"]
    assert record["collected_at"].endswith("Z")


@pytest.mark.parametrize("source", sorted(ADAPTERS))
def test_campo_ausente_vira_none_sem_crash(source, source_ctx):
    """Schema-tolerante: payload vazio → campos None + log; extras ignorados sem crash."""
    adapter = ADAPTERS[source]
    payload = {"campo_extra_do_actor": "ignorado-sem-crash"}
    record = adapter(payload, "m1", source_ctx)
    assert record["comment_id"] is None
    assert record["author_hash"] is None  # sem author.id não há hash
    assert record["like_count"] is None
    assert record["is_reply"] is None
    assert record["match_id"] == "m1"


def test_payload_real_de_thread_responde_ao_canonico(
    real_thread_reply_payload, source_ctx
):
    """Payload REAL do spike 01-02 (run ggYLjMNeclVPnDxfZ, sanitizado T-01-02)
    de resposta-em-thread: `inReplyToId` aponta para OUTRO comentário (18% do
    corpus do spike) — o mapeamento se mantém e o registro segue canônico.
    `createdAt` legacy do X é preservado cru (normalização é etapa 01-03)."""
    record = x_payload_to_canonical(real_thread_reply_payload, "m1", source_ctx)
    assert set(record.keys()) == set(CANONICAL_COLUMNS)
    assert record["comment_id"] == "1829000000000000002"
    assert record["is_reply"] is True
    assert record["like_count"] == 3
    assert record["created_at"] == "Sat Sep 12 21:15:44 +0000 2026"
    assert record["author_hash"] == author_hash("x", "555444333", source_ctx["salt"])


# --- contrato específico do IG (D-08/D-10) ------------------------------------


def test_ig_is_reply_derivado_de_parent_comment_id(ig_reply_payload, source_ctx_ig):
    """is_reply do IG vem do pai (parentCommentId com addParentData) — presente
    e preenchido ⇒ True."""
    record = ig_payload_to_canonical(ig_reply_payload, "m1", source_ctx_ig)
    assert record["is_reply"] is True


def test_ig_comentario_de_primeiro_nivel_nao_e_resposta(
    ig_comment_payload, source_ctx_ig
):
    """parentCommentId presente e vazio ⇒ comentário de 1º nível (False)."""
    record = ig_payload_to_canonical(ig_comment_payload, "m1", source_ctx_ig)
    assert record["is_reply"] is False


def test_ig_extrator_de_replies_schema_tolerante(ig_comment_payload):
    """Extrator de respostas embutidas: lista `replies` do PAI (actor
    dedicado) vira lista de dicts; sem a chave (variante addParentData do
    oficial), null/[] ou entradas não-dict ⇒ nada a achatar, sem crash."""
    assert extract_ig_replies(ig_comment_payload) == []  # replies: []
    assert extract_ig_replies({"id": "x"}) == []  # sem a chave (addParentData)
    assert extract_ig_replies({"replies": None}) == []
    assert extract_ig_replies({"replies": ["lixo-do-actor", 42]}) == []
    replies = [{"id": "r1", "parentCommentId": "p1"}, {"id": "r2"}]
    assert extract_ig_replies({"replies": replies}) == replies


def test_ig_replies_embutidas_viram_registros_canonicos_individuais(
    ig_comment_payload, source_ctx_ig
):
    """Achatamento (passo do 01-04, docs/evidence/ig-pilot.md §"Nuance
    is_reply no corpus"): a resposta embutida na lista `replies` do PAI tem O
    MESMO schema + parentCommentId do pai — o MESMO adapter converte cada uma
    em registro canônico INDIVIDUAL (15 colunas, is_reply True, author_hash
    PRÓPRIO da resposta, proveniência do run/post do pai)."""
    parent = ig_comment_payload
    reply_a = dict(
        parent,
        id="1829000000000000002",
        parentCommentId=parent["id"],
        depth=1,
        likesCount=3,
        ownerId="555444333",
        owner=dict(parent["owner"], id="555444333", username="outro_fa_22"),
        ownerUsername="outro_fa_22",
        text="@_anon concordo, o @_anon segurou o meio-campo",
        timestamp="2026-09-12T21:15:44.000Z",
        replies=[],
    )
    reply_b = dict(reply_a, id="1829000000000000003", ownerId="111222333")
    pai_com_conversa = dict(parent, replies=[reply_a, reply_b])

    assert len(extract_ig_replies(pai_com_conversa)) == 2
    registros = [ig_payload_to_canonical(pai_com_conversa, "m1", source_ctx_ig)] + [
        ig_payload_to_canonical(r, "m1", source_ctx_ig)
        for r in extract_ig_replies(pai_com_conversa)
    ]
    assert [r["comment_id"] for r in registros] == [
        "1829000000000000001",
        "1829000000000000002",
        "1829000000000000003",
    ]
    assert [r["is_reply"] for r in registros] == [False, True, True]
    assert registros[1]["author_hash"] == author_hash(
        "instagram", "555444333", source_ctx_ig["salt"]
    )
    assert registros[2]["author_hash"] == author_hash(
        "instagram", "111222333", source_ctx_ig["salt"]
    )
    for registro in registros:  # mesmo contrato canônico, proveniência do pai
        assert set(registro.keys()) == set(CANONICAL_COLUMNS)
        assert registro["post_id"] == source_ctx_ig["post_id"]
        assert registro["run_id"] == source_ctx_ig["run_id"]
    assert registros[1]["text_original"] == reply_a["text"]


def test_ig_run_input_contrato_do_dedicado():
    """Run_input IG por post no actor DEDICADO (G-2, 2026-09-15) — input-schema
    REAL do `supreme_coder/instagram-comments-scraper` (Store API): `urls` com
    a URL do post (post URLs SOMENTE), `limitPerSource` = teto de comentários
    de 1º nível por URL, `scrapeReplies` true + `repliesDepthLimit` 1 +
    `maxRepliesPerComment` 1 (conversa aninhada com custo DETERMINÍSTICO —
    cada resposta também é um evento "Comment", T-01-05). Sem teto é recusado
    na origem."""
    actor_id, run_input = build_ig_run_input(IG_POST_URL, 100)
    assert actor_id == IG_ACTOR == IG_DEDICATED_ACTOR
    assert run_input == {
        "urls": [IG_POST_URL],
        "limitPerSource": 100,
        "scrapeReplies": True,
        "repliesDepthLimit": 1,
        "maxRepliesPerComment": 1,
    }
    with pytest.raises(ValueError):
        build_ig_run_input(IG_POST_URL, 0)  # run sem teto é recusado (T-01-05)


def test_actor_oficial_permanece_registrado_como_proveniencia_do_piloto():
    """O actor OFICIAL (piloto D-08) permanece registrado — a proveniência do
    formato do payload capturado no piloto é rastreável (A4/ajustes), mas NÃO
    é mais o default: o G-2 (2026-09-15) escolheu o dedicado para escala."""
    assert IG_OFFICIAL_ACTOR == "apify/instagram-scraper"
    assert IG_DEDICATED_ACTOR == "supreme_coder/instagram-comments-scraper"
    assert IG_ACTOR is IG_DEDICATED_ACTOR


def test_ig_post_id_extraido_da_url():
    assert ig_post_id_from_url(IG_POST_URL) == "abc123XYZ_"
    assert ig_post_id_from_url("https://www.instagram.com/reel/abc123XYZ_/") == "abc123XYZ_"
    assert ig_post_id_from_url("https://www.instagram.com/Atletico/") is None  # perfil não é post


def test_cli_run_input_ig_delega_ao_adapter_e_actor_default_e_o_dedicado():
    """Fonte única de montagem do run_input IG (mesmo desenho do X pós-G-1) e
    actor default = DEDICADO `supreme_coder/instagram-comments-scraper` —
    escolha do usuário no gate G-2 (2026-09-15), condicionada ao mini-spike
    de confiabilidade (docs/evidence/ig-pilot.md §"Mini-spike do dedicado")."""
    from termometro.cli import DEFAULT_ACTORS, build_run_input

    assert build_run_input("instagram", IG_POST_URL, 100) == build_ig_run_input(
        IG_POST_URL, 100
    )[1]
    assert DEFAULT_ACTORS["instagram"] == IG_ACTOR == IG_DEDICATED_ACTOR
