"""Mecanismos post-scoped do X (Pattern 3 da research, spike do plano 01-02).

build_x_run_input é a montagem de run_input "pelo adapter": nenhum mecanismo
sai sem teto explícito (T-01-05) e nenhum faz busca aberta por keyword (D-01) —
todos partem de UM post do clube.
"""

import pytest

from termometro.collect.x_twitter import (
    KAITO_ACTOR,
    LITE_SCRAPER_ACTOR,
    TWEET_SCRAPER_ACTOR,
    X_MECHANISMS,
    build_x_run_input,
    tweet_id_from_url,
)

URL = "https://x.com/Atletico/status/2098878053413769631"
TWEET_ID = "2098878053413769631"


def test_tweet_id_extraido_da_url():
    assert tweet_id_from_url(URL) == TWEET_ID
    # D-01a: o handle oficial do clube é @Atletico (nunca @AtleticoMineiro)
    assert tweet_id_from_url("https://x.com/Atletico") is None
    assert tweet_id_from_url("https://x.com/i/web/status/123") == "123"


@pytest.mark.parametrize("mechanism", X_MECHANISMS)
def test_todo_mecanismo_monta_teto_explicito(mechanism):
    """T-01-05: a recusa do wrapper é a última linha de defesa — a origem já
    garante maxItems em TODO mecanismo, com o cap exato pedido."""
    actor_id, run_input = build_x_run_input(URL, 50, mechanism)
    assert run_input["maxItems"] == 50
    assert actor_id in (KAITO_ACTOR, TWEET_SCRAPER_ACTOR, LITE_SCRAPER_ACTOR)


def test_kaito_conversation_e_o_mecanismo_default_g1():
    """Gate G-1 (2026-09-14): o usuário escolheu kaitoeasyapi com o campo
    `conversation_id` — mecanismo 5 do spike (60 itens, 100% na conversa,
    USD 0,015). O default da montagem DEVE ser esse mecanismo/actor."""
    assert X_MECHANISMS[0] == "kaito_conversation"
    actor_id, run_input = build_x_run_input(URL, 50)
    assert actor_id == KAITO_ACTOR
    assert run_input == {"conversation_id": TWEET_ID, "maxItems": 50}
    actor_url, run_input_url = build_x_run_input("https://x.com/Atletico", 10)
    assert actor_url == KAITO_ACTOR
    assert run_input_url["conversation_id"] == "https://x.com/Atletico"


def test_search_conversation_usa_operador_conversation_id():
    actor_id, run_input = build_x_run_input(URL, 50, "search_conversation")
    assert actor_id == TWEET_SCRAPER_ACTOR
    assert run_input["searchTerms"] == [f"conversation_id:{TWEET_ID}"]
    assert run_input["tweetLanguage"] == "pt"


def test_conversation_ids_usa_o_campo_dedicado():
    """README do actor diz que não é permitido — o spike registra o resultado real."""
    actor_id, run_input = build_x_run_input(URL, 50, "conversation_ids")
    assert actor_id == TWEET_SCRAPER_ACTOR
    assert run_input["conversationIds"] == [TWEET_ID]


def test_lite_url_usa_starturls_no_actor_lite():
    """Schema REAL do twitter-scraper-lite (página via API em 2026-09-14):
    startUrls recebe a URL do tweet — o actor não tem campo de conversation."""
    actor_id, run_input = build_x_run_input(URL, 50, "lite_url")
    assert actor_id == LITE_SCRAPER_ACTOR
    assert run_input["startUrls"] == [URL]
    assert run_input["maxItems"] == 50


def test_handles_timeline_piso_usa_o_handle_do_clube():
    """D-01a (emenda G-1): o handle oficial do clube no X é @Atletico
    (user_id 90676816, provado pelo payload do spike)."""
    actor_id, run_input = build_x_run_input(URL, 50, "handles_timeline")
    assert actor_id == TWEET_SCRAPER_ACTOR
    assert run_input["twitterHandles"] == ["Atletico"]


def test_mecanismo_desconhecido_e_cap_invalido_recusados():
    with pytest.raises(ValueError):
        build_x_run_input(URL, 50, "keyword_search")  # D-01: fora da lista
    with pytest.raises(ValueError):
        build_x_run_input(URL, 0, "search_conversation")
