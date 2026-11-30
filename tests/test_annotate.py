"""Tracer do anotador: um julgamento por menção ponta a ponta (03-01, PIPE-04).

Zero rede — os clients falsos expõem a MESMA interface dos transportes reais:
- FakeDecisionsClient: `.decisions(body)` → dict de resposta tipada (captura
  os corpos e conta chamadas — mesmo princípio do FakeApifyClient).
- FakeChatClient: `.chat.completions.create(**kwargs)` → resposta com
  choices/usage/model, capturando os kwargs (envelope §3 do AI-SPEC).

Cobertura: (a) ponta a ponta row→prompt→judge_one→MentionJudgment; (b) corpo
decisions EXATO (model/state/questions, sem campo além); (c) privacidade por
transporte — chat carrega extra_body.provider (require_parameters + deny),
decisions NÃO tem knob por request (D-33 = toggle conta-wide); (d) payload
inválido → ValidationError; (e) drift de model_version falha alto; (f) span
marcado no state; (g) hash do template estável/sensível; truncation com span
íntegro; contract de probe_one.
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): padrão do repo.
os.environ.setdefault("PYTHONUTF8", "1")

from types import SimpleNamespace  # noqa: E402  (após o setdefault de PYTHONUTF8)

import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from termometro.annotate import prompt as prompt_mod  # noqa: E402
from termometro.annotate.client import (  # noqa: E402
    ModelVersionDriftError,
    judge_one,
    probe_one,
)
from termometro.annotate.prompt import (  # noqa: E402
    COMMENT_MAX_CHARS,
    build_mention_prompt,
    instructions_hash,
    truncate_preserving_span,
)
from termometro.annotate.schema import (  # noqa: E402
    AnnotatorConfig,
    MentionJudgment,
)

MODEL_VERSION = "typesafe/jev-1.13-20260917"


def _cfg_decisions() -> AnnotatorConfig:
    """Config do transporte decisions com o contrato do annotator.yaml."""
    return AnnotatorConfig(
        model_id="typesafe/jev-1.13",
        model_version=MODEL_VERSION,
        transport="decisions",
        fallback_model_id="google/gemini-2.5-flash-lite",
        prompt_version="v1",
        cost_cap_usd=0.5,
    )


def _cfg_chat() -> AnnotatorConfig:
    """Config do transporte chat (fallback D-35)."""
    return AnnotatorConfig(
        model_id="google/gemini-2.5-flash-lite",
        model_version="google/gemini-2.5-flash-lite",
        transport="chat",
        fallback_model_id="",
        prompt_version="v1",
        cost_cap_usd=0.5,
    )


def _row(**overrides) -> dict:
    """Row sintética de menção com as 13 colunas de MENTION_COLUMNS (ordem
    do cli.py:969-983) — exemplo-âncora D-26 do comentário misto."""
    text = (
        "Outra partidaça do Vitão, Cisse e Passini. Alexander tem bola "
        "demais. Dudu é peso morto."
    )
    start = text.index("Dudu")
    row = {
        "mention_id": "9f1c2a4b6d8e0f2a",
        "comment_id": "2093843831623954908",
        "match_id": "2026-09-09-sulamericana-santos-fora",
        "source": "x",
        "player_slug": "dudu",
        "ambiguous": False,
        "nao_pontuavel": False,
        "spans": [[start, start + 4]],
        "matched_aliases": ["Dudu"],
        "text_original": text,
        "text_norm": "outra partidaca do vitao, cisse e passini. alexander tem bola demais. dudu e peso morto.",
        "author_hash": "a1b2c3d4e5f6a7b8",
        "lang": "pt",
    }
    row.update(overrides)
    return row


def _resposta_decisions(
    choice="negativo", confidence=0.93, model=MODEL_VERSION, com_answers=True
) -> dict:
    """Payload de resposta tipada no formato observado no probe vivo de
    2026-09-21 (model + answers + usage + provider)."""
    resp = {
        "model": model,
        "usage": {"input_tokens": 640, "output_tokens": 8, "cost": 0.000015162},
        "provider": "TypeSafe",
    }
    if com_answers:
        resp["answers"] = {
            "sentimento": {
                "type": "choice",
                "choice": choice,
                "probabilities": {"positivo": 0.02, "neutro": 0.05, "negativo": 0.93},
                "confidence": confidence,
            }
        }
    return resp


class FakeDecisionsClient:
    """Mesma interface do transporte decisions: `.decisions(body) → dict`.
    Conta chamadas e captura os corpos postados. Zero rede."""

    def __init__(self, payload=None):
        self._payload = payload  # dict fixo OU callable(body) → dict
        self.call_count = 0
        self.bodies: list[dict] = []

    def decisions(self, body: dict) -> dict:
        self.call_count += 1
        self.bodies.append(body)
        if callable(self._payload):
            return self._payload(body)
        return self._payload if self._payload is not None else _resposta_decisions()


class FakeChatClient:
    """Mesma interface do SDK openai para o transporte chat:
    `.chat.completions.create(**kwargs)` → resposta com model/choices/usage,
    capturando os kwargs. Zero rede."""

    def __init__(
        self,
        content='{"label": "neutro", "confidence": 0.8, "justificativa": "registro factual"}',
        model="google/gemini-2.5-flash-lite",
    ):
        self._content = content
        self._model = model
        self.call_count = 0
        self.kwargs: dict | None = None
        client = self

        class _Completions:
            def create(self, **kwargs):
                client.call_count += 1
                client.kwargs = kwargs
                return SimpleNamespace(
                    model=client._model,
                    choices=[
                        SimpleNamespace(message=SimpleNamespace(content=client._content))
                    ],
                    usage=SimpleNamespace(
                        prompt_tokens=650, completion_tokens=42, cost=0.00021
                    ),
                )

        self.chat = SimpleNamespace(completions=_Completions())


# --- (a) ponta a ponta ----------------------------------------------------------


def test_ponta_a_ponta_row_prompt_judge_mention_judgment():
    fake = FakeDecisionsClient()
    instructions, state = build_mention_prompt(_row())
    judgment, usage = judge_one(fake, _cfg_decisions(), (instructions, state))
    assert isinstance(judgment, MentionJudgment)
    assert judgment.label in ("positivo", "neutro", "negativo")
    assert 0.0 <= judgment.confidence <= 1.0
    # Transporte decisions devolve resposta TIPADA — justificativa nasce vazia.
    assert judgment.justificativa == ""
    assert fake.call_count == 1
    assert usage["cost"] == pytest.approx(0.000015162)


def test_probe_one_contract_row_para_dict_resumo():
    """probe_one carrega a config REAL do repo (transport corrente: chat desde
    o trial D-35 opção (a), 2026-09-24) — o falso injetado expõe a interface
    do transporte REAL (chat). A assinatura row → dict com label NÃO muda."""
    fake = FakeChatClient()
    r = probe_one(_row(), client=fake)
    from termometro.annotate.schema import load_annotator_config

    assert set(r) == {"label", "confidence", "cost", "model_version"}
    assert r["label"] == "neutro"
    assert r["model_version"] == load_annotator_config().model_version  # pin do yaml
    assert r["cost"] == pytest.approx(0.00021)


# --- (b) corpo do request decisions — EXATO --------------------------------------


def test_corpo_decisions_carrega_apenas_model_state_questions():
    fake = FakeDecisionsClient()
    instructions, state = build_mention_prompt(_row())
    judge_one(fake, _cfg_decisions(), (instructions, state))
    assert len(fake.bodies) == 1
    body = fake.bodies[0]
    # NENHUM campo além de model/state/questions (assert do desenho §2a).
    assert set(body) == {"model", "state", "questions"}
    assert body["model"] == "typesafe/jev-1.13"
    assert set(body["questions"]) == {"sentimento"}
    questao = body["questions"]["sentimento"]
    assert set(questao) == {"type", "instructions", "criteria"}
    assert questao["type"] == "choice"
    # instructions das diretrizes (template congelado) e criteria das 3 classes.
    assert questao["instructions"] == prompt_mod.INSTRUCTIONS_TEMPLATE
    assert set(questao["criteria"]) == {"positivo", "neutro", "negativo"}
    assert all(isinstance(v, str) and v for v in questao["criteria"].values())
    assert body["state"] == state


# --- (c) privacidade POR TRANSPORTE (D-33) ----------------------------------------


def test_transporte_chat_extra_body_privacidade_em_100_das_chamadas():
    """Fallback D-35 (transporte chat): TODA chamada carrega
    require_parameters + data_collection deny + temperature 0 + max_tokens 200
    (extra_body, nunca kwarg direto — Pitfall 1)."""
    fake = FakeChatClient()
    instructions, state = build_mention_prompt(_row())
    judgment, _ = judge_one(fake, _cfg_chat(), (instructions, state))
    assert fake.call_count == 1
    kwargs = fake.kwargs
    provider = kwargs["extra_body"]["provider"]
    assert provider["require_parameters"] is True
    assert provider["data_collection"] == "deny"
    assert kwargs["temperature"] == 0
    assert kwargs["max_tokens"] == 200
    assert kwargs["response_format"]["json_schema"]["strict"] is True
    assert kwargs["model"] == "google/gemini-2.5-flash-lite"
    assert judgment.label == "neutro"


def test_transporte_decisions_request_sem_knob_de_privacidade():
    """D-33: NO transporte decisions NÃO existe flag de privacidade por
    request (a evidência ao vivo de 2026-09-21 confirma) — o controle vigente
    é o toggle CONTA-WIDE "Enable providers that may train on inputs" OFF,
    confirmado/mantido pelo dono no gate Wave 0 (Task 1). O teste PINA o
    desenho: o corpo carrega apenas model/state/questions — nada mais viaja.
    """
    fake = FakeDecisionsClient()
    instructions, state = build_mention_prompt(_row())
    judge_one(fake, _cfg_decisions(), (instructions, state))
    body = fake.bodies[0]
    assert set(body) == {"model", "state", "questions"}
    for pedaco in ("data_collection", "require_parameters", "provider"):
        assert pedaco not in body


# --- (d) payload inválido → ValidationError ---------------------------------------

def test_chat_justificativa_acima_do_cap_e_truncada_nao_invalida_o_rotulo():
    """Pitfall 2 do AI-SPEC (strict não é garantia universal — o enforcement
    de maxLength varia por provider): resposta chat com justificativa > 200
    chars NÃO pode invalidar o julgamento inteiro (label/confidence válidos
    ficam presos num pendente eterno — caso real 99fa6ecca905983a do piloto
    v4). O parse é leniente no campo livre e o CAP é determinístico: o cache
    carrega justificativa <= 200 (contrato MentionJudgment) e o par
    label/confidence segue íntegro."""
    longa = "x" * 350
    fake = FakeChatClient(
        content=(
            '{"label": "negativo", "confidence": 0.87, '
            '"justificativa": "' + longa + '"}'
        )
    )
    instructions, state = build_mention_prompt(_row())
    judgment, _ = judge_one(fake, _cfg_chat(), (instructions, state))
    assert judgment.label == "negativo"
    assert judgment.confidence == 0.87
    assert len(judgment.justificativa) == 200
    assert judgment.justificativa == "x" * 200


@pytest.mark.parametrize(
    "payload",
    [
        _resposta_decisions(com_answers=False),  # answers ausente
        _resposta_decisions(model=MODEL_VERSION)
        | {"answers": {"sentimento": {"type": "score", "choice": "negativo", "confidence": 0.9}}},  # type != choice
        _resposta_decisions(choice="muito_bom"),  # choice fora do Literal
        _resposta_decisions(choice="negativo", confidence=1.4),  # confidence fora de [0,1]
    ],
)
def test_payload_invalido_propaga_validation_error(payload):
    fake = FakeDecisionsClient(payload=payload)
    instructions, state = build_mention_prompt(_row())
    with pytest.raises(ValidationError):
        judge_one(fake, _cfg_decisions(), (instructions, state))


# --- (e) pin de model_version — drift falha ALTO ------------------------------------


def test_resposta_com_model_divergente_falha_antes_de_qualquer_rotulo():
    payload = _resposta_decisions(model="typesafe/jev-1.13-OUTRA-VERSAO")
    fake = FakeDecisionsClient(payload=payload)
    instructions, state = build_mention_prompt(_row())
    with pytest.raises(ModelVersionDriftError, match="model_version"):
        judge_one(fake, _cfg_decisions(), (instructions, state))


def test_resposta_sem_model_tambem_falha_drift():
    payload = _resposta_decisions()
    del payload["model"]
    fake = FakeDecisionsClient(payload=payload)
    instructions, state = build_mention_prompt(_row())
    with pytest.raises(ModelVersionDriftError):
        judge_one(fake, _cfg_decisions(), (instructions, state))


# --- (f) span marcado no state -----------------------------------------------------


def test_span_da_mencao_aparece_marcado_no_state():
    row = _row()
    _, state = build_mention_prompt(row)
    assert "«Dudu»" in state
    # o resto do comentário permanece SEM marca; alvo explícito no state.
    assert "Jogador em julgamento: dudu" in state
    assert "«Vitão»" not in state  # só os spans do jogador em julgamento


def test_todos_os_spans_do_mesmo_jogador_sao_marcados():
    text = "o dudu perdeu o gol e o dudu virou piada"
    start1 = text.index("dudu")
    start2 = text.index("dudu", start1 + 1)
    row = _row(text_original=text, spans=[[start1, start1 + 4], [start2, start2 + 4]],
               matched_aliases=["dudu", "dudu"])
    _, state = build_mention_prompt(row)
    assert state.count("«dudu»") == 2


# --- (g) hash do template estável e sensível a mudança ------------------------------


def test_hash_do_template_estavel_entre_chamadas():
    assert instructions_hash() == instructions_hash()
    assert len(instructions_hash()) == 64  # SHA-256 hex


def test_hash_do_template_muda_se_o_template_mudar(monkeypatch):
    antes = instructions_hash()
    monkeypatch.setattr(
        prompt_mod, "INSTRUCTIONS_TEMPLATE", prompt_mod.INSTRUCTIONS_TEMPLATE + "\n6. Emenda."
    )
    assert instructions_hash() != antes


def test_row_do_parquet_com_spans_como_numpy_array_nao_crasha():
    """Regressão do probe real (03-01): o round-trip Parquet → dict devolve a
    coluna `spans` como numpy array — truthiness direto (`array or []`)
    levanta ValueError. O prompt normaliza sem crashar (Pitfall 10)."""
    import numpy as np

    text = "força Dudu, hoje é dia"
    start = text.index("Dudu")
    row = _row(
        text_original=text,
        spans=np.array([[start, start + 4]]),
        matched_aliases=np.array(["Dudu"], dtype=object),
        lang=None,
    )
    _, state = build_mention_prompt(row)
    assert "«Dudu»" in state


# --- truncation com span íntegro (AI-SPEC §4b) ---------------------------------------


def test_comentario_curto_nao_e_truncado():
    texto, spans, truncado = truncate_preserving_span("curto" * 10, [[0, 4]])
    assert truncado is False
    assert len(texto) == 50
    assert spans == [(0, 4)]  # spans normalizados em tuplas (start, end)


def test_comentario_longo_preserva_span_integro_e_devolve_flag():
    texto = ("x" * 300 + " DUDU " + "y" * 1100)
    span = [301, 305]
    novo_texto, novos_spans, truncado = truncate_preserving_span(texto, [span])
    assert truncado is True
    assert len(novo_texto) <= COMMENT_MAX_CHARS
    # span NUNCA é cortado: o recorte ajustado contém exatamente "DUDU".
    s, e = novos_spans[0]
    assert novo_texto[s:e] == "DUDU"


def test_state_truncado_preserva_mencao_marcada():
    texto = ("x" * 300 + " Dudu " + "y" * 1100)
    start = 301
    row = _row(text_original=texto, spans=[[start, start + 4]], matched_aliases=["Dudu"])
    _, state = build_mention_prompt(row)
    assert "«Dudu»" in state
    assert "truncado" in state  # nota de truncation no state (auditoria)


# --- (h) judge_one com retry de rate limit (429 upstream, 2026-11-03) ----------


def test_judge_one_com_rate_limit_retry_429_transitorio(monkeypatch):
    """429 transitório é absorvido com backoff (tempo mockado); outro erro
    propaga na hora; 429 persistente levanta o ÚLTIMO após as tentativas."""
    from termometro.annotate import client as client_mod

    chamadas = {"n": 0}

    class RateLimitError(Exception):
        pass

    def _fake_429(*a, **k):
        chamadas["n"] += 1
        if chamadas["n"] < 3:
            raise RateLimitError("429 upstream")
        return client_mod.judge_one(*a, **k)

    esperas: list[float] = []
    monkeypatch.setattr(client_mod.judge_one.__globals__["time"], "sleep", esperas.append)
    fake = type("F", (), {})()

    # (1) transitório: 2×429 depois sucesso — o helper NÃO deve reler judge_one
    # com o mesmo contador; usa um judge_one falso direto:
    seq = iter([RateLimitError("429"), RateLimitError("429"), "ok"])
    def _fake_judge_one(client, cfg, prompt, hint=None):
        r = next(seq)
        if isinstance(r, Exception):
            raise r
        return r, {}
    monkeypatch.setattr(client_mod, "judge_one", _fake_judge_one)
    monkeypatch.setattr(
        client_mod.judge_one_with_rate_limit_retry.__globals__["time"],
        "sleep",
        lambda s: esperas.append(s),
    )
    resultado = client_mod.judge_one_with_rate_limit_retry(fake, None, ("i", "s"))
    assert resultado == ("ok", {})
    assert len(esperas) == 2  # backoff só entre as falhas

    # (2) erro que NÃO é 429 propaga imediatamente
    def _fake_valor(client, cfg, prompt, hint=None):
        raise ValueError("parse feio")

    monkeypatch.setattr(client_mod, "judge_one", _fake_valor)
    try:
        client_mod.judge_one_with_rate_limit_retry(fake, None, ("i", "s"))
        raise SystemExit("deveria ter propagado ValueError")
    except ValueError:
        pass

    # (3) 429 persistente: esgota tentativas e levanta o último
    def _fake_sempre_429(client, cfg, prompt, hint=None):
        raise RateLimitError("429 sempre")

    monkeypatch.setattr(client_mod, "judge_one", _fake_sempre_429)
    try:
        client_mod.judge_one_with_rate_limit_retry(
            fake, None, ("i", "s"), tentativas=3
        )
        raise SystemExit("deveria ter esgotado")
    except RateLimitError:
        pass
