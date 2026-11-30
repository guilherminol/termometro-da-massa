"""Cliente do anotador: transporte decisions (trial jev-1.13) + chat (fallback
D-35) — 03-01, PIPE-04.

Contratos (molde `collect/cache.py`):
- O cliente é INJETÁVEL (parâmetro `client` de judge_one/probe_one): o falso
  dos testes expõe a MESMA interface do transporte real — trocar um pelo outro
  não muda arquitetura. Zero rede nos testes.
- `build_client` RECUSA `settings.openrouter_api_key` vazio ANTES de qualquer
  construção/chamada (exceção própria, mold `MissingCapError`), citando o
  .env e o gate da Task 1 — e NUNCA ecoa o valor da chave (T-01-01).
- Transporte "decisions" (padrão, typesafe/jev-1.13 via OpenRouter Decisions
  API alpha — diretriz do dono 2026-09-21): cliente HTTP stdlib
  `urllib.request` (ZERO dependência nova; httpx/requests NÃO estão no
  uv.lock; o SDK openai não expõe endpoints alpha). Os retries embutidos do
  SDK NÃO se aplicam a este endpoint — retry manual simples de transporte
  (max_retries tentativas com backoff curto; tenacity continua REJEITADO —
  decisão documentada no SUMMARY do 03-01). O request carrega APENAS
  model/state/questions: NO transporte decisions NÃO existe knob de
  privacidade por request — o controle D-33 é o toggle CONTA-WIDE "Enable
  providers that may train on inputs" OFF (gate Wave 0, satisfeito pelo dono
  em 2026-09-21).
- Transporte "chat" (fallback D-35 — google/gemini-2.5-flash-lite): SDK
  `openai` com base_url do OpenRouter e o envelope EXATO do 03-AI-SPEC §3 —
  temperature=0, max_tokens=200, response_format json_schema strict de
  MentionJudgment e extra_body={"provider": {"require_parameters": True,
  "data_collection": "deny"}} EM 100% DAS CHAMADAS (kwarg `provider` direto
  levanta TypeError — Pitfall 1; vai de extra_body).
- Resposta: parse JSON → AFIRMA response["model"] == cfg.model_version (drift
  do provedor falha ALTO — nunca re-rotula silenciosamente sob a mesma tupla)
  → answers["sentimento"] validado (type == "choice", choice ∈ Literal) →
  MentionJudgment. Payload inválido levanta ValidationError do pydantic — o
  runner do 03-03 é quem decide retry de aplicação.
- NUNCA logar api_key nem o objeto Settings (T-01-01): __repr__ redigido.
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import json  # noqa: E402  (após o setdefault de PYTHONUTF8)
import time  # noqa: E402
import urllib.error  # noqa: E402
import urllib.request  # noqa: E402
from typing import Literal  # noqa: E402

from pydantic import BaseModel, Field  # noqa: E402

from termometro.annotate.prompt import CLASS_CRITERIA  # noqa: E402
from termometro.annotate.schema import (  # noqa: E402
    Label,
    MentionJudgment,
)
from termometro.config import get_settings  # noqa: E402

# Endpoint ALPHA do OpenRouter Decisions API (probeado ao vivo pelo dono em
# 2026-09-21 — risco alpha mitigado pelo pin de model_version afirmado por
# resposta e pelo fallback chat documentado no D-35).
DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
CHAT_BASE_URL = "https://openrouter.ai/api/v1"

# Hint corretivo do retry de APLICAÇÃO (AI-SPEC §4b: 1 retry com hint no user
# message, cobre texto livre apesar do response_format). O runner do 03-03 é
# quem decide quando usá-lo — nunca altera o template congelado das
# instructions (o hash do template permanece válido).
RETRY_HINT = "Return ONLY JSON matching the schema; no markdown fences"


class MissingApiKeyError(ValueError):
    """settings.openrouter_api_key vazio — recusado ANTES de qualquer chamada."""


class ModelVersionDriftError(ValueError):
    """Resposta com model != cfg.model_version — falha ALTO antes de qualquer
    rótulo: o provedor trocou a versão sob a mesma tupla do cache (D-24)."""


class _DecisionsAnswer(BaseModel):
    """Uma resposta tipada da questão `choice` do Decisions API.

    A validação AQUI é o que garante "nenhum rótulo nasce sem validação":
    answers ausente (validação de {}), type != "choice" ou choice fora do
    Literal levantam `pydantic.ValidationError` — o runner do 03-03 decide
    retry de aplicação (1 retry com hint, pendente na 2ª falha).
    """

    type: Literal["choice"]
    choice: Label
    confidence: float = Field(ge=0.0, le=1.0)


class _ChatRawJudgment(BaseModel):
    """Resposta crua do transporte chat ANTES do cap de justificativa.

    Pitfall 2 do AI-SPEC (strict não é garantia universal — o enforcement de
    maxLength varia por provider): o Gemini via OpenRouter pode devolver
    justificativa > 200 chars apesar do json_schema declarar maxLength —
    validar MentionJudgment direto derrubaria o julgamento INTEIRO (label e
    confidence válidos viram pendente eterno; caso real 99fa6ecca905983a do
    piloto v4, 4 falhas seguidas). O parse AQUI é estrito no que importa
    (label ∈ Literal, confidence ∈ [0,1] — ValidationError se o provider
    furar) e leniente só no campo livre de texto; o cap determinístico
    justificativa[:200] reconstrói o MentionJudgment com o contrato de
    cache/relatório preservado.
    """

    label: Label
    confidence: float = Field(ge=0.0, le=1.0)
    justificativa: str = Field(default="", max_length=10_000)


class OpenRouterClient:
    """Transporte do anotador — decisions (stdlib) + chat (SDK openai lazy).

    Mantém a api_key PRIVADA (nunca em repr/log — T-01-01). O transporte chat
    importa o SDK openai SÓ no caminho real (mold cli.py:699-710 — import
    real só no caminho real).
    """

    def __init__(self, api_key: str, timeout: float = 60.0, max_retries: int = 2):
        self._api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self._chat_ns = None

    def __repr__(self) -> str:  # pragma: no cover — defesa estrutural (T-01-01)
        return "OpenRouterClient(***redacted***)"

    def decisions(self, body: dict) -> dict:
        """POST JSON ao Decisions API alpha com retry manual de transporte.

        Retry simples: max_retries tentativas com backoff curto em erro de
        TRANSPORTE (URLError/HTTPError/timeout). Falha de aplicação (resposta
        200 malformada) NUNCA é re-tentada aqui — é do runner (03-03).
        """
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            request = urllib.request.Request(
                DECISIONS_URL,
                data=data,
                method="POST",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last_error = e
                if attempt < self.max_retries:
                    time.sleep(min(2 * attempt, 5))  # backoff curto: 2s, 4s…
        raise RuntimeError(
            f"transporte decisions falhou após {self.max_retries} tentativa(s) "
            f"em {DECISIONS_URL}: {type(last_error).__name__}"
        ) from last_error

    @property
    def chat(self):
        """Namespace chat.completions do SDK openai apontado ao OpenRouter.

        Import real só no caminho real — os testes do transporte chat injetam
        um falso com a MESMA interface (client.chat.completions.create).
        """
        if self._chat_ns is None:
            from openai import OpenAI  # import real só no caminho real

            sdk_client = OpenAI(
                base_url=CHAT_BASE_URL,
                api_key=self._api_key,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
            self._chat_ns = sdk_client.chat
        return self._chat_ns


def build_client(
    settings, timeout: float = 60.0, max_retries: int = 2
) -> OpenRouterClient:
    """Constrói o cliente do anotador a partir do Settings — recusa ANTES.

    Chave ausente/vazia levanta `MissingApiKeyError` citando o .env e o gate
    da Task 1 (Wave 0) — sem ecoar o valor (T-01-01). NUNCA dar log/repr do
    Settings inteiro.
    """
    api_key = getattr(settings, "openrouter_api_key", "")
    if not api_key:
        raise MissingApiKeyError(
            "OPENROUTER_API_KEY ausente/vazia — configure a chave no .env "
            "(gate Wave 0 da Task 1: conta OpenRouter com billing pré-pago e "
            "toggle conta-wide de treino OFF, D-33) antes de qualquer chamada "
            "do anotador; o valor da chave nunca é impresso (T-01-01)"
        )
    return OpenRouterClient(api_key, timeout=timeout, max_retries=max_retries)


def _corpo_decisions(instructions: str, state: str, cfg) -> dict:
    """Corpo EXATO do request decisions: APENAS model/state/questions.

    Sem knob de privacidade por request — o controle D-33 no transporte
    decisions é o toggle CONTA-WIDE (registro do gate da Task 1). Os criteria
    das 3 classes vêm de prompt.CLASS_CRITERIA (fonte única D-26).
    """
    return {
        "model": cfg.model_id,
        "state": state,
        "questions": {
            "sentimento": {
                "type": "choice",
                "instructions": instructions,
                "criteria": dict(CLASS_CRITERIA),
            }
        },
    }


def _afirma_model_version(model_resposta, cfg) -> None:
    """Drift do provedor falha ALTO — resposta com model != model_version
    NUNCA vira rótulo (nunca re-rotula silenciosamente sob a mesma tupla)."""
    if model_resposta != cfg.model_version:
        raise ModelVersionDriftError(
            f"resposta do provedor com model '{model_resposta}' != "
            f"model_version pinada '{cfg.model_version}' (configs/"
            "annotator.yaml) — drift do provedor falha alto antes de qualquer "
            "rótulo; atualize o pin e re-pilote do zero (cache MISS garantido)"
        )


def _usage_decisions(resp: dict) -> dict:
    usage = resp.get("usage") or {}
    return {
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "cost": usage.get("cost"),
    }


def judge_one(client, cfg, prompt, hint=None) -> tuple[MentionJudgment, dict]:
    """UM julgamento por menção — prompt (instructions, state) → (judgment, usage).

    Roteia pelo cfg.transport:
    - "decisions": POST via client.decisions(corpo) → afirma model_version →
      valida answers["sentimento"] (type "choice", choice ∈ Literal) →
      MentionJudgment(label, confidence, justificativa="") — resposta tipada
      não traz texto livre.
    - "chat" (fallback D-35): client.chat.completions.create com o envelope
      EXATO do AI-SPEC §3 — temperature=0, max_tokens=200, response_format
      json_schema strict e extra_body.provider (require_parameters +
      data_collection "deny") em 100% das chamadas — parse com
      model_validate_json.
    `hint` (opcional — retry de aplicação AI-SPEC §4b; o runner do 03-03
    decide quando usá-lo): anexado ao user message/state, NUNCA às
    instructions (o template congelado e seu hash ficam intactos).
    Payload inválido propaga ValidationError do pydantic (o runner do 03-03
    é quem decide retry de aplicação). Nunca loga api_key/Settings (T-01-01).
    """
    instructions, state = prompt[0], prompt[1]
    if hint:
        state = f"{state}\n\n{hint}"
    if cfg.transport == "decisions":
        resp = client.decisions(_corpo_decisions(instructions, state, cfg))
        _afirma_model_version(resp.get("model"), cfg)
        answer = (resp.get("answers") or {}).get("sentimento")
        parsed = _DecisionsAnswer.model_validate(answer)
        judgment = MentionJudgment(
            label=parsed.choice, confidence=parsed.confidence, justificativa=""
        )
        return judgment, _usage_decisions(resp)

    # Transporte chat — fallback D-35 (envelope 03-AI-SPEC §3). As chaves
    # OR-specific vão de extra_body (kwarg direto levanta TypeError — Pitfall 1).
    response = client.chat.completions.create(
        model=cfg.model_id,
        temperature=0,  # anotador determinístico
        max_tokens=200,  # label + confidence + justificativa curta — nunca unbounded
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": state},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "mention_judgment",
                "strict": True,
                "schema": MentionJudgment.model_json_schema(),
            },
        },
        # D-33 no transporte chat: exclui providers que treinam com input, em
        # 100% das chamadas (assert em teste com client falso).
        extra_body={
            "provider": {
                "require_parameters": True,
                "data_collection": "deny",
            },
        },
    )
    _afirma_model_version(getattr(response, "model", None), cfg)
    # Pitfall 2: parse leniente no campo livre + cap determinístico — a
    # justificativa > 200 chars do provider NUNCA invalida label/confidence.
    raw = _ChatRawJudgment.model_validate_json(response.choices[0].message.content)
    judgment = MentionJudgment(
        label=raw.label,
        confidence=raw.confidence,
        justificativa=raw.justificativa[:200],
    )
    usage_resp = getattr(response, "usage", None)
    usage = {
        "input_tokens": getattr(usage_resp, "prompt_tokens", None),
        "output_tokens": getattr(usage_resp, "completion_tokens", None),
        "cost": getattr(usage_resp, "cost", None),
    }
    return judgment, usage


def judge_one_with_rate_limit_retry(
    client, cfg, prompt, hint=None, tentativas: int = 6
) -> tuple[MentionJudgment, dict]:
    """judge_one com backoff para 429 do pool upstream do provedor.

    Em 2026-11-03 o pool compartilhado do google/gemini-2.5-flash-lite no
    OpenRouter congestionou (RateLimitError 429 "temporarily rate-limited
    upstream", rajada de minutos) e derrubava o runner silver a cada ~15
    chamadas — o cache-first retomava, mas a maratona de restarts não escala
    para ~2.7k menções pendentes. Chamada 429 é RECUSADA antes do provedor:
    custo zero, nada a ledgerar; o retry é transparente para o contrato
    (label pago continua persistido na hora pelo runner).

    Backoff exponencial 15s→120s, `tentativas` vezes; esgotadas, o ÚLTIMO
    429 propaga (o caller decide abortar — FailureRate/cap continuam valendo).
    Detecção por NOME da exceção (`RateLimitError`) e não por import do SDK:
    o openai é dependência LAZY do caminho real (mold deste módulo) e os
    testes usam clientes falsos que nunca a levantam.
    """
    import time

    ultimo: Exception | None = None
    for i in range(tentativas):
        try:
            return judge_one(client, cfg, prompt, hint=hint)
        except Exception as e:  # noqa: BLE001 — discriminação por nome, logo abaixo
            if type(e).__name__ != "RateLimitError":
                raise
            ultimo = e
            if i < tentativas - 1:
                time.sleep(min(15 * (2**i), 120))
    raise ultimo  # type: ignore[misc]


def probe_one(row, settings=None, client=None) -> dict:
    """CONTRACT PRESERVADO: row de menção → dict resumo do julgamento.

    Monta o prompt (por menção), chama judge_one com a config do repo e
    devolve {label, confidence, cost, model_version} — usado pelo probe real
    desta task e reusado pelo smoke do 03-03 (internos mudam, a assinatura
    row → dict com label NÃO). `client` injetável (zero rede nos testes);
    sem client, constrói a partir de `settings` (default get_settings()).
    """
    from termometro.annotate.prompt import build_mention_prompt
    from termometro.annotate.schema import load_annotator_config

    cfg = load_annotator_config()
    if client is None:
        if settings is None:
            settings = get_settings()
        client = build_client(settings)
    prompt = build_mention_prompt(row)
    judgment, usage = judge_one(client, cfg, prompt)
    return {
        "label": judgment.label,
        "confidence": judgment.confidence,
        "cost": usage.get("cost"),
        "model_version": cfg.model_version,
    }
