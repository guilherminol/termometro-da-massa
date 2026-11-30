"""Config do anotador: modelos pydantic + loader validado (03-01, PIPE-04).

`configs/annotator.yaml` valida com pydantic ANTES de qualquer uso — mesmo
contrato de `_load_yaml_config` (aliases.py:149-168, que replicou load_matches
do COLETA-04): `yaml.safe_load` UTF-8 → raiz deve ser mapeamento → chave
obrigatória ausente levanta `ValueError` nomeando a ausente. O contrato é
REPLICADO aqui (não importado do privado de aliases), como o próprio aliases
replicou load_matches.

`MentionJudgment` é a saída do LLM — ENTRADA NÃO-CONFIÁVEL: qualquer payload
fora do schema levanta `pydantic.ValidationError` e NENHUM rótulo nasce sem
validação (D-6/PIPE-04). `AnnotatorConfig` carrega a tupla `model_id` +
`prompt_version` — a chave do cache silver (D-24) nasce AQUI — e o pin
`model_version`, a versão datada DEVOLVIDA pelo provedor e AFIRMADA em toda
resposta (drift do provedor falha alto; nunca re-rotula silenciosamente).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

from pathlib import Path  # noqa: E402  (após o setdefault de PYTHONUTF8)
from typing import Literal  # noqa: E402

import yaml  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from termometro.config import get_paths  # noqa: E402

# As 3 classes de sentimento por menção (D-26, canon SemEval-2014 ABSA) —
# Literal FECHADO: classe nova só entra com emenda às diretrizes de anotação.
Label = Literal["positivo", "neutro", "negativo"]

# Chaves obrigatórias no nível raiz do annotator.yaml (contrato do 03-01).
ANNOTATOR_YAML_KEYS = (
    "model_id",
    "model_version",
    "transport",
    "fallback_model_id",
    "prompt_version",
    "cost_cap_usd",
)


class MentionJudgment(BaseModel):
    """Julgamento de UMA menção (3 classes D-26; julgamento POR MENÇÃO).

    Flat de propósito (Literal → enum, sem opcionais aninhados) — máxima
    compatibilidade com strict mode do transporte chat (fallback D-35).

    `justificativa` tem default vazio PORQUE o transporte decisions
    (typesafe/jev-1.13 via OpenRouter Decisions API alpha — diretriz do dono
    2026-09-21) devolve resposta TIPADA sem texto livre: o modelo não gera
    justificativa; o fallback chat do D-35 é quem a preenche.
    """

    label: Label
    confidence: float = Field(ge=0.0, le=1.0)
    justificativa: str = Field(default="", max_length=200)


class AnnotatorConfig(BaseModel):
    """Raiz do annotator.yaml — contrato do anotador silver (03-01).

    - `model_id`: id usado NO REQUEST (ex.: typesafe/jev-1.13) — componente da
      tupla do cache silver D-24 junto com `prompt_version`.
    - `model_version`: versão datada PINADA do provedor (ex.:
      typesafe/jev-1.13-20260917, devolvida no probe vivo de 2026-09-21) —
      afirmada em toda resposta; resposta com model diferente falha ALTO
      (drift do provedor nunca re-rotula silenciosamente sob a mesma tupla).
    - `transport`: roteamento do client — "decisions" (trial jev-1.13) ou
      "chat" (fallback D-35, envelope 03-AI-SPEC §3).
    - `fallback_model_id`: caminho D-35 documentado
      (google/gemini-2.5-flash-lite; materializa só se o gate κ falhar).
    - `cost_cap_usd`: teto de custo por run (guardrail online do runner).
    """

    model_id: str
    model_version: str
    transport: Literal["decisions", "chat"] = "decisions"
    fallback_model_id: str = ""
    prompt_version: str
    cost_cap_usd: float = Field(gt=0)


def _load_yaml_config(path: Path | str | None, nome: str, chaves: tuple[str, ...]):
    """Contrato load_matches/aliases._load_yaml_config replicado.

    safe_load UTF-8 → checagem estrutural: raiz deve ser mapeamento YAML;
    `chaves` são obrigatórias no nível raiz — ausência levanta `ValueError`
    nomeando a chave (erro de configuração legível, não KeyError cru).
    """
    p = Path(path) if path is not None else get_paths().configs / f"{nome}.yaml"
    text = Path(p).read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:  # pragma: no cover — YAML quebrado é erro de edição
        raise ValueError(f"{nome}.yaml inválido (erro de sintaxe YAML): {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{nome}.yaml inválido: raiz deve ser um mapeamento YAML")
    ausentes = [chave for chave in chaves if chave not in data]
    if ausentes:
        raise ValueError(
            f"{nome}.yaml inválido: chave(s) obrigatória(s) {ausentes} ausente(s)"
        )
    return data


def load_annotator_config(path: Path | str | None = None) -> AnnotatorConfig:
    """Lê e valida o annotator.yaml com pydantic — ANTES de qualquer uso (03-01).

    Replicação exata do contrato de `_load_yaml_config` (aliases.py:149-168).
    Default: `get_paths().configs / "annotator.yaml"`. Toda chamada do anotador
    consome ESTA config — a tupla model_id+prompt_version (chave do cache
    silver D-24) e o pin model_version nascem aqui.
    """
    data = _load_yaml_config(path, "annotator", ANNOTATOR_YAML_KEYS)
    return AnnotatorConfig.model_validate(data)
