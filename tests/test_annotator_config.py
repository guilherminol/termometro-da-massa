"""Fundação do anotador (03-01, PIPE-04): config pydantic + Settings/Paths.

Cobertura do task tdd=true do 03-01 (escrito ANTES da implementação — ciclo
RED→GREEN): load feliz do annotator.yaml (todos os campos do contrato), chave
ausente → ValueError nomeando, YAML quebrado → ValueError legível,
MentionJudgment rejeitando label fora do Literal e confidence fora de [0,1],
cost_cap_usd <= 0 rejeitado, transport fora de {decisions, chat} rejeitado,
Settings.openrouter_api_key presente com repr redigido (T-01-01) e
Paths.data_gold construindo base/data/gold. Zero rede — só pydantic + YAML.
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): padrão do repo — garantir
# UTF-8 no processo inteiro, no import do módulo.
os.environ.setdefault("PYTHONUTF8", "1")

from pathlib import Path  # noqa: E402  (após o setdefault de PYTHONUTF8)

import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from termometro.annotate.schema import (  # noqa: E402
    AnnotatorConfig,
    MentionJudgment,
    load_annotator_config,
)
from termometro.config import get_paths, get_settings  # noqa: E402

# Os 6 valores do contrato do annotator.yaml (03-01; tupla CONGELADA COM
# RESSALVA pela decisão D-35 do dono em 2026-09-29: google/gemini-2.5-flash-
# lite @ v4 via transporte chat — melhor κ medido 0.5414 global após a escada
# de 4 tentativas; google/gemini-2.5-flash permanece o degrau de upgrade não-
# trialado documentado no fallback_model_id).
CONTRACT = {
    "model_id": "google/gemini-2.5-flash-lite",
    "model_version": "google/gemini-2.5-flash-lite",
    "transport": "chat",
    "fallback_model_id": "google/gemini-2.5-flash",
    "prompt_version": "v4",
    "cost_cap_usd": 0.50,
}

YAML_VALIDO = """\
model_id: {model_id}
model_version: {model_version}
transport: {transport}
fallback_model_id: {fallback_model_id}
prompt_version: {prompt_version}
cost_cap_usd: {cost_cap_usd}
""".format(**CONTRACT)


def _escreve_yaml(path: Path, texto: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(texto, encoding="utf-8")
    return path


@pytest.fixture
def annotator_yaml(tmp_path) -> Path:
    return _escreve_yaml(tmp_path / "configs" / "annotator.yaml", YAML_VALIDO)


# --- load feliz ----------------------------------------------------------------


def test_load_feliz_devolve_todos_os_campos(annotator_yaml):
    cfg = load_annotator_config(annotator_yaml)
    assert cfg.model_id == CONTRACT["model_id"]
    assert cfg.model_version == CONTRACT["model_version"]
    assert cfg.transport == CONTRACT["transport"]
    assert cfg.fallback_model_id == CONTRACT["fallback_model_id"]
    assert cfg.prompt_version == CONTRACT["prompt_version"]
    assert cfg.cost_cap_usd == CONTRACT["cost_cap_usd"]


def test_load_yaml_real_do_repo_tem_os_valores_do_contrato():
    """O annotator.yaml do repo (não o de tmp) carrega o contrato do 03-01 —
    a tupla model_id+prompt_version nasce AQUI (chave do cache silver D-24).
    Gate D-35 FECHADO pelo dono (2026-09-29, aceitar-ressalva): o gate κ
    falhou 4x na escada (jev-1.13 v2 0.4685 → v3 0.4698; gemini-2.5-flash-
    lite v4 0.5414 → v5 0.5370) — a tupla CONGELADA é a de melhor κ medido,
    google/gemini-2.5-flash-lite via transporte chat com prompt v4; o trial
    v5 não foi congelado (cache preservado em .bak-...@v5) e a checagem
    out-of-sample é a auditoria RIGOR-05 (03-06)."""
    cfg = load_annotator_config()
    assert cfg.model_id == "google/gemini-2.5-flash-lite"
    assert cfg.model_version == "google/gemini-2.5-flash-lite"
    assert cfg.transport == "chat"
    assert cfg.fallback_model_id == "google/gemini-2.5-flash"
    # v4 CONGELADA (dono, 2026-09-29 — aceitar-ressalva): instruções v3
    # adaptadas ao transporte chat + emenda D-38; o trial v5 resta como
    # histórico no cabeçalho do annotator.yaml (nunca apagar tentativas).
    assert cfg.prompt_version == "v4"
    assert cfg.cost_cap_usd == 0.50


# --- contrato do loader (replicado de aliases._load_yaml_config) ---------------


def test_chave_ausente_levanta_valueerror_nomeando(tmp_path):
    yaml_sem_model_version = "\n".join(
        linha
        for linha in YAML_VALIDO.splitlines()
        if not linha.startswith("model_version:")
    )
    p = _escreve_yaml(tmp_path / "configs" / "annotator.yaml", yaml_sem_model_version)
    with pytest.raises(ValueError, match="model_version"):
        load_annotator_config(p)


def test_yaml_quebrado_levanta_valueerror_legivel(tmp_path):
    p = _escreve_yaml(
        tmp_path / "configs" / "annotator.yaml",
        "model_id: [sem fechar\n  o fluxo: {",
    )
    with pytest.raises(ValueError, match="annotator.yaml inválido"):
        load_annotator_config(p)


def test_raiz_nao_mapeamento_levanta_valueerror(tmp_path):
    p = _escreve_yaml(tmp_path / "configs" / "annotator.yaml", "- só uma lista\n")
    with pytest.raises(ValueError, match="mapeamento"):
        load_annotator_config(p)


# --- MentionJudgment (saída do LLM — entrada não-confiável) --------------------


def test_mention_judgment_aceita_julgamento_valido():
    j = MentionJudgment.model_validate({"label": "neutro", "confidence": 0.9})
    assert j.label == "neutro"
    assert j.confidence == 0.9
    # Transporte decisions (jev-1.13) devolve resposta TIPADA sem texto livre —
    # justificativa nasce vazia; o fallback chat do D-35 é quem a preenche.
    assert j.justificativa == ""


def test_mention_judgment_rejeita_label_fora_do_literal():
    with pytest.raises(ValidationError):
        MentionJudgment.model_validate({"label": "muito_bom", "confidence": 0.9})


@pytest.mark.parametrize("confidence", [-0.1, 1.01, 2.0])
def test_mention_judgment_rejeita_confidence_fora_de_0_1(confidence):
    with pytest.raises(ValidationError):
        MentionJudgment.model_validate({"label": "positivo", "confidence": confidence})


# --- AnnotatorConfig (validações de campo) --------------------------------------


@pytest.mark.parametrize("cap", [0, -0.5])
def test_cost_cap_usd_maior_que_zero(cap):
    with pytest.raises(ValidationError):
        AnnotatorConfig.model_validate({**CONTRACT, "cost_cap_usd": cap})


def test_transport_fora_de_decisions_chat_rejeitado():
    with pytest.raises(ValidationError):
        AnnotatorConfig.model_validate({**CONTRACT, "transport": "graphql"})


# --- Settings (T-01-01) e Paths (staged dir do gold) ----------------------------


def test_settings_tem_openrouter_api_key_e_repr_redigido():
    s = get_settings()
    assert hasattr(s, "openrouter_api_key"), "Settings.openrouter_api_key ausente"
    assert repr(s) == "Settings(***redacted***)"
    assert str(s) == "Settings(***redacted***)"


def test_paths_data_gold_constrói_base_data_gold(tmp_path):
    p = get_paths(tmp_path)
    assert p.data_gold == tmp_path / "data" / "gold"


def test_fixture_paths_do_conftest_tem_data_gold(paths):
    assert paths.data_gold == paths.root / "data" / "gold"
