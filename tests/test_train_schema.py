"""Contrato do treino (04-02, PIPE-05): configs/train.yaml validado por
pydantic ANTES de qualquer uso — mold tests/test_annotator_config.py (03-01).

Cobertura do task tdd=true do 04-02 (escrito ANTES da implementação — ciclo
RED→GREEN): load feliz do train.yaml sintético (todos os campos do contrato),
load do YAML REAL do repo (valores pinados: model_version
bertimbau-base-ft-silver-v1, base_model neuralmind/bert-base-portuguese-cased,
seed_treino 20261103 == SEED_TREINO do split — uma única fonte de verdade de
seed; fator_cap 1.3; max_len 128; bloco hparams completo), chave ausente →
ValueError nomeando, YAML quebrado → ValueError legível, raiz não-mapeamento →
ValueError, save_steps não-múltiplo de eval_steps → ValueError (contrato do
Trainer), fator_cap fora de [1.0, 2.0] → ValidationError, test_size_grupo fora
de (0, 1) → ValidationError, max_len fora de [32, 512] → ValidationError,
model_version sem espaço/separador (vira DIRETÓRIO em data/models/ — mitigação
de path traversal, mold SLUG_RE), batches/patience >= 1, Paths.data_models/
data_predictions resolvendo data/models e data/predictions e fixture paths do
conftest com os campos novos. Zero rede — só pydantic + YAML.
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): padrão do repo — garantir
# UTF-8 no processo inteiro, no import do módulo.
os.environ.setdefault("PYTHONUTF8", "1")

from pathlib import Path  # noqa: E402  (após o setdefault de PYTHONUTF8)

import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from termometro.config import get_paths  # noqa: E402
from termometro.train.schema import (  # noqa: E402
    HParams,
    TrainConfig,
    load_train_config,
)
from termometro.train.split import SEED_TREINO  # noqa: E402

# Os valores do contrato do train.yaml (04-02; hparams canônicos do Pattern 3
# da pesquisa — o YAML REAL do repo carrega EXATAMENTE estes valores).
CONTRACT = {
    "model_version": "bertimbau-base-ft-silver-v1",
    "base_model": "neuralmind/bert-base-portuguese-cased",
    "seed_treino": 20261103,
    "fator_cap": 1.3,
    "test_size_grupo": 0.25,
    "max_len": 128,
    "learning_rate": "2.0e-05",
    "num_train_epochs": 4,
    "per_device_train_batch_size": 16,
    "per_device_eval_batch_size": 32,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "fp16": "true",
    "eval_steps": 50,
    "save_steps": 50,
    "save_total_limit": 3,
    "early_stopping_patience": 3,
}

YAML_VALIDO = """\
model_version: {model_version}
base_model: {base_model}
seed_treino: {seed_treino}
fator_cap: {fator_cap}
test_size_grupo: {test_size_grupo}
max_len: {max_len}
hparams:
  learning_rate: {learning_rate}
  num_train_epochs: {num_train_epochs}
  per_device_train_batch_size: {per_device_train_batch_size}
  per_device_eval_batch_size: {per_device_eval_batch_size}
  weight_decay: {weight_decay}
  warmup_ratio: {warmup_ratio}
  fp16: {fp16}
  eval_steps: {eval_steps}
  save_steps: {save_steps}
  save_total_limit: {save_total_limit}
  early_stopping_patience: {early_stopping_patience}
""".format(**CONTRACT)


def _escreve_yaml(path: Path, texto: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(texto, encoding="utf-8")
    return path


@pytest.fixture
def train_yaml(tmp_path) -> Path:
    return _escreve_yaml(tmp_path / "configs" / "train.yaml", YAML_VALIDO)


# --- load feliz ----------------------------------------------------------------


def test_load_feliz_devolve_todos_os_campos(train_yaml):
    cfg = load_train_config(train_yaml)
    assert cfg.model_version == CONTRACT["model_version"]
    assert cfg.base_model == CONTRACT["base_model"]
    assert cfg.seed_treino == CONTRACT["seed_treino"]
    assert cfg.fator_cap == pytest.approx(CONTRACT["fator_cap"])
    assert cfg.test_size_grupo == pytest.approx(CONTRACT["test_size_grupo"])
    assert cfg.max_len == CONTRACT["max_len"]
    hp = cfg.hparams
    assert hp.learning_rate == pytest.approx(2.0e-05)
    assert hp.num_train_epochs == 4
    assert hp.per_device_train_batch_size == 16
    assert hp.per_device_eval_batch_size == 32
    assert hp.weight_decay == pytest.approx(0.01)
    assert hp.warmup_ratio == pytest.approx(0.1)
    assert hp.fp16 is True
    assert hp.eval_steps == 50
    assert hp.save_steps == 50
    assert hp.save_total_limit == 3
    assert hp.early_stopping_patience == 3


def test_load_yaml_real_do_repo_tem_os_valores_do_contrato():
    """O train.yaml do repo (não o de tmp) carrega o contrato do 04-02 — a
    seed, o fator_cap e os hparams que o builder, o notebook e o artefato
    consomem nascem AQUI, numa única fonte de verdade pydantic-validada."""
    cfg = load_train_config()
    assert cfg.model_version == "bertimbau-base-ft-silver-v1"
    assert cfg.base_model == "neuralmind/bert-base-portuguese-cased"
    assert cfg.seed_treino == 20261103
    assert cfg.fator_cap == pytest.approx(1.3)
    assert cfg.test_size_grupo == pytest.approx(0.25)
    assert cfg.max_len == 128
    assert cfg.hparams.learning_rate == pytest.approx(2.0e-05)
    assert cfg.hparams.num_train_epochs == 4
    assert cfg.hparams.fp16 is True


def test_seed_do_config_e_a_constante_do_split():
    """seed_treino do YAML real == SEED_TREINO do train.split (04-01) — UMA
    única fonte de verdade de seed: o builder consome a do config e o split
    declarou a constante; divergência quebraria o determinismo auditável."""
    cfg = load_train_config()
    assert cfg.seed_treino == SEED_TREINO


# --- contrato do loader (replicado de annotate/schema.py) ----------------------


def test_chave_ausente_levanta_valueerror_nomeando(tmp_path):
    yaml_sem_model_version = "\n".join(
        linha
        for linha in YAML_VALIDO.splitlines()
        if not linha.startswith("model_version:")
    )
    p = _escreve_yaml(tmp_path / "configs" / "train.yaml", yaml_sem_model_version)
    with pytest.raises(ValueError, match="model_version"):
        load_train_config(p)


def test_yaml_quebrado_levanta_valueerror_legivel(tmp_path):
    p = _escreve_yaml(
        tmp_path / "configs" / "train.yaml",
        "model_version: [sem fechar\n  o fluxo: {",
    )
    with pytest.raises(ValueError, match="train.yaml inválido"):
        load_train_config(p)


def test_raiz_nao_mapeamento_levanta_valueerror(tmp_path):
    p = _escreve_yaml(tmp_path / "configs" / "train.yaml", "- só uma lista\n")
    with pytest.raises(ValueError, match="mapeamento"):
        load_train_config(p)


# --- HParams: consistência do Trainer + constraints ----------------------------


def test_save_steps_nao_multiplo_de_eval_steps_levanta_valueerror(tmp_path):
    """save_steps DEVE ser múltiplo de eval_steps quando ambos em steps (docs
    do Trainer) — violação de consistência levanta ValueError na validação,
    cedo na máquina local e não tarde no Colab."""
    yaml_ruim = YAML_VALIDO.replace("save_steps: 50", "save_steps: 37")
    p = _escreve_yaml(tmp_path / "configs" / "train.yaml", yaml_ruim)
    with pytest.raises(ValueError, match="save_steps"):
        load_train_config(p)


@pytest.mark.parametrize("fator", [0.99, 3.0])
def test_fator_cap_fora_da_faixa_1_2_rejeitado(fator):
    with pytest.raises(ValidationError):
        TrainConfig.model_validate({**CONTRACT, "fator_cap": fator, "hparams": _hp()})


@pytest.mark.parametrize("ts", [0.0, 1.0, -0.1])
def test_test_size_grupo_fora_de_0_1_rejeitado(ts):
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(
            {**CONTRACT, "test_size_grupo": ts, "hparams": _hp()}
        )


@pytest.mark.parametrize("ml", [16, 1024])
def test_max_len_fora_da_faixa_32_512_rejeitado(ml):
    with pytest.raises(ValidationError):
        TrainConfig.model_validate({**CONTRACT, "max_len": ml, "hparams": _hp()})


@pytest.mark.parametrize("mv", ["bertimbau base", "a/b", "..", "v1\\ft"])
def test_model_version_rejeita_espaco_e_separador_de_caminho(mv):
    """model_version vira DIRETÓRIO em data/models/<model_version> — sem
    espaço e sem separador de caminho (mitigação de path traversal, mold
    SLUG_RE de config.py)."""
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(
            {**CONTRACT, "model_version": mv, "hparams": _hp()}
        )


@pytest.mark.parametrize(
    "campo", ["num_train_epochs", "per_device_train_batch_size",
              "per_device_eval_batch_size", "early_stopping_patience"]
)
def test_hparams_rejeita_valores_menores_que_1(campo):
    hp_ruim = _hp()
    hp_ruim[campo] = 0
    with pytest.raises(ValidationError):
        HParams.model_validate(hp_ruim)


def _hp() -> dict:
    """Bloco hparams válido do contrato — injetável nos testes de TrainConfig."""
    return {
        "learning_rate": 2.0e-05,
        "num_train_epochs": 4,
        "per_device_train_batch_size": 16,
        "per_device_eval_batch_size": 32,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "fp16": True,
        "eval_steps": 50,
        "save_steps": 50,
        "save_total_limit": 3,
        "early_stopping_patience": 3,
    }


# --- Paths: data_models + data_predictions (e fixture do conftest) -------------


def test_get_paths_data_models_e_data_predictions(tmp_path):
    p = get_paths(tmp_path)
    assert p.data_models == tmp_path / "data" / "models"
    assert p.data_predictions == tmp_path / "data" / "predictions"


def test_fixture_paths_do_conftest_tem_os_campos_novos(paths):
    """A fixture `paths` de tests/conftest.py compila com os 2 campos novos —
    a extensão do dataclass frozen NÃO pode quebrar nenhum teste existente."""
    assert paths.data_models == paths.root / "data" / "models"
    assert paths.data_predictions == paths.root / "data" / "predictions"
