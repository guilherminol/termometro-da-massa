"""Config do treino: modelos pydantic + loader validado (04-02, PIPE-05).

`configs/train.yaml` valida com pydantic ANTES de qualquer uso — mesmo
contrato de `_load_yaml_config` (annotate/schema.py:88-120, que replicou o
contrato de aliases/load_matches): `yaml.safe_load` UTF-8 → raiz deve ser
mapeamento → chave obrigatória ausente levanta `ValueError` nomeando a
ausente. O contrato é REPLICADO aqui (não importado do privado de annotate),
como o próprio annotate replicou o de aliases.

`TrainConfig` é a única fonte de verdade de seed/cap/hparams do treino:
- `seed_treino` É a constante `SEED_TREINO` de train/split.py (04-01) — a
  igualdade é pinada por teste; o builder (train/dataset.py, mesmo plano)
  consome a do config, o split declarou a constante. Trocar uma das pontas
  DEPOIS invalida o spec do dataset (mudança é EMENDA, com re-derivação dos
  artefatos — mold GOLD_SEED de sampling.py).
- `model_version` vira DIRETÓRIO em `data/models/<model_version>/` (artefato
  versionado do 04-04; Fase 5 consome por este nome, D-41 congela) — sem
  espaço e sem separador de caminho (mitigação de path traversal, mold
  SLUG_RE de config.py).
- `base_model` é o BERTimbau CASED — `do_lower_case=False` obrigatório no
  Colab (D-12..14; anti-padrão #1 do STACK: preprocessamento agressivo
  destrói sinal).
- `hparams` são os canônicos do Pattern 3 da pesquisa para dataset pequeno na
  T4 free; `save_steps` DEVE ser múltiplo de `eval_steps` quando ambos em
  steps (docs do Trainer) — a violação é validada AQUI, cedo na máquina
  local, não tarde no Colab (trust boundary configs/train.yaml → builder/
  notebook do threat model do plano).

Este módulo é Puro contrato: NENHUMA chamada de rede, NENHUM import de torch
(D-42/D-43).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import re  # noqa: E402  (após o setdefault de PYTHONUTF8)
from pathlib import Path  # noqa: E402  (após o setdefault de PYTHONUTF8)

import yaml  # noqa: E402
from pydantic import BaseModel, Field, field_validator, model_validator  # noqa: E402

from termometro.config import get_paths  # noqa: E402

# model_version vira componente de caminho (diretório do artefato em
# data/models/) — mesmo formato de slug do match_id (mitigação T-01-06).
MODEL_VERSION_RE = re.compile(r"^[a-z0-9]+([._-][a-z0-9]+)*$")

# Chaves obrigatórias no nível raiz do train.yaml (contrato do 04-02).
TRAIN_YAML_KEYS = (
    "model_version",
    "base_model",
    "seed_treino",
    "fator_cap",
    "test_size_grupo",
    "max_len",
    "hparams",
)


class HParams(BaseModel):
    """Bloco de hiperparâmetros do Trainer (Pattern 3 da pesquisa).

    Constraints honestas por campo: épocas/batches/patience >= 1 (nada de
    treino que não treina), learning_rate > 0, warmup_ratio em [0, 1] (é uma
    proporção do total de steps), save_total_limit >= 1. O validator de
    MÓDULO recusa `save_steps` não-múltiplo de `eval_steps` — contrato dos
    docs do Trainer quando eval e save são em steps; falhar tarde no Colab
    queima cota de GPU (o smoke pega, mas o schema pega ANTES).
    """

    learning_rate: float = Field(gt=0)
    num_train_epochs: int = Field(ge=1)
    per_device_train_batch_size: int = Field(ge=1)
    per_device_eval_batch_size: int = Field(ge=1)
    weight_decay: float = Field(ge=0)
    warmup_ratio: float = Field(ge=0, le=1)
    fp16: bool
    eval_steps: int = Field(ge=1)
    save_steps: int = Field(ge=1)
    save_total_limit: int = Field(ge=1)
    early_stopping_patience: int = Field(ge=1)

    @model_validator(mode="after")
    def _save_steps_multiplo_de_eval_steps(self) -> "HParams":
        if self.save_steps % self.eval_steps != 0:
            raise ValueError(
                f"hparams inválido: save_steps ({self.save_steps}) deve ser "
                f"múltiplo de eval_steps ({self.eval_steps}) quando eval e "
                "save são em steps (docs do Trainer) — validado CEDO no "
                "schema para não queimar cota de GPU do Colab tarde (T-04B "
                "trust boundary configs→notebook)"
            )
        return self


class TrainConfig(BaseModel):
    """Raiz do train.yaml — contrato de treino da Fase 4 (04-02, PIPE-05).

    - `model_version`: nome do artefato congelado (D-41 — só o gate do dono
      muda; muda a cada treino aprovado); vira DIRETÓRIO em data/models/.
    - `base_model`: modelo do HF Hub (BERTimbau cased — do_lower_case=False).
    - `seed_treino`: a seed ÚNICA do split/cap/downsample (== SEED_TREINO de
      train/split.py — pinada por teste; mudança é emenda).
    - `fator_cap`: dominante <= max(outras) × fator — faixa [1.0, 2.0] (o
      default 1.3 é o centro da faixa [1.2, 1.5] da pesquisa).
    - `test_size_grupo`: proporção de partidas de VALIDAÇÃO no
      GroupShuffleSplit (granularidade de GRUPOS arredonda para cima).
    - `max_len`: teto de tokens do tokenizador no Colab (o spec do dataset
      registra o p99 de PALAVRAS como proxy local honesto — a taxa REAL de
      truncamento em tokens é medida no notebook do 04-04, flagged A6).
    - `hparams`: bloco HParams acima.
    """

    model_version: str
    base_model: str
    seed_treino: int
    fator_cap: float = Field(ge=1.0, le=2.0)
    test_size_grupo: float = Field(gt=0.0, lt=1.0)
    max_len: int = Field(ge=32, le=512)
    hparams: HParams

    @field_validator("model_version")
    @classmethod
    def _model_version_vira_diretorio(cls, v: str) -> str:
        if not MODEL_VERSION_RE.fullmatch(v):
            raise ValueError(
                f"model_version '{v}' viola ^[a-z0-9]+([._-][a-z0-9]+)*$ — "
                "o model_version vira DIRETÓRIO em data/models/ (artefato "
                "versionado do 04-04): sem espaço e sem separador de caminho "
                "(mitigação de path traversal, mold SLUG_RE de config.py)"
            )
        return v


def load_train_config(path: Path | str | None = None) -> TrainConfig:
    """Lê e valida o train.yaml com pydantic — ANTES de qualquer uso (04-02).

    Replicação exata do contrato de `_load_yaml_config` (annotate/schema.py:
    88-120 — safe_load UTF-8 → raiz mapeamento → chave ausente levanta
    ValueError nomeando a ausente; YAML quebrado → ValueError legível).
    Default: `get_paths().configs / "train.yaml"`. Todo consumidor do treino
    (builder do dataset 04-02, notebook Colab 04-04, config.yaml do artefato)
    consome ESTA config — a seed, o cap e os hparams nascem aqui.
    """
    p = Path(path) if path is not None else get_paths().configs / "train.yaml"
    text = Path(p).read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:  # pragma: no cover — YAML quebrado é erro de edição
        raise ValueError(f"train.yaml inválido (erro de sintaxe YAML): {e}") from e
    if not isinstance(data, dict):
        raise ValueError("train.yaml inválido: raiz deve ser um mapeamento YAML")
    ausentes = [chave for chave in TRAIN_YAML_KEYS if chave not in data]
    if ausentes:
        raise ValueError(
            f"train.yaml inválido: chave(s) obrigatória(s) {ausentes} ausente(s)"
        )
    return TrainConfig.model_validate(data)
