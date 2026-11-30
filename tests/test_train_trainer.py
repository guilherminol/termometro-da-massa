"""Testes do driver de treino (04-04, PIPE-05) — pytest LOCAL sem torch.

O lock do projeto NÃO tem (e não ganha) torch/transformers (D-43): o teste
(a) PROVA o import lazy — importar o módulo NUNCA traz torch/transformers
para sys.modules (mold gate.py:55-59, imports DENTRO das funções). Os pins
de label (b), a identidade do artefato (c-d), o resume idempotente (e) e a
fábrica do Trainer ponderado rodam 100% no pytest local — o Trainer em si só
roda no Colab (smoke da célula 4 do notebook, Open Question 2 da pesquisa).

GREEN (normalização do RED, mold test_train_dataset): os imports do módulo
alvo subiram para o TOP-LEVEL com asserções idênticas — no RED cada teste
importava lazy dentro do corpo e falhou 12/12 no alvo ausente (RED_EVIDENCE_OK,
.gsd/red-evidence/red-0404-task1-record.json).

Fixtures sintéticas — nenhum teste toca os parquets reais do repo (mold
test_kappa.py: cfg SINTÉTICA, nunca a do repo).
"""

import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

import termometro.train.trainer as trainer  # noqa: E402
from termometro.annotate.kappa import CLASSES  # noqa: E402
from termometro.config import stable_digest  # noqa: E402
from termometro.train.schema import TrainConfig  # noqa: E402


def _cfg() -> TrainConfig:
    """TrainConfig SINTÉTICA (hparams válidos — save_steps múltiplo de
    eval_steps pinado pelo schema; nunca a config real do repo)."""
    return TrainConfig.model_validate(
        {
            "model_version": "fake-ft-v1",
            "base_model": "fake/bert-cased",
            "seed_treino": 1234,
            "fator_cap": 1.3,
            "test_size_grupo": 0.25,
            "max_len": 128,
            "hparams": {
                "learning_rate": 2e-5,
                "num_train_epochs": 1,
                "per_device_train_batch_size": 2,
                "per_device_eval_batch_size": 2,
                "weight_decay": 0.01,
                "warmup_ratio": 0.1,
                "fp16": False,
                "eval_steps": 50,
                "save_steps": 50,
                "save_total_limit": 3,
                "early_stopping_patience": 3,
            },
        }
    )


# bytes sintéticos dos "parquets" — o sha256 que o spec carrega
BYTES_TRAIN = b"parquet-fake-treino\nlinhas=10\n"
BYTES_VALID = b"parquet-fake-validacao\nlinhas=4\n"
NOME_TRAIN = "train-fake-ft-v1.parquet"
NOME_VALID = "valid-fake-ft-v1.parquet"


def _spec() -> dict:
    """Spec sintético (mold train-spec do 04-02) com sha256 CONFERIDO para
    os bytes sintéticos acima."""
    return {
        "model_version": "fake-ft-v1",
        "base_model": "fake/bert-cased",
        "seed": 1234,
        "fator_cap": 1.3,
        "partidas_treino": ["2026-09-19-fake-a", "2026-09-20-fake-b"],
        "partidas_validacao": ["2026-09-21-fake-c"],
        "pesos": {"positivo": 1.1, "neutro": 1.2, "negativo": 0.8},
        "cap": {"cap_aplicado": True, "dominante": "negativo", "teto": 2.6},
        "resumo_cap": {"negativo": {"antes": 5, "depois": 4}},
        "sha256": {
            NOME_TRAIN: stable_digest(BYTES_TRAIN),
            NOME_VALID: stable_digest(BYTES_VALID),
        },
    }


def _pin_libs() -> dict:
    """Pins sintéticos das libs pipadas no Colab (célula de install)."""
    return {
        "transformers": "5.22.1",
        "datasets": "5.1.0",
        "accelerate": "1.15.0",
        "scikit-learn": "1.9.1",
        "pyyaml": "6.0.3",
    }


def test_import_do_modulo_nao_traz_torch_nem_transformers():
    """(a) O módulo importa SEM torch/transformers no ambiente: nenhum import
    deles no topo — WeightedLossTrainer/run_training/inferir_* fazem os
    imports DENTRO do corpo (mold gate.py:55-59; D-42/D-43)."""
    assert "torch" not in sys.modules, "torch importado no topo — viola D-43"
    assert "transformers" not in sys.modules, (
        "transformers importado no topo — viola D-43"
    )
    assert hasattr(trainer, "LABELS")


def test_labels_pina_ordem_canonica_igual_kappa_classes():
    """(b) LABELS do trainer == kappa.CLASSES (pin D-26) — nunca ordem
    alfabética do ClassLabel/sklearn (RESEARCH Pitfall 2)."""
    assert trainer.LABELS == CLASSES == ("positivo", "neutro", "negativo")
    # derivados EXPLÍCITOS na ordem LABELS
    assert trainer.label2id() == {"positivo": 0, "neutro": 1, "negativo": 2}
    assert trainer.id2label() == {0: "positivo", 1: "neutro", 2: "negativo"}


def test_montar_config_artefato_campos_e_sha256_conferido():
    """(c) config.yaml do artefato: model_version/base_model, label2id/
    id2label EXPLÍCITOS derivados de LABELS, seed, TODOS os hparams, sha256
    recalculado dos bytes e CONFERIDO contra o spec, partidas exatas,
    fator_cap + resumo do cap, pesos na ordem LABELS, max_len, pin_libs,
    git_rev e reproducibility declarada (A7)."""
    cfg = _cfg()
    spec = _spec()
    artefato = trainer.montar_config_artefato(
        cfg,
        spec,
        pin_libs=_pin_libs(),
        git_rev="abc1234def5678abc1234def5678abc1234def56",
        parquets={NOME_TRAIN: BYTES_TRAIN, NOME_VALID: BYTES_VALID},
    )
    assert artefato["model_version"] == "fake-ft-v1"
    assert artefato["base_model"] == "fake/bert-cased"
    assert artefato["label2id"] == {"positivo": 0, "neutro": 1, "negativo": 2}
    assert artefato["id2label"] == {0: "positivo", 1: "neutro", 2: "negativo"}
    assert artefato["seed_treino"] == 1234
    assert artefato["hparams"]["learning_rate"] == 2e-5
    assert artefato["hparams"]["early_stopping_patience"] == 3
    assert artefato["sha256"] == spec["sha256"]
    assert artefato["partidas_treino"] == ["2026-09-19-fake-a", "2026-09-20-fake-b"]
    assert artefato["partidas_validacao"] == ["2026-09-21-fake-c"]
    assert artefato["fator_cap"] == 1.3
    assert artefato["resumo_cap"] == {"negativo": {"antes": 5, "depois": 4}}
    assert artefato["pesos"] == {"positivo": 1.1, "neutro": 1.2, "negativo": 0.8}
    assert artefato["max_len"] == 128
    assert artefato["pin_libs"]["transformers"] == "5.22.1"
    assert artefato["git_rev"] == "abc1234def5678abc1234def5678abc1234def56"
    assert artefato["reproducibility"] == "seed-fixed-cudnn-nondeterministic"
    assert artefato["gerado_em"]


def test_montar_config_artefato_recusa_sha256_divergente():
    """(c) spec com sha256 divergente dos bytes → ValueError: o artefato
    NUNCA nasce de dados que não são os do spec (identidade T-02C-01)."""
    spec = _spec()
    spec["sha256"][NOME_TRAIN] = "0" * 64  # divergente dos BYTES_TRAIN
    with pytest.raises(ValueError) as e:
        trainer.montar_config_artefato(
            _cfg(),
            spec,
            pin_libs=_pin_libs(),
            git_rev="x",
            parquets={NOME_TRAIN: BYTES_TRAIN, NOME_VALID: BYTES_VALID},
        )
    assert "sha256" in str(e.value)


def test_montar_config_artefato_exige_os_dois_parquets():
    """Regra 2 (hardening): falta UM dos dois parquets no recálculo →
    ValueError nomeando o ausente — conferência parcial não é conferência."""
    with pytest.raises(ValueError) as e:
        trainer.montar_config_artefato(
            _cfg(),
            _spec(),
            pin_libs=_pin_libs(),
            git_rev="x",
            parquets={NOME_TRAIN: BYTES_TRAIN},  # valid AUSENTE
        )
    assert NOME_VALID in str(e.value)


def test_escrever_metrics_json_recusa_identidade_aberta_sem_arquivo():
    """(d) identidade_ok=False → ValueError SEM arquivo no disco (mold
    T-02C-01: relatório que não fecha não é gravado)."""
    with tempfile.TemporaryDirectory() as tmp:
        artefato_dir = Path(tmp) / "artefato"
        alvo = artefato_dir / "metrics.json"
        with pytest.raises(ValueError):
            trainer.escrever_metrics_json(
                artefato_dir,
                {
                    "model_version": "fake-ft-v1",
                    "n_treino": 10,
                    "n_valid": 4,
                    "f1_macro_validacao": 0.5,
                    "epochs_executadas": 1.0,
                    "taxa_truncamento": 0.0,
                    "tempo_treino": 1.0,
                },
                identidade_ok=False,
            )
        assert not alvo.exists(), "metrics.json gravado com identidade aberta"


def test_escrever_metrics_json_grava_json_legivel_com_campos_minimos():
    """(d) identidade_ok=True com os campos mínimos → metrics.json legível
    (json.loads), campos presentes e gerado_em carimbado."""
    metrics = {
        "model_version": "fake-ft-v1",
        "n_treino": 10,
        "n_valid": 4,
        "f1_macro_validacao": 0.61,
        "epochs_executadas": 2.5,
        "taxa_truncamento": 0.03,
        "tempo_treino": 3600.0,
    }
    with tempfile.TemporaryDirectory() as tmp:
        artefato_dir = Path(tmp) / "artefato"
        alvo = trainer.escrever_metrics_json(artefato_dir, metrics, identidade_ok=True)
        assert alvo.exists() and alvo.name == "metrics.json"
        gravado = json.loads(alvo.read_text(encoding="utf-8"))
        for campo in (
            "model_version",
            "n_treino",
            "n_valid",
            "f1_macro_validacao",
            "epochs_executadas",
            "taxa_truncamento",
            "tempo_treino",
            "gerado_em",
        ):
            assert campo in gravado, f"metrics.json sem '{campo}'"
        assert gravado["f1_macro_validacao"] == 0.61


def test_escrever_metrics_json_exige_campos_minimos():
    """(d) metrics SEM campo mínimo → ValueError SEM arquivo (o relatório
    incompleto não fecha — mold kappa_report)."""
    metrics = {
        "model_version": "fake-ft-v1",
        "n_treino": 10,
        "n_valid": 4,
        "f1_macro_validacao": 0.61,
        "epochs_executadas": 2.5,
        # taxa_truncamento AUSENTE
        "tempo_treino": 3600.0,
    }
    with tempfile.TemporaryDirectory() as tmp:
        artefato_dir = Path(tmp) / "artefato"
        with pytest.raises(ValueError) as e:
            trainer.escrever_metrics_json(artefato_dir, metrics, identidade_ok=True)
        assert "taxa_truncamento" in str(e.value)
        assert not (artefato_dir / "metrics.json").exists()


def test_deve_retomar_dir_vazio_false_e_com_checkpoint_true():
    """(e) resume idempotente: dir vazio → False; checkpoint-500/ → True;
    dir inexistente → False (nunca explode no Colab)."""
    with tempfile.TemporaryDirectory() as tmp:
        vazio = Path(tmp) / "checkpoints"
        vazio.mkdir()
        assert trainer.deve_retomar(vazio) is False
        assert trainer.deve_retomar(Path(tmp) / "nem-existe") is False
        (vazio / "checkpoint-500").mkdir()
        assert trainer.deve_retomar(vazio) is True


def test_git_rev_atual_hash_local_ou_marcador_honesto():
    """git_rev do artefato: subprocess `git rev-parse HEAD` no repo (40 hex)
    ou o marcador honesto 'unavailable-upload-manual' quando .git ausente
    (Colab — o upload é manual, a linhagem do código fica declarada)."""
    import re

    rev = trainer.git_rev_atual()
    assert bool(re.fullmatch(r"[0-9a-f]{40}", rev)) or (
        rev == "unavailable-upload-manual"
    )

    # falha do subprocess → marcador honesto, nunca crash (mold do plano)
    original = subprocess.run

    def _falha(*a, **k):
        raise FileNotFoundError("sem git")

    monkey = pytest.MonkeyPatch()
    monkey.setattr(subprocess, "run", _falha)
    try:
        assert trainer.git_rev_atual() == "unavailable-upload-manual"
    finally:
        monkey.undo()
    assert original is subprocess.run


def test_criar_weighted_loss_trainer_e_fabrica_preguicosa():
    """WeightedLossTrainer nasce de FÁBRICA (subclassing Trainer exige o
    transformers importado — o módulo nunca o traz ao topo, D-43): a fábrica
    é callable e o docstring declara o motivo lazy + assinatura compute_loss
    conferida no smoke do Colab (A2)."""
    assert callable(trainer.criar_weighted_loss_trainer)
    doc = (trainer.criar_weighted_loss_trainer.__doc__ or "").lower()
    assert "lazy" in doc or "preguiçoso" in doc.lower()
    assert "compute_loss" in doc


def test_escopo_com_classe_filtra_sem_classe_e_recusa_vazio():
    """Escopo do degrau (D-20/D-21 + Pattern 5): só linhas COM classe entram
    no parquet de predição (687 no gold real — sem_classe nunca pontua);
    gold sem nenhuma classe → ValueError (nunca parquet de 0 linhas)."""
    import pandas as pd

    gold = pd.DataFrame(
        {
            "mention_id": ["m1", "m2", "m3", "m4"],
            "label": ["positivo", "sem_classe", "negativo", "neutro"],
            "text_original": ["a", "b", "c", "d"],
        }
    )
    escopo = trainer._escopo_com_classe(gold, "inferir_gold")
    assert list(escopo["label"]) == ["positivo", "negativo", "neutro"]
    # sem coluna label NENHUM filtro (gold do treino não tem) — passa inteiro
    sem_coluna = gold.drop(columns=["label"])
    assert len(trainer._escopo_com_classe(sem_coluna, "inferir_gold")) == 4
    # vazio após o filtro → ValueError
    so_sem_classe = gold[gold["label"] == "sem_classe"]
    with pytest.raises(ValueError) as e:
        trainer._escopo_com_classe(so_sem_classe, "inferir_gold")
    assert "sem_classe" in str(e.value)


def test_docstring_declara_os_quatro_antipadroes():
    """(f) A docstring do módulo declara os 4 anti-padrões: output_dir fora
    do Drive proibido; loop manual no notebook proibido (viol D-42);
    lowercase/stemming proibidos (D-12..14); nova chamada de LLM proibida
    (D-43)."""
    doc = trainer.__doc__ or ""
    assert "output_dir" in doc and "Drive" in doc
    assert "loop manual" in doc and "D-42" in doc
    doc_low = doc.lower()
    assert "lowercase" in doc_low or "stemming" in doc_low
    assert "LLM" in doc and "D-43" in doc
