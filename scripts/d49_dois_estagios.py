# -*- coding: utf-8 -*-
"""EXPERIMENTO D-49 — dois estágios (opinião → polaridade), ataque estrutural
ao neutro (hipótese: neutro como classe residual é heterogêneo; separar
"tem juízo?" de "qual sinal?" resgata o recall do neutro).

Estágio A (subjetividade): binário opinioso (pos|neg) vs factual (neutro).
Estágio B (polaridade):   binário positivo vs negativo, TREINA só nos opiniosos.
Composição sem hiperparâmetro extra (calibração natural dos estágios):
    P(pos) = P_A(opinioso) × P_B(positivo)
    P(neg) = P_A(opinioso) × P_B(negativo)
    P(neu) = P_A(factual)
predição = argmax das três compostas.

Protocolo IDÊNTICO ao v5c (mesmo dataset train/valid-v5c.parquet — silver GLM
+ reescritas + hard positives ×2 + fator 2.0 + split row-level 90/10; mesmos
hparams, seed 20261103, fp16 off) — a ÚNICA diferença é a arquitetura de
decisão. BERTimbau base com num_labels=2 em cada estágio.

Saídas (anti-clobber, nada do lineage 3-class tocado):
  - data/models/_local/artefato-2sA/ e artefato-2sB/ (+ckpt-2sA/ckpt-2sB)
  - data/models/_local/metrics-2s.json
  - data/predictions/ladder-finetuned-2s.parquet (gold, composto)

Execução:
  uv run --with torch --with transformers==5.22.1 --with datasets==5.1.0 \
    --with accelerate==1.15.0 python scripts/d49_dois_estagios.py --treinar
  ... python scripts/d49_dois_estagios.py --inferir
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import d44_treino_local as R  # noqa: E402  (LOCAL, _cfg_local, _pins, _git_rev)

from termometro.train.schema import load_train_config  # noqa: E402
from termometro.train.trainer import criar_weighted_loss_trainer, _prever_em_batches  # noqa: E402

MODE = sys.argv[1] if len(sys.argv) > 1 else "--treinar"
SKILL = "uv run python scripts/d49_dois_estagios.py"

LOCAL = R.LOCAL
ARTEFATO_A = LOCAL / "artefato-2sA"
ARTEFATO_B = LOCAL / "artefato-2sB"
CKPT_A = LOCAL / "ckpt-2sA"
CKPT_B = LOCAL / "ckpt-2sB"
METRICS = LOCAL / "metrics-2s.json"
SAIDA_GOLD = ROOT / "data" / "predictions" / "ladder-finetuned-2s.parquet"

LABELS_3 = ["positivo", "neutro", "negativo"]


def _dataset_bin(df, max_len, tok, label_col):
    """Dataset HF binário com pin explícito de ordem (Pitfall 2)."""
    from datasets import Dataset

    ds = Dataset.from_pandas(df[["texto_marcado", label_col]].reset_index(drop=True))
    ds = ds.rename_column(label_col, "label")
    return ds.map(
        lambda batch: tok(batch["texto_marcado"], truncation=True, max_length=int(max_len)),
        batched=True,
    )


def _treinar_estagio(nome, df_tr, df_va, ckpt, artefato):
    """Treino binário com os mesmos hparams/seed do v5c + loss ponderada."""
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              EarlyStoppingCallback, TrainingArguments)
    from sklearn.metrics import f1_score

    cfg = R._cfg_local(smoke=False)
    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.base_model, num_labels=2,
        id2label={0: "classe0", 1: "classe1"},
        label2id={"classe0": 0, "classe1": 1},
    )
    model.resize_token_embeddings(len(tok))

    ds_tr = _dataset_bin(df_tr, cfg.max_len, tok, "label_bin")
    ds_va = _dataset_bin(df_va, cfg.max_len, tok, "label_bin")

    cont = df_tr.label_bin.value_counts().reindex([0, 1]).fillna(1)
    pesos = torch.tensor(
        [len(df_tr) / c for c in cont.tolist()], dtype=torch.float32
    )
    print(f"[{nome}] n_tr={len(df_tr)} n_va={len(df_va)} pesos={pesos.tolist()}", flush=True)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(-1)
        return {"f1_macro": float(f1_score(labels, preds, labels=[0, 1], average="macro", zero_division=0))}

    args = TrainingArguments(
        output_dir=str(ckpt),
        eval_strategy="steps",
        eval_steps=int(cfg.hparams.eval_steps),
        save_strategy="steps",
        save_steps=int(cfg.hparams.save_steps),
        save_total_limit=int(cfg.hparams.save_total_limit),
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        learning_rate=float(cfg.hparams.learning_rate),
        per_device_train_batch_size=int(cfg.hparams.per_device_train_batch_size),
        per_device_eval_batch_size=int(cfg.hparams.per_device_eval_batch_size),
        num_train_epochs=int(cfg.hparams.num_train_epochs),
        weight_decay=float(cfg.hparams.weight_decay),
        warmup_steps=float(cfg.hparams.warmup_ratio),
        fp16=bool(cfg.hparams.fp16),
        seed=int(cfg.seed_treino),
        logging_steps=20,
        report_to=[],
    )
    WLTrainer = criar_weighted_loss_trainer()
    trainer = WLTrainer(
        class_weights=pesos,
        model=model,
        args=args,
        train_dataset=ds_tr,
        eval_dataset=ds_va,
        processing_class=tok,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=int(cfg.hparams.early_stopping_patience))],
    )
    trainer.train()
    artefato.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(artefato))
    tok.save_pretrained(str(artefato))
    aval = trainer.evaluate()
    return {"f1_macro_val": float(aval.get("eval_f1_macro", float("nan"))), "n_tr": len(df_tr), "n_va": len(df_va)}


def treinar() -> int:
    tr = pd.read_parquet(LOCAL / "train-v5c.parquet")
    va = pd.read_parquet(LOCAL / "valid-v5c.parquet")
    # label_id: 0=positivo 1=neutro 2=negativo (ordem LABELS canônica)
    tr_a = tr.assign(label_bin=(tr.label_id != 1).astype(int))
    va_a = va.assign(label_bin=(va.label_id != 1).astype(int))
    tr_b = tr[tr.label_id != 1].assign(label_bin=(tr.label_id == 2).astype(int))
    va_b = va[va.label_id != 1].assign(label_bin=(va.label_id == 2).astype(int))

    mA = _treinar_estagio("A-subjetividade", tr_a, va_a, CKPT_A, ARTEFATO_A)
    mB = _treinar_estagio("B-polaridade", tr_b, va_b, CKPT_B, ARTEFATO_B)
    metrics = {"estagio_A": mA, "estagio_B": mB,
               "protocolo": "mesmos hparams/seed/dataset do v5c; composição P(pos)=A×B, P(neg)=A×B, P(neu)=A_factual"}
    METRICS.write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    print("2S-TREINAR OK:", json.dumps(metrics, ensure_ascii=False))
    return 0


def inferir() -> int:
    import torch  # noqa: F401
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from termometro.annotate.prompt import _spans_normais
    from termometro.config import get_paths

    paths = get_paths()
    esc_g = pd.read_parquet(paths.data_processed / "reescritas-gold.parquet")
    mapa_frase = dict(zip(esc_g.mention_id, esc_g.frase))

    def _balanceia(frase):
        while frase.count("[/ENT]") > frase.count("[ENT]"):
            frase = frase[:frase.rfind("[/ENT]")] + frase[frase.rfind("[/ENT]") + 6:]
        while frase.count("[ENT]") > frase.count("[/ENT]"):
            frase = frase[:frase.rfind("[ENT]")] + frase[frase.rfind("[ENT]") + 5:]
        return frase

    gold = pd.read_parquet(paths.data_gold / "gold_set.parquet")
    gold = gold[gold.label.isin(LABELS_3)].copy()
    textos = []
    for r in gold.itertuples(index=False):
        frase = mapa_frase.get(r.mention_id)
        if frase:
            textos.append(_balanceia(frase))
        else:
            spans = _spans_normais(r.spans)
            t = str(r.text_original or "")
            for s0, s1 in sorted(spans, reverse=True):
                t = t[:s0] + "[ENT]" + t[s0:s1] + "[/ENT]" + t[s1:]
            textos.append(t[:400])

    probs = {}
    for nome, artefato in (("A", ARTEFATO_A), ("B", ARTEFATO_B)):
        tok = AutoTokenizer.from_pretrained(str(artefato))
        model = AutoModelForSequenceClassification.from_pretrained(str(artefato))
        p, _ = _prever_em_batches(textos, tok, model, 128, 32)
        probs[nome] = p.numpy()

    # composição: A col0=factual(neutro) col1=opinioso; B col0=positivo col1=negativo
    p_neu = probs["A"][:, 0]
    p_op = probs["A"][:, 1]
    p_pos = p_op * probs["B"][:, 0]
    p_neg = p_op * probs["B"][:, 1]
    import numpy as np
    matriz = np.stack([p_pos, p_neu, p_neg], axis=1)
    argmax = matriz.argmax(axis=1).tolist()
    saida = pd.DataFrame({
        "mention_id": gold.mention_id.values,
        "pred": [LABELS_3[i] for i in argmax],
        "prob_positivo": p_pos,
        "prob_neutro": p_neu,
        "prob_negativo": p_neg,
    })
    part = SAIDA_GOLD.with_suffix(".parquet.part")
    part.parent.mkdir(parents=True, exist_ok=True)
    saida.to_parquet(part, index=False)
    os.replace(part, SAIDA_GOLD)

    gold_v2 = pd.read_parquet(paths.data_gold / "gold_set_v2.parquet")
    cc = gold_v2[gold_v2.label_v2.isin(LABELS_3)][["mention_id", "label_v2", "dificil"]].merge(saida, on="mention_id")
    from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
    f1s = precision_recall_fscore_support(cc.label_v2, cc.pred, labels=LABELS_3, zero_division=0)
    fatia = cc[cc.dificil == True]  # noqa: E712
    rel = {
        "n": len(cc),
        "macro_f1_v2": round(float(f1_score(cc.label_v2, cc.pred, labels=LABELS_3, average="macro", zero_division=0)), 4),
        "por_classe_v2": {l: round(float(f), 4) for l, f in zip(LABELS_3, f1s[2])},
        "macro_f1_fatia_dificil_v2": round(float(f1_score(fatia.label_v2, fatia.pred, labels=LABELS_3, average="macro", zero_division=0)), 4) if len(fatia) else None,
        "matriz_v2": confusion_matrix(cc.label_v2, cc.pred, labels=LABELS_3).tolist(),
        "referencias_v2": {"v5c": 0.5979, "v4_congelado": 0.5996},
    }
    print("2S-INFER OK:", json.dumps(rel, ensure_ascii=False))
    return 0


def main() -> int:
    if MODE == "--treinar":
        return treinar()
    if MODE == "--inferir":
        return inferir()
    print(f"modo desconhecido: {MODE} (use --treinar | --inferir)\n{SKILL}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
