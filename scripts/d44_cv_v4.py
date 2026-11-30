# -*- coding: utf-8 -*-
"""CROSS-VALIDATION 5-fold da configuração v4 (hipótese do dono: "misturar os
dados" = validação cruzada com os dados embaralhados entre folds).

Configuração de cada fold: silver GLM + correções humanas + frases reescritas
por sujeito + hard positives duplicados no treino + fator_peso_positivo=2.0.

Métricas por fold: macro-F1 na validação do fold E macro-F1 no GOLD (687,
held-out — o juiz real). Resultado final: média ± desvio-padrão.

Folds atribuídos POR mention_id (hash estável): as duplicatas de upsample
ficam sempre no mesmo fold — zero vazamento treino/validação.

Execução: uv run --with torch --with transformers==5.22.1 --with datasets==5.1.0 \
  --with accelerate==1.15.0 python scripts/d44_cv_v4.py
Duração: ~5-6h em CPU (5 folds × ~65 min + inferências).
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from termometro.annotate.prompt import _spans_normais  # noqa: E402
from termometro.config import get_paths  # noqa: E402
from termometro.train.schema import load_train_config  # noqa: E402

MV = "bertimbau-base-ft-silver-v1"
K = 5
SEED = 20261103
LABELS = ["positivo", "neutro", "negativo"]
LABELS_ID = {"positivo": 0, "neutro": 1, "negativo": 2}

paths = get_paths()
LOCAL = paths.data_models / "_local" / "cv"
RESULTADO = paths.root / "logs" / "audit" / "cv-v4-resultado.json"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _montar_dataset():
    """Monta o conjunto v4 completo (2.595 linhas com upsample) e atribui folds
    por mention_id. Devolve (linhas, fold_de_cada_linha)."""
    esc_t = pd.read_parquet(paths.data_processed / "reescritas-treino.parquet")
    mapa_frase = dict(zip(esc_t.mention_id, esc_t.frase))
    glm = pd.read_parquet(paths.data_gold / "silver" / "silver_labels-glm-flash@zero-shot.parquet")
    mapa_glm = dict(zip(glm.mention_id, glm.label))
    aud = pd.read_parquet(paths.data_gold / "silver_audit_hardpos.parquet")
    corr = aud[aud.acao == "corrigir"][["mention_id", "label_humano"]]
    conf = set(aud[aud.acao == "confirmar"].mention_id)
    mapa_corr = dict(zip(corr.mention_id, corr.label_humano))

    tr = pd.read_parquet(paths.data_processed / f"train-{MV}.parquet")
    va = pd.read_parquet(paths.data_processed / f"valid-{MV}.parquet")
    tudo = pd.concat([tr, va], ignore_index=True)
    tudo["label"] = tudo.mention_id.map(mapa_glm).fillna(tudo.label)
    tudo["label"] = tudo.mention_id.map(mapa_corr).fillna(tudo.label)
    tudo["label_id"] = tudo["label"].map(LABELS_ID)
    tudo["texto_marcado"] = tudo.mention_id.map(mapa_frase).fillna(tudo.texto_marcado)

    def _balanceia(frase):
        while frase.count("[/ENT]") > frase.count("[ENT]"):
            frase = frase[: frase.rfind("[/ENT]")] + frase[frase.rfind("[/ENT]") + 6:]
        while frase.count("[ENT]") > frase.count("[/ENT]"):
            frase = frase[: frase.rfind("[ENT]")] + frase[frase.rfind("[ENT]") + 5:]
        return frase

    tudo["texto_marcado"] = tudo.texto_marcado.map(_balanceia)

    ups = tudo[tudo.mention_id.isin(conf)]
    tudo2 = pd.concat([tudo, ups], ignore_index=True)

    # fold por mention_id: hash estável → duplicatas ficam JUNTAS (zero vazamento)
    def _fold_de(mid: str) -> int:
        h = int(hashlib.md5(mid.encode("utf-8")).hexdigest(), 16)
        return h % K

    tudo2["fold"] = tudo2.mention_id.map(_fold_de)
    return tudo2, ups


def _treinar_fold(fold: int, tr2: pd.DataFrame, va2: pd.DataFrame, pins: dict, git_rev: str) -> dict:
    from termometro.train.trainer import inferir_gold, run_training

    LOCAL.mkdir(parents=True, exist_ok=True)
    tr_f = tr2[tr2.fold != fold].reset_index(drop=True)
    va_f = tr2[tr2.fold == fold].drop(columns=["fold"]).reset_index(drop=True)
    tr_pq = LOCAL / f"train-{MV}.parquet"
    va_pq = LOCAL / f"valid-{MV}.parquet"
    tr_f.to_parquet(tr_pq, index=False)
    va_f.to_parquet(va_pq, index=False)
    spec_path = paths.data_processed / f"train-spec-{MV}.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec["sha256"] = {
        f"train-{MV}.parquet": _sha(tr_pq),
        f"valid-{MV}.parquet": _sha(va_pq),
    }
    (LOCAL / f"train-spec-{MV}.json").write_text(
        json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    artefato = LOCAL / f"artefato-cv{fold}"
    metrics = run_training(
        load_train_config().model_copy(deep=True),
        tr_pq, va_pq,
        LOCAL / f"ckpt-cv{fold}",
        artefato,
        pin_libs=pins, git_rev=git_rev, fator_peso_positivo=2.0,
    )
    metrics["n_treino_fold"] = int(len(tr_f))
    metrics["n_val_fold"] = int(len(va_f))

    # inferência do modelo do fold sobre o gold (juiz real)
    resumo = inferir_gold(
        artefato,
        paths.data_gold / "gold_set.parquet",
        paths.data_predictions / f"ladder-finetuned-cv{fold}.parquet",
    )
    metrics["infer_gold"] = resumo
    return metrics


def main() -> int:
    import torch
    from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

    torch.set_num_threads(min(8, os.cpu_count() or 8))

    def _pins():
        import accelerate
        import datasets
        import sklearn
        import transformers

        return {"torch": str(torch.__version__), "transformers": str(transformers.__version__),
                "datasets": str(datasets.__version__), "accelerate": str(accelerate.__version__),
                "scikit-learn": str(sklearn.__version__), "runtime": "local-cpu cv 5-fold"}

    def _git_rev():
        import subprocess

        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip()

    tudo2, ups = _montar_dataset()
    pins = _pins()
    git_rev = _git_rev()
    print(f"dataset v4: {len(tudo2)} linhas (upsample {len(ups)}) | {K} folds por mention_id", flush=True)
    print("distribuição de folds:", tudo2.fold.value_counts().sort_index().to_dict(), flush=True)

    gold = pd.read_parquet(paths.data_gold / "gold_set.parquet")
    gold = gold[gold.label.isin(LABELS)]
    folds_resultado = []
    inicio = time.time()

    for fold in range(K):
        t0 = time.time()
        print(f"=== FOLD {fold + 1}/{K} ===", flush=True)
        metrics = _treinar_fold(fold, tudo2, None, pins, git_rev)

        pred = pd.read_parquet(paths.data_predictions / f"ladder-finetuned-cv{fold}.parquet")
        m = gold[gold.label.isin(LABELS)].merge(pred, on="mention_id")
        f1_macro_gold = float(f1_score(m.label, m.pred, labels=LABELS, average="macro", zero_division=0))
        f1s = precision_recall_fscore_support(m.label, m.pred, labels=LABELS, zero_division=0)

        metrics["gold_macro_f1"] = round(f1_macro_gold, 4)
        metrics["gold_f1_por_classe"] = {l: round(float(f), 4) for l, f in zip(LABELS, f1s[2])}
        metrics["gold_matriz"] = confusion_matrix(m.label, m.pred, labels=LABELS).tolist()

        # métricas do fold de validação
        va_pred = pd.read_parquet(paths.data_predictions / f"ladder-finetuned-cv{fold}.parquet")  # só p/ conferir que existe
        del va_pred
        folds_resultado.append({
            "fold": fold,
            "f1_macro_validacao": round(metrics["f1_macro_validacao"], 4),
            "gold_macro_f1": metrics["gold_macro_f1"],
            "gold_f1_por_classe": metrics["gold_f1_por_classe"],
            "n_treino": metrics.get("n_treino_fold"),
            "n_val": metrics.get("n_val_fold"),
            "tempo_min": round((time.time() - t0) / 60, 1),
        })
        print(f"fold {fold}: val {metrics['f1_macro_validacao']:.4f} | gold {f1_macro_gold:.4f} "
              f"| {metrics['tempo_treino']:.0f}s", flush=True)
        (LOCAL / f"metrics-cv-fold{fold}.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    import statistics

    golds = [f["gold_macro_f1"] for f in folds_resultado]
    vals = [f["f1_macro_validacao"] for f in folds_resultado]
    resumo = {
        "config": "v4: silver GLM + correções humanas + hard positives ×2 + frases reescritas + fator pos 2.0 + split row-level",
        "k_folds": K,
        "cv_gold_macro_f1_media": round(statistics.mean(golds), 4),
        "cv_gold_macro_f1_desvio": round(statistics.stdev(golds), 4) if len(golds) > 1 else 0.0,
        "cv_val_macro_f1_media": round(statistics.mean(vals), 4),
        "cv_val_macro_f1_desvio": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
        "gold_f1_por_classe_media": {
            l: round(statistics.mean([f["gold_f1_por_classe"][l] for f in folds_resultado]), 4) for l in LABELS
        },
        "folds": folds_resultado,
        "custo_duracao_horas": round((time.time() - inicio) / 3600, 2),
    }
    RESULTADO.parent.mkdir(parents=True, exist_ok=True)
    RESULTADO.write_text(json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8")
    print("=== CV COMPLETA ===")
    print(json.dumps({k: v for k, v in resumo.items() if k != "folds"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
