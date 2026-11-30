# -*- coding: utf-8 -*-
"""FASE 5+ — CASCATA professor↔aluno nos scores (D-50).

Regra medida no gold (kappa-cascata audit): as menções de MENOR confiança do
aluno escalam para o professor zero-shot (o silver GLM — o mesmo rótulo que o
professor deu naquela menção). A escalão é POR TAXA (as X% menos confiantes de
cada partida) e não por limiar de probabilidade: robusta à superconfiança do
aluno em menções de treino (p50 = 0,90 vs p50 = 0,92 no gold) e análoga ao
ponto medido τ=0,7 (≈20% escalado, +0,043 macro-F1).

Entradas:
  - data/predictions/v4-todas-mencoes.parquet  (aluno: probs por menção)
  - data/gold/silver/silver_labels-glm-flash@zero-shot.parquet (professor)
Saída:
  - data/processed/scores-v4-cascata.parquet (1 linha por jogador × partida)
  - logs/audit/cascata-resumo.json (movimentação vs scores-v4)

Execução: uv run python scripts/fase5_scores_cascata.py [taxa]  (default 0.20)
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from termometro.config import get_paths  # noqa: E402

LABELS = ["positivo", "neutro", "negativo"]
TAXA = float(sys.argv[1]) if len(sys.argv) > 1 else 0.20

paths = get_paths()
PREDS = paths.data_predictions / "v4-todas-mencoes.parquet"
SILVER = paths.data_gold / "silver" / "silver_labels-glm-flash@zero-shot.parquet"
SCORES_BASE = paths.data_processed / "scores-v4.parquet"
SAIDA = paths.data_processed / "scores-v4-cascata.parquet"
RESUMO = paths.root / "logs" / "audit" / "cascata-resumo.json"


def main() -> int:
    preds = pd.read_parquet(PREDS)
    silver = pd.read_parquet(SILVER)[["mention_id", "label"]].rename(columns={"label": "label_prof"})
    base = pd.read_parquet(SCORES_BASE)

    preds["conf"] = preds[["prob_positivo", "prob_neutro", "prob_negativo"]].max(axis=1)
    merged = preds.merge(silver, on="mention_id", how="left")
    sem_prof = int((merged.label_prof.isna() | ~merged.label_prof.isin(LABELS)).sum())

    # escalão por taxa DENTRO de cada partida (as TAXA menos confiantes)
    escalada = pd.Series(False, index=merged.index)
    for _, grp in merged.groupby("match_id"):
        k = max(1, int(round(len(grp) * TAXA)))
        idx = grp.nsmallest(k, "conf").index
        escalada.loc[idx] = True
    merged["pred_final"] = merged.pred.where(~escalada | merged.label_prof.isna() | ~merged.label_prof.isin(LABELS),
                                             merged.label_prof)
    mudou = int((merged.pred_final != merged.pred).sum())

    # agregação score = (pos − neg) / n × 5
    cnt = (merged.assign(pos=(merged.pred_final == "positivo").astype(int),
                         neu=(merged.pred_final == "neutro").astype(int),
                         neg=(merged.pred_final == "negativo").astype(int))
                .groupby(["match_id", "player_slug"])
                .agg(n=("mention_id", "count"), n_pos=("pos", "sum"),
                     n_neu=("neu", "sum"), n_neg=("neg", "sum"))
                .reset_index())
    cnt["score"] = ((cnt.n_pos - cnt.n_neg) / cnt.n * 5).round(2)
    for c, col in (("pos", "pct_pos"), ("neu", "pct_neu"), ("neg", "pct_neg")):
        cnt[col] = (cnt[f"n_{c}"] / cnt.n * 100).round(1)
    cnt = cnt[base.columns]  # mesmas colunas/ordem do scores-v4

    part = SAIDA.with_suffix(".parquet.part")
    cnt.to_parquet(part, index=False)
    os.replace(part, SAIDA)

    comp = base.merge(cnt, on=["match_id", "player_slug"], suffixes=("_base", "_casc"))
    comp["delta"] = (comp.score_casc - comp.score_base).round(2)
    mov = comp.reindex(comp.delta.abs().sort_values(ascending=False).index)
    resumo = {
        "taxa_escalada": TAXA,
        "n_mencoes": len(merged),
        "escaladas": int(escalada.sum()),
        "mudaram_de_classe": mudou,
        "sem_professor_disponivel": sem_prof,
        "n_linhas_score": len(cnt),
        "delta_medio": round(float(comp.delta.mean()), 3),
        "delta_abs_medio": round(float(comp.delta.abs().mean()), 3),
        "maiores_movimentos": mov.head(10)[
            ["match_id", "player_slug", "score_base", "score_casc", "delta"]
        ].to_dict("records"),
    }
    part_r = RESUMO.with_suffix(".json.part")
    part_r.write_text(json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(part_r, RESUMO)
    print(json.dumps(resumo, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
