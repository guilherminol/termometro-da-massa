# -*- coding: utf-8 -*-
"""FASE 5 — scoring do modelo congelado (v4) sobre TODAS as menções de treino.

Inferência em lote com artefato-v4 sobre as 3.354 menções com classe das
partidas de treino (frase reescrita onde houver, texto marcado no restante —
o MESMO pipeline da inferência v4 no gold), seguida da AGREGAÇÃO de scores
por jogador × partida (AGREG-01/02: score −5..+5 com volume e distribuição).

Saída: data/processed/scores-v4.parquet (1 linha por jogador × partida)
       data/predictions/v4-todas-menções.parquet (predições por menção)

Execução: uv run --with torch --with transformers==5.22.1 python scripts/fase5_scores_v4.py
"""

import glob
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from termometro.annotate.prompt import _spans_normais  # noqa: E402
from termometro.annotate.silver import HELD_OUT_MATCH_IDS  # noqa: E402
from termometro.config import get_paths  # noqa: E402

LABELS = ["positivo", "neutro", "negativo"]
MV = "bertimbau-base-ft-silver-v1"

paths = get_paths()
# D-46: os pesos v4 que geraram scores-v4.parquet (2026-11-24 11:28) foram
# sobrescritos pelo experimento v5b no mesmo caminho; scores-v4.parquet é o
# artefato válido (dashboard/deck), mas ESTE script só volta a funcionar
# após um re-treino fiel do v4 — NÃO aponte para artefato-v5b (0.5639).
ARTEFATO = paths.data_models / "_local" / "artefato-v4"
SAIDA_PREDS = paths.data_predictions / "v4-todas-mencoes.parquet"
SAIDA_SCORES = paths.data_processed / "scores-v4.parquet"


def _frase_marcada(texto: str, spans, slug: str) -> tuple[str, list]:
    """Frase reescrita quando disponível (marca [ENT] no nome dentro dela),
    senão o texto original marcado. Devolve (texto, spans)."""
    marcado = texto
    for start, end in sorted(spans, reverse=True):
        marcado = marcado[:start] + "[ENT]" + marcado[start:end] + "[/ENT]" + marcado[end:]
    return marcado[:400], [[start, end] for start, end in spans]


def main() -> int:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from termometro.train.trainer import _prever_em_batches

    torch.set_num_threads(min(8, os.cpu_count() or 8))

    silver = pd.read_parquet(paths.data_gold / "silver" / "silver_labels-glm-flash@zero-shot.parquet")
    men = pd.concat(
        [pd.read_parquet(f, columns=["mention_id", "comment_id", "player_slug", "spans", "text_original"])
         for f in glob.glob(str(paths.data_interim / "mentions_*.parquet"))]
    ).drop_duplicates("mention_id")
    treino = silver[~silver.match_id.isin(HELD_OUT_MATCH_IDS) & silver.label.isin(LABELS)].merge(
        men, on="mention_id", how="inner")
    print(f"menções de treino com classe: {len(treino)}", flush=True)

    esc = pd.read_parquet(paths.data_processed / "reescritas-treino.parquet")
    mapa_frase = dict(zip(esc.mention_id, esc.frase))

    textos, metas = [], []
    for r in treino.itertuples(index=False):
        frase = mapa_frase.get(r.mention_id)
        if frase and pd.notna(frase):
            # frase já tem a marca [ENT] do GLM; sanear marcas duplicadas
            while frase.count("[/ENT]") > frase.count("[ENT]"):
                frase = frase[: frase.rfind("[/ENT]")] + frase[frase.rfind("[/ENT]") + 6:]
            textos.append(frase[:400])
        else:
            t, sp = _frase_marcada(str(r.text_original or ""), _spans_normais(r.spans), r.player_slug)
            textos.append(t)
        metas.append({"mention_id": r.mention_id, "match_id": r.match_id, "player_slug": r.player_slug})

    print(f"inferindo {len(textos)} textos com {ARTEFATO.name}...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(ARTEFATO))
    model = AutoModelForSequenceClassification.from_pretrained(str(ARTEFATO))
    model.eval()
    probs_t, _ = _prever_em_batches(textos, tok, model, 128, 32)
    argmax = probs_t.argmax(dim=-1).tolist()

    saida = pd.DataFrame(metas)
    saida["pred"] = [LABELS[i] for i in argmax]
    for i, c in enumerate(LABELS):
        saida[f"prob_{c}"] = probs_t[:, i].numpy()
    part = SAIDA_PREDS.with_suffix(".parquet.part")
    part.parent.mkdir(parents=True, exist_ok=True)
    saida.to_parquet(part, index=False)
    os.replace(part, SAIDA_PREDS)
    print(f"predições: {len(saida)}", flush=True)

    # ---- agregação AGREG-01/02: score por jogador × partida (−5..+5) ----
    agg = []
    for (match_id, slug), grp in saida.groupby(["match_id", "player_slug"]):
        n = len(grp)
        n_pos = int((grp.pred == "positivo").sum())
        n_neg = int((grp.pred == "negativo").sum())
        n_neu = int((grp.pred == "neutro").sum())
        # fórmula: (pos − neg) / n × 5 → escala −5..+5 (neutro pesa no volume)
        score = round((n_pos - n_neg) / n * 5, 2)
        agg.append({
            "match_id": match_id, "player_slug": slug, "n": n,
            "n_pos": n_pos, "n_neu": n_neu, "n_neg": n_neg,
            "pct_pos": round(100 * n_pos / n, 1), "pct_neu": round(100 * n_neu / n, 1),
            "pct_neg": round(100 * n_neg / n, 1),
            "score": score,
        })
    scores = pd.DataFrame(agg)
    part = SAIDA_SCORES.with_suffix(".parquet.part")
    scores.to_parquet(part, index=False)
    os.replace(part, SAIDA_SCORES)
    print(f"scores: {len(scores)} jogador×partida | {scores.player_slug.nunique()} jogadores | "
          f"{scores.match_id.nunique()} partidas", flush=True)
    print("TOP 5 da última partida:")
    for r in scores.nlargest(5, "score").itertuples(index=False):
        print(f"  {r.player_slug}: score {r.score} (n={r.n})")
    return 0


import os  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
