# -*- coding: utf-8 -*-
"""Treino LOCAL do BERTimbau (decisão do dono 2026-11-04: "roda isso local logo")

O gate Colab free-tier fechou (GPU indisponível). Este runner executa o MESMO
driver de treino (run_training — o notebook chama ISTO, D-42) na máquina local
com torch/transformers em venv EFÊMERO (`uv run --with ...`) — o lock do
projeto continua limpo (D-43 intacto).

DESVIOS DECLARADOS (todos documentados no SUMMARY da fase):
  1. Runtime local em vez de Colab/Drive (letra do critério 1 do ROADMAP);
     checkpoints em data/models/_local/ (sem risco de perda de sessão local).
  2. fp16=False: fp16 mixed precision exige GPU — CPU roda fp32 (hparams
     pinado fp16:true era "T4"; o override fica registrado no config.yaml
     do artefato via cfg.hparams).
  3. Windows local: 8 threads.

Modos:
  --smoke   64 linhas × 1 época (~2 min) — valida o caminho inteiro local
  --full    dataset real (1.697/768), 4 épocas + early stopping
  --infer   inferência do artefato sobre o gold → ladder-finetuned.parquet

Execucao:  uv run --with torch --with transformers==5.22.1 --with datasets==5.1.0 \
             --with accelerate==1.15.0 python scripts/d44_treino_local.py --smoke
"""

import json
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from termometro.annotate.prompt import _spans_normais  # noqa: E402
from termometro.config import get_paths  # noqa: E402
from termometro.train.schema import load_train_config  # noqa: E402

paths = get_paths()
MV = "bertimbau-base-ft-silver-v1"
LOCAL = paths.data_models / "_local"
MODE = sys.argv[1] if len(sys.argv) > 1 else "--smoke"


def _cfg_local(smoke: bool):
    cfg = load_train_config().model_copy(deep=True)
    cfg.hparams.fp16 = False  # DESVIO 2 declarado: fp16 é GPU-only (T4)
    if smoke:
        cfg.hparams.num_train_epochs = 1
        cfg.hparams.eval_steps = 4
        cfg.hparams.save_steps = 8
        cfg.hparams.save_total_limit = 1
    return cfg


def _pins() -> dict:
    import accelerate
    import datasets
    import sklearn
    import torch
    import transformers

    return {
        "torch": str(torch.__version__),  # str() — TorchVersion quebra o SafeDumper
        "transformers": str(transformers.__version__),
        "datasets": str(datasets.__version__),
        "accelerate": str(accelerate.__version__),
        "scikit-learn": str(sklearn.__version__),
        "runtime": "local-cpu (dono, 2026-11-04 — Colab free-tier sem GPU)",
    }


def main() -> int:
    import torch

    torch.set_num_threads(min(8, os.cpu_count() or 8))
    from termometro.train.trainer import inferir_gold, run_training

    if MODE == "--smoke":
        train = pd.read_parquet(
            paths.data_processed / f"train-{MV}.parquet"
        ).head(64)
        smoke_pq = LOCAL / "train-smoke64.parquet"
        smoke_pq.parent.mkdir(parents=True, exist_ok=True)
        train.to_parquet(smoke_pq)
        # spec do smoke: copia do real com o sha256 do train recalculado sobre o
        # subset (o valid é o parquet real — sha já bate); throwaway em _local/
        import hashlib

        spec = json.loads(
            (
                paths.data_processed / f"train-spec-{MV}.json"
            ).read_text(encoding="utf-8")
        )
        spec.setdefault("sha256", {})[
            f"train-{MV}.parquet"
        ] = hashlib.sha256(smoke_pq.read_bytes()).hexdigest()
        (LOCAL / f"train-spec-{MV}.json").write_text(
            json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        metrics = run_training(
            _cfg_local(smoke=True),
            smoke_pq,
            paths.data_processed / f"valid-{MV}.parquet",
            LOCAL / "ckpt-smoke",
            LOCAL / "artefato-smoke",
            pin_libs=_pins(),
            git_rev=_git_rev(),
        )
        print("SMOKE OK:", json.dumps(metrics, ensure_ascii=False))
        return 0

    if MODE == "--full":
        metrics = run_training(
            _cfg_local(smoke=False),
            paths.data_processed / f"train-{MV}.parquet",
            paths.data_processed / f"valid-{MV}.parquet",
            LOCAL / "ckpt-v1",
            paths.data_models / MV,
            pin_libs=_pins(),
            git_rev=_git_rev(),
        )
        (LOCAL / "metrics-local.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print("FULL OK:", json.dumps(metrics, ensure_ascii=False))
        return 0

    if MODE == "--full-exp":
        metrics = run_training(
            _cfg_local(smoke=False),
            paths.data_processed / f"train-{MV}.parquet",
            paths.data_processed / f"valid-{MV}.parquet",
            LOCAL / "ckpt-exp-pos2x",
            LOCAL / "artefato-exp-pos2x",
            pin_libs=_pins(),
            git_rev=_git_rev(),
            fator_peso_positivo=2.0,
        )
        (LOCAL / "metrics-exp-pos2x.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print("FULL-EXP OK:", json.dumps(metrics, ensure_ascii=False))
        return 0

    if MODE == "--infer-exp":
        resumo = inferir_gold(
            LOCAL / "artefato-exp-pos2x",
            paths.data_gold / "gold_set.parquet",
            paths.data_predictions / "ladder-finetuned-exp-pos2x.parquet",
        )
        print("INFER-EXP OK:", json.dumps(resumo, ensure_ascii=False))
        return 0

    if MODE == "--full-v2":
        # dataset v2: correções da auditoria hard-positives aplicadas + confirmados
        # duplicados SÓ no treino (validação fica intocada em volume; rótulos de
        # correção valem nas duas pontas) + fator_peso_positivo=2.0 (alavanca provada)
        import hashlib
        aud = pd.read_parquet(paths.data_gold / "silver_audit_hardpos.parquet")
        corr = aud[aud.acao == "corrigir"][["mention_id", "label_humano"]]
        conf = aud[aud.acao == "confirmar"].mention_id.tolist()
        tr = pd.read_parquet(paths.data_processed / f"train-{MV}.parquet")
        va = pd.read_parquet(paths.data_processed / f"valid-{MV}.parquet")
        mapa = dict(zip(corr.mention_id, corr.label_humano))
        LABELS_ID = {"positivo": 0, "neutro": 1, "negativo": 2}
        tr["label"] = tr.mention_id.map(mapa).fillna(tr.label)
        tr["label_id"] = tr["label"].map(LABELS_ID)
        va["label"] = va.mention_id.map(mapa).fillna(va.label)
        va["label_id"] = va["label"].map(LABELS_ID)
        n_up = tr.mention_id.isin(conf).sum()
        ups = tr[tr.mention_id.isin(conf)]
        tr2 = pd.concat([tr, ups], ignore_index=True)
        LOCAL.mkdir(parents=True, exist_ok=True)
        tr_pq = LOCAL / f"train-{MV}.parquet"
        va_pq = LOCAL / f"valid-{MV}.parquet"
        tr2.to_parquet(tr_pq, index=False)
        va.to_parquet(va_pq, index=False)
        spec = json.loads((paths.data_processed / f"train-spec-{MV}.json").read_text(encoding="utf-8"))
        spec.setdefault("sha256", {})
        spec["sha256"][f"train-{MV}.parquet"] = hashlib.sha256(tr_pq.read_bytes()).hexdigest()
        spec["sha256"][f"valid-{MV}.parquet"] = hashlib.sha256(va_pq.read_bytes()).hexdigest()
        (LOCAL / f"train-spec-{MV}.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
        metrics = run_training(
            _cfg_local(smoke=False),
            tr_pq, va_pq,
            LOCAL / "ckpt-v2",
            LOCAL / "artefato-v2",
            pin_libs=_pins(), git_rev=_git_rev(), fator_peso_positivo=2.0,
        )
        metrics["upsampled_hardpos"] = int(n_up)
        metrics["correcoes"] = len(corr)
        (LOCAL / "metrics-v2.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
        print("FULL-V2 OK:", json.dumps(metrics, ensure_ascii=False))
        return 0

    if MODE == "--infer-v2":
        resumo = inferir_gold(
            LOCAL / "artefato-v2",
            paths.data_gold / "gold_set.parquet",
            paths.data_predictions / "ladder-finetuned-v2.parquet",
        )
        print("INFER-V2 OK:", json.dumps(resumo, ensure_ascii=False))
        return 0

    if MODE == "--full-v3":
        # dataset v3: silver re-rotulado pelo GLM flash (professor v2) + correções
        # humanas da auditoria com precedência + hard positives confirmados
        # duplicados no treino + fator_peso_positivo=2.0
        import hashlib
        glm = pd.read_parquet(paths.data_gold / "silver" / "silver_labels-glm-flash@zero-shot.parquet")
        mapa_glm = dict(zip(glm.mention_id, glm.label))
        aud = pd.read_parquet(paths.data_gold / "silver_audit_hardpos.parquet")
        corr = aud[aud.acao == "corrigir"][["mention_id", "label_humano"]]
        conf = aud[aud.acao == "confirmar"].mention_id.tolist()
        mapa_corr = dict(zip(corr.mention_id, corr.label_humano))
        LABELS_ID = {"positivo": 0, "neutro": 1, "negativo": 2}
        tr = pd.read_parquet(paths.data_processed / f"train-{MV}.parquet")
        va = pd.read_parquet(paths.data_processed / f"valid-{MV}.parquet")
        for df_part in (tr, va):
            df_part["label"] = df_part.mention_id.map(mapa_glm).fillna(df_part.label)
            df_part["label"] = df_part.mention_id.map(mapa_corr).fillna(df_part.label)
            df_part["label_id"] = df_part["label"].map(LABELS_ID)
        n_up = tr.mention_id.isin(conf).sum()
        ups = tr[tr.mention_id.isin(conf)]
        tr2 = pd.concat([tr, ups], ignore_index=True)
        LOCAL.mkdir(parents=True, exist_ok=True)
        tr_pq = LOCAL / f"train-{MV}.parquet"
        va_pq = LOCAL / f"valid-{MV}.parquet"
        tr2.to_parquet(tr_pq, index=False)
        va.to_parquet(va_pq, index=False)
        spec = json.loads((paths.data_processed / f"train-spec-{MV}.json").read_text(encoding="utf-8"))
        spec.setdefault("sha256", {})
        spec["sha256"][f"train-{MV}.parquet"] = hashlib.sha256(tr_pq.read_bytes()).hexdigest()
        spec["sha256"][f"valid-{MV}.parquet"] = hashlib.sha256(va_pq.read_bytes()).hexdigest()
        (LOCAL / f"train-spec-{MV}.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")  # v3 sobrescreve o spec da v2 (ambos em _local/)
        metrics = run_training(
            _cfg_local(smoke=False),
            tr_pq, va_pq,
            LOCAL / "ckpt-v3",
            LOCAL / "artefato-v3",
            pin_libs=_pins(), git_rev=_git_rev(), fator_peso_positivo=2.0,
        )
        metrics["upsampled_hardpos"] = int(n_up)
        metrics["correcoes_humano"] = len(corr)
        metrics["professor"] = "z-ai/glm-5.3-flash @ zero-shot"
        (LOCAL / "metrics-v3.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
        print("FULL-V3 OK:", json.dumps(metrics, ensure_ascii=False))
        return 0

    if MODE == "--infer-v3":
        resumo = inferir_gold(
            LOCAL / "artefato-v3",
            paths.data_gold / "gold_set.parquet",
            paths.data_predictions / "ladder-finetuned-v3.parquet",
        )
        print("INFER-V3 OK:", json.dumps(resumo, ensure_ascii=False))
        return 0

    if MODE == "--full-v4":
        # EXPERIMENTO v5c (2026-11-24): flags mantidas por compatibilidade.
        # Histórico: artefato-v4 (congelado 0.5996) foi sobrescrito por
        # acidente (D-46); v5b (rewrite parcial regenerado — D-45 REPROVADO,
        # 0.5639) fica congelado como evidência. v5c = rewrite 100% do alvo
        # (retomada com fallback garantido) + silver GLM + correções humanas
        # + hard positives duplicados + fator_peso_positivo=2.0 + split
        # row-level MISTURADO
        import hashlib
        import random

        def _balanceia_marcas(frase):
            while frase.count("[/ENT]") > frase.count("[ENT]"):
                frase = frase[:frase.rfind("[/ENT]")] + frase[frase.rfind("[/ENT]") + 6:]
            while frase.count("[ENT]") > frase.count("[/ENT]"):
                frase = frase[:frase.rfind("[ENT]")] + frase[frase.rfind("[ENT]") + 5:]
            return frase

        esc_t = pd.read_parquet(paths.data_processed / "reescritas-treino.parquet")
        mapa_frase = dict(zip(esc_t.mention_id, esc_t.frase))
        glm = pd.read_parquet(paths.data_gold / "silver" / "silver_labels-glm-flash@zero-shot.parquet")
        mapa_glm = dict(zip(glm.mention_id, glm.label))
        aud = pd.read_parquet(paths.data_gold / "silver_audit_hardpos.parquet")
        corr = aud[aud.acao == "corrigir"][["mention_id", "label_humano"]]
        conf = set(aud[aud.acao == "confirmar"].mention_id)
        mapa_corr = dict(zip(corr.mention_id, corr.label_humano))
        LABELS_ID = {"positivo": 0, "neutro": 1, "negativo": 2}
        tr = pd.read_parquet(paths.data_processed / f"train-{MV}.parquet")
        va = pd.read_parquet(paths.data_processed / f"valid-{MV}.parquet")
        tudo = pd.concat([tr, va], ignore_index=True)
        tudo["label"] = tudo.mention_id.map(mapa_glm).fillna(tudo.label)
        tudo["label"] = tudo.mention_id.map(mapa_corr).fillna(tudo.label)
        tudo["label_id"] = tudo["label"].map(LABELS_ID)
        tudo["texto_marcado"] = tudo.mention_id.map(mapa_frase).fillna(tudo.texto_marcado)
        tudo["texto_marcado"] = tudo.texto_marcado.map(_balanceia_marcas)
        # split row-level misturado (mudança 1 do dono): 90/10 estratificado por label
        rng = random.Random(20261103)
        n_up = 0
        ups = tudo[tudo.mention_id.isin(conf)]
        n_up = len(ups)
        tudo2 = pd.concat([tudo, ups], ignore_index=True)  # hard positives ×2 no conjunto
        treino_idx, val_idx = [], []
        for lab_id in LABELS_ID.values():
            idx = tudo2[tudo2.label_id == lab_id].index.tolist()
            rng.shuffle(idx)
            corte = int(len(idx) * 0.9)
            treino_idx.extend(idx[:corte])
            val_idx.extend(idx[corte:])
        rng.shuffle(treino_idx)
        tr2 = tudo2.loc[treino_idx].reset_index(drop=True)
        va2 = tudo2.loc[val_idx].reset_index(drop=True)
        LOCAL.mkdir(parents=True, exist_ok=True)
        tr_pq = LOCAL / "train-v5c.parquet"
        va_pq = LOCAL / "valid-v5c.parquet"
        tr2.to_parquet(tr_pq, index=False)
        va2.to_parquet(va_pq, index=False)
        spec = json.loads((paths.data_processed / f"train-spec-{MV}.json").read_text(encoding="utf-8"))
        spec["sha256"] = {
            "train-bertimbau-base-ft-silver-v1.parquet": hashlib.sha256(tr_pq.read_bytes()).hexdigest(),
            "valid-bertimbau-base-ft-silver-v1.parquet": hashlib.sha256(va_pq.read_bytes()).hexdigest(),
        }
        (LOCAL / "train-spec-v5c.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
        # run_training resolve o spec AO LADO do parquet com nome canônico
        # (trainer.py:271, train-spec-{MV}.json) — grava também sob esse nome
        # (padrão v1..v5b); sem isso o lookup cai no spec do 04-02 e o sha256
        # conferido é o do dataset antigo → ValueError no empacotamento
        (LOCAL / f"train-spec-{MV}.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
        metrics = run_training(
            _cfg_local(smoke=False),
            tr_pq, va_pq,
            LOCAL / "ckpt-v5c",
            LOCAL / "artefato-v5c",
            pin_libs=_pins(), git_rev=_git_rev(), fator_peso_positivo=2.0,
        )
        metrics["upsampled_hardpos"] = n_up
        metrics["split"] = "row-level misturado 90/10"
        metrics["reescritas_aplicadas"] = int(tudo.mention_id.isin(set(mapa_frase)).sum())
        (LOCAL / "metrics-v5c.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
        print("FULL-V5C OK:", json.dumps(metrics, ensure_ascii=False))
        return 0

    if MODE == "--infer-v4":
        # EXPERIMENTO v5c (ver D-46/D-47): lê artefato-v5c e grava em
        # ladder-finetuned-v5c.parquet — os arquivos -v4 históricos são do
        # congelado 0.5996 e não devem ser sobrescritos
        import hashlib
        import torch
        from termometro.train.trainer import _prever_em_batches

        artefato = LOCAL / "artefato-v5c"
        esc_g = pd.read_parquet(paths.data_processed / "reescritas-gold.parquet")
        mapa_frase = dict(zip(esc_g.mention_id, esc_g.frase))

        def _balanceia(frase):
            while frase.count("[/ENT]") > frase.count("[ENT]"):
                frase = frase[:frase.rfind("[/ENT]")] + frase[frase.rfind("[/ENT]") + 6:]
            while frase.count("[ENT]") > frase.count("[/ENT]"):
                frase = frase[:frase.rfind("[ENT]")] + frase[frase.rfind("[ENT]") + 5:]
            return frase

        gold = pd.read_parquet(paths.data_gold / "gold_set.parquet")
        gold = gold[gold.label.isin(["positivo", "neutro", "negativo"])].copy()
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
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(artefato))
        model = AutoModelForSequenceClassification.from_pretrained(str(artefato))
        model.eval()
        preds_t, _ = _prever_em_batches(textos, tok, model, 128, 32)
        argmax = preds_t.argmax(dim=-1).tolist()
        saida = pd.DataFrame({
            "mention_id": gold.mention_id.values,
            "pred": [["positivo", "neutro", "negativo"][i] for i in argmax],
            "prob_positivo": preds_t[:, 0].numpy(),
            "prob_neutro": preds_t[:, 1].numpy(),
            "prob_negativo": preds_t[:, 2].numpy(),
        })
        part = paths.data_predictions / "ladder-finetuned-v5c.parquet.part"
        part.parent.mkdir(parents=True, exist_ok=True)
        saida.to_parquet(part, index=False)
        os.replace(part, paths.data_predictions / "ladder-finetuned-v5c.parquet")
        print("INFER-V5C OK:", json.dumps({"n": len(saida)}, ensure_ascii=False))
        return 0

    if MODE == "--infer":
        resumo = inferir_gold(
            paths.data_models / MV,
            paths.data_gold / "gold_set.parquet",
            paths.data_predictions / "ladder-finetuned.parquet",
        )
        print("INFER OK:", json.dumps(resumo, ensure_ascii=False))
        return 0

    print("modo desconhecido:", MODE)
    return 2


import os  # noqa: E402

import pandas as pd  # noqa: E402


def _git_rev() -> str:
    import subprocess

    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


if __name__ == "__main__":
    raise SystemExit(main())
