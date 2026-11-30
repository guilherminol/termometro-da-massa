"""Fecha o gate D-35 (2026-11-03): κ humano-vs-v4 e humano-vs-v5 sobre as
MESMAS menções do pool novo.

Pré-requisitos: o dono completou a fila do modo `gate_d35` no app
(data/gold/silver/silver_audit_gate_d35.parquet). A fila de auditoria é
ancorada no rótulo da v4 corrente (viés conservador documentado em
annotate/gate.py).

O que o script faz (custo ~US$ 0,015 no OpenRouter):
1. Lê os julgamentos do dono (label_humano) e o rótulo da v4 (do cache
   silver — MESMA fonte que ancorou a tela);
2. Julga as MESMAS menções com a v5 role-aware via judge_one (chat, mesmo
   envelope D-33; NUNCA toca o cache silver do corpus — resultados do gate
   vão para logs/audit/d35-gate-v5.jsonl);
3. κ global + one-vs-rest por classe (NaN-safe, n por classe) para v4 e v5;
4. Veredito: v5 entra como anotador corrente SOMENTE se gate_aprovado(v5) E
   kappa_global(v5) > kappa_global(v4) — caso contrário a v4 segue e o
   resultado fica como evidência da reabertura negada.

Uso: python scripts/d35_gate_kappa.py [--limit N] (N = pular a chamada v5 e
comparar só com as primeiras N do store — smoke).
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT_JSONL = ROOT / "logs" / "audit" / "d35-gate-v5.jsonl"


def _v5_com_retry(client, cfg_v5, prompt, tentativas=6):
    """judge_one com backoff para 429 do pool upstream (congestão transitória
    do gemini-flash-lite no OpenRouter — mesma rajada que atingiu a base v4)."""
    from openai import RateLimitError

    from termometro.annotate.client import judge_one

    for i in range(tentativas):
        try:
            return judge_one(client, cfg_v5, prompt)
        except RateLimitError:
            espera = min(15 * (2**i), 120)
            print(f"  429 — aguardando {espera}s (tentativa {i + 1}/{tentativas})", flush=True)
            time.sleep(espera)
    raise RuntimeError(
        "429 persistente — rode o script de novo (a retomada não repaga o que já foi julgado)"
    )


def main() -> int:
    limit = None
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])

    from termometro.annotate.client import build_client, judge_one
    from termometro.annotate.gate import gate_audit_path
    from termometro.annotate.kappa import (
        CLASSES,
        gate_aprovado,
        kappa_global,
        kappa_por_classe,
        n_por_classe,
    )
    from termometro.annotate.prompt import build_mention_prompt
    from termometro.annotate.schema import load_annotator_config
    from termometro.annotate.silver import silver_cache_path
    from termometro.aliases import load_aliases
    from termometro.config import get_paths, get_settings
    from termometro.annotation_app.app import pd_reader

    paths = get_paths()
    store = pd_reader(gate_audit_path(paths))
    if store.empty:
        print("ERRO: store do gate vazio — rotule a fila no app (modo gate_d35)")
        return 2
    if limit:
        store = store.head(limit)

    cache = pd_reader(silver_cache_path(paths))
    v4 = cache.set_index("mention_id")
    cargos = {p.slug: (p.position or "jogador") for p in load_aliases().players}

    cfg = load_annotator_config()
    cfg_v5 = cfg.model_copy(update={"prompt_version": "v5"})
    assert cfg.prompt_version == "v4", (
        f"gate compara v5 contra a v4 congelada — annotator.yaml está em {cfg.prompt_version}"
    )

    client = build_client(get_settings())

    # conteúdo das menções (mentions parquets dos pares do gate)
    from termometro.annotate.gate import D35_GATE_MATCH_IDS
    from termometro.annotate.silver import pares_treino

    frames = []
    import pandas as pd

    for m, s in pares_treino(paths):
        if m in D35_GATE_MATCH_IDS:
            frames.append(
                pd_reader(Path(paths.data_interim) / f"mentions_{m}_{s}.parquet")
            )
    mentions = pd.concat(frames, ignore_index=True).set_index("mention_id")

    rotulos_humano, rotulos_v4, rotulos_v5 = [], [], []
    pulados = 0
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    # retomada: v5 já julgado em run anterior (429 no meio) NÃO se repaga
    feitos_v5: dict[str, dict] = {}
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                feitos_v5[r["mention_id"]] = r
    for rec in store.to_dict("records"):
        mid = rec["mention_id"]
        humano = rec.get("label_humano")
        if humano not in CLASSES:
            pulados += 1
            continue  # sem_classe/nao_pontuável não participa do κ
        if mid not in v4.index or mid not in mentions.index:
            pulados += 1
            continue
        rotulos_humano.append(humano)
        rotulos_v4.append(str(v4.loc[mid, "label"]))

        row = mentions.loc[mid]
        if isinstance(row, pd.DataFrame):  # mention_id duplicado (não deve — D-24)
            row = row.iloc[0]
        if mid in feitos_v5:
            r = feitos_v5[mid]
            judgment_label, usage_cost = r["label_v5"], r.get("custo_usd")
        else:
            prompt = build_mention_prompt(
                row, prompt_version="v5", cargo=cargos.get(row.get("player_slug"))
            )
            judgment, usage = _v5_com_retry(client, cfg_v5, prompt)
            judgment_label, usage_cost = judgment.label, usage.get("cost")
            with OUT_JSONL.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "mention_id": mid,
                            "label_humano": humano,
                            "label_v4": rotulos_v4[-1],
                            "label_v5": judgment_label,
                            "confidence_v5": judgment.confidence,
                            "custo_usd": usage_cost,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        rotulos_v5.append(judgment_label)

    n = len(rotulos_humano)
    if n < 100:
        print(f"AVISO: só {n} julgamentos aproveitáveis ({pulados} pulados) — "
              "o piso do gate é ~150; rotule a fila completa no app antes.")

    print(f"\n=== GATE D-35 — {n} menções (puladas: {pulados}) ===")
    for nome, ys in (("v4 (congelado)", rotulos_v4), ("v5 (role-aware)", rotulos_v5)):
        kg = kappa_global(rotulos_humano, ys)
        kc = kappa_por_classe(rotulos_humano, ys)
        ns = n_por_classe(rotulos_humano, ys)
        print(f"\n--- humano vs {nome}: κ global = {kg:.4f}")
        for c in CLASSES:
            print(
                f"    {c:9s} κ={kc[c]:.4f} (n humano={ns[c]['lado_a']}, "
                f"n anotador={ns[c]['lado_b']})"
            )
        print(f"    gate_aprovado(κ≥0.75 por classe): {gate_aprovado(kc)}")

    kg4 = kappa_global(rotulos_humano, rotulos_v4)
    kg5 = kappa_global(rotulos_humano, rotulos_v5)
    kc5 = kappa_por_classe(rotulos_humano, rotulos_v5)
    vence = gate_aprovado(kc5) and kg5 > kg4
    print("\n=== VEREDITO ===")
    print(f"κ global: v4={kg4:.4f} | v5={kg5:.4f} | v5 aprovou o gate: {gate_aprovado(kc5)}")
    if vence:
        print("v5 VENCE — bumpar annotator.yaml (prompt_version: v5) e rodar")
        print("termometro-silver --all --relabel-all para rotular TUDO na tupla nova.")
    else:
        print("v4 SEGUE congelada (v5 não aprovou o gate ou não superou a v4) —")
        print("rotule o pool novo com a tupla corrente: termometro-silver --all.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
