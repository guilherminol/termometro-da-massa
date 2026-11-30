"""Gate D-35 (reabertura do anotador — 2026-11-03): fila de auditoria só do
POOL NOVO.

Diferença do modo auditoria RIGOR-05 (`app._fila_auditoria`): a fila do gate
desenha EXCLUSIVAMENTE da fatia do cache silver das partidas da janela
2026-09-19 → 2026-11-01 (pool de treino novo) — é o corpus que a tupla
vencedora do gate vai rotular, e onde a cegueira de cargo (Barba tratado como
jogador em 165 menções do treino+piloto — adendo de fase3-gate-kappa.md) pesa
de fato. MESMO motor de amostragem (build_audit_sample: mesma seed, mesma
estratificação com over-sampling de sinal) e store SEPARADO
(silver_audit_gate_d35.parquet) — a auditoria RIGOR-05 já fechada (κ 0.75,
v4) nunca é misturada nem reaberta.

O dono rotula a fila UMA vez (ancorado no rótulo da v4 corrente — mesmo
protocolo confirmar/corrigir de RIGOR-05; a ancoragem puxa levemente para a
v4, viés CONSERVADOR: a v5 só vence se ganhar de verdade). Depois o
scripts/d35_gate_kappa.py julga as MESMAS menções com v4 e v5 e compara κs.
"""

from pathlib import Path

# Partidas da janela nova (pool de treino pós-Fase 3). Nenhuma ∈
# HELD_OUT_MATCH_IDS (união D-27/D-37 = santos-fora + santos-casa).
D35_GATE_MATCH_IDS = frozenset(
    {
        "2026-09-19-brasileirao-chapecoense-casa",
        "2026-10-03-brasileirao-bragantino-casa",
        "2026-10-08-brasileirao-athletico-pr-fora",
        "2026-10-11-brasileirao-santos-casa",
        "2026-10-14-sulamericana-torque-ida-casa",
        "2026-10-17-brasileirao-coritiba-casa",
        "2026-10-21-sulamericana-torque-volta-fora",
        "2026-10-26-brasileirao-flamengo-fora",
        "2026-10-29-brasileirao-cruzeiro-casa",
        "2026-11-01-copadobrasil-gremio-fora",
    }
)

GATE_AUDIT_NAME = "silver_audit_gate_d35.parquet"


def gate_audit_path(paths) -> Path:
    """Store do gate — SEPARADO do silver_audit.parquet do RIGOR-05 (mesmo
    diretório, schema AUDIT_COLUMNS pinado do store)."""
    return Path(paths.data_gold) / "silver" / GATE_AUDIT_NAME


def gate_fila(paths) -> tuple[list, dict]:
    """(fila, resumo) do gate — build_audit_sample sobre a fatia do cache
    silver restrita a D35_GATE_MATCH_IDS, cruzada com os mentions parquets
    desses pares (conteúdo da tela: comentário + spans + rótulo da v4
    corrente como âncora). Recusa honesta se a fatia do gate ainda não
    existe (rode termometro-silver --match X --source Y --limit N nos pares
    do gate antes)."""
    import pandas as pd  # mold pd_reader do app (lazy)

    from termometro.annotate.silver import pares_treino, silver_cache_path
    from termometro.annotation_app.sampling import build_audit_sample
    from termometro.annotation_app.app import pd_reader

    cache = pd_reader(silver_cache_path(paths))
    fatia = cache[cache["match_id"].astype(str).isin(D35_GATE_MATCH_IDS)]
    if fatia.empty:
        raise FileNotFoundError(
            "cache silver sem fatia do pool novo — rode `termometro-silver "
            "--match <match_id> --source <source> --limit 15` nos pares da "
            "janela antes do gate (a estratificação usa o rótulo corrente)"
        )

    pares = [
        (m, s)
        for m, s in pares_treino(paths)
        if m in D35_GATE_MATCH_IDS
    ]
    frames = [
        pd_reader(Path(paths.data_interim) / f"mentions_{m}_{s}.parquet")
        for m, s in pares
    ]
    mentions = pd.concat(frames, ignore_index=True)

    # sinais de risco — MESMO fallback honesto do app (_sinais_do_repo)
    from termometro.annotation_app.app import _sinais_do_repo

    slang_terms, resultados = _sinais_do_repo(paths)
    fila, resumo = build_audit_sample(
        fatia, mentions, slang_terms=slang_terms, resultados=resultados
    )
    registros = fila.to_dict("records")
    from termometro.annotation_app.app import _spans_py

    for row in registros:
        row["spans"] = _spans_py(row.get("spans"))
    return registros, resumo
