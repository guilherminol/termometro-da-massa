"""Contrato de métricas do ladder (RIGOR-06/07 — 04-01) + degrau LLM
zero-shot lido do cache silver v4 (D-43: ZERO chamada de rede).

Análogo (mold 04-PATTERNS): `src/termometro/annotate/kappa.py` — módulo puro
de métrica + relatório JSON auditável com identidade AFIRMADA antes de gravar
(T-02C-01: relatório que não fecha não é gravado).

Contratos:
- UM módulo de métrica para TODOS os degraus da fase (léxico 04-03,
  pré-treinado zero-shot 04-04, fine-tunado 04-04, comparação 04-05): mesmo
  escopo (as linhas COM classe do gold — sem_classe/nao_pontuável nunca
  pontuam, D-20/D-21), mesma ordem de classes, mesmo schema de relatório
  (RESEARCH Pattern 5 — Pitfall 10: ladder incomparável derruba a banca).
- `LABELS = ("positivo", "neutro", "negativo")` — idêntico a `kappa.CLASSES`
  (kappa.py:60, D-26). A igualdade é PINADA por teste (tests/
  test_ladder_metrics.py): nunca deixar ClassLabel/sklearn ordenar
  alfabeticamente (RESEARCH Pitfall 2 — permutação silenciosa de matriz com
  números plausíveis). TODA chamada sklearn recebe `labels=LABELS`
  explicitamente.
- Predição FORA das 3 classes sobre linha COM classe (ex.: sem_classe) é
  CONTADA COMO ERRO (`n_pred_sem_classe`), NUNCA excluída silenciosamente
  (decisão 5 da pesquisa lockada no contrato — T-04A-03: excluir fatia ou
  predição estranha para "melhorar" o número é tampering).
- `zero_division=0` CONSCIENTE (mold AI-SPEC D1): classe ausente num lado é
  0.0 com support 0 EXPLÍCITO ao lado no relatório — nunca um número que
  parece medir e não mede (RESEARCH Pitfall 7).
- Degrau `llm-zeroshot` = join gold × silver_labels.parquet restrito às
  partidas held-out Santos por mention_id: as predições v4 do professor JÁ
  EXISTEM no cache (707 linhas) — qualquer chamada nova de LLM aqui é
  violação direta de D-43. NENHUM import de client/openai/urllib neste
  módulo (o smoke real não dispara rede).
- Fatia `dificil` (flags D-31 já no gold) reportada SEMPRE junto com as
  MESMAS métricas (limitação declarada — critério 5 do ROADMAP); o relatório
  que omite a fatia não fecha o contrato do schema (T-04A-03).
- Relatório carrega APENAS métricas + contagens agregadas — nenhum texto
  cru/author_hash (T-04A-04; mold kappa-*.json).

Este módulo é Puro cálculo + I/O de relatório: NENHUMA chamada de rede,
NENHUM segredo (nada do Settings passa por aqui).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import json  # noqa: E402  (após o setdefault de PYTHONUTF8)
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from termometro.annotation_app.sampling import HELD_OUT_MATCH_IDS  # noqa: E402

# Ordem canônica das 3 classes (D-26, congelada dentro do prompt_version) —
# a MESMA de kappa.CLASSES (kappa.py:60); uma única ordem no projeto inteiro.
# Mudar aqui desalinha matriz/pesos/relatório — a igualdade é pinada por
# teste (RESEARCH Pitfall 2: ClassLabel/sklearn ordenariam alfabeticamente).
LABELS = ("positivo", "neutro", "negativo")

# Escopo do degrau: o gold congelado (D-27/D-37, avaliação ÚNICA da fase) tem
# 687 menções COM classe (707 − 20 sem_classe D-20/D-21). Pin de identidade:
# join que devolve outra contagem é emenda registrada, nunca silêncio.
ESCOPO_GOLD_COM_CLASSE = 687

GOLD_SET_NAME = "gold_set.parquet"
SILVER_CACHE_NAME = "silver_labels.parquet"

# Degraus MATERIALIZADOS em parquet (schema único: mention_id, pred[, probs])
# e o plano que os entrega — insumo ausente → ValueError/FileNotFoundError
# NOMEANDO o entregador (nunca ladder incompleto em silêncio).
PLANOS_ENTREGADORES = {
    "lexico": "04-03",
    "pretrained-zeroshot": "04-04",
    "finetuned": "04-04",
}

# Janela de empate com o professor (Pitfall 1 do RESEARCH): o fine-tunado
# pode EMPATAR com o LLM zero-shot — o empate é registrado como desfecho
# esperado-e-gerenciável que o gate D-41 resolve, NUNCA bug escondido.
JANELA_EMPATE_PROFESSOR = 0.02


def _sans_nan(row: dict) -> dict:
    """Normaliza NaN → None numa row lida de Parquet (mold silver.py:231-237 —
    pandas 3 devolve None como float('nan') no round-trip e NaN é truthy)."""
    return {
        k: (None if isinstance(v, float) and pd.isna(v) else v)
        for k, v in row.items()
    }


def n_por_classe(y_true, labels=LABELS) -> dict:
    """Suporte de cada classe no lado true DENTRO do escopo — todo número do
    relatório carrega seu n ao lado (mold kappa.n_por_classe; AI-SPEC D1)."""
    y_true = list(y_true)
    return {c: sum(1 for t in y_true if t == c) for c in labels}


def avaliar(y_true, y_pred, labels=LABELS) -> dict:
    """Métricas de UM degrau sobre o escopo COM classe (única função da fase —
    RIGOR-06/07 vivem ou morrem pela comparabilidade, RESEARCH Pattern 5).

    Filtra o escopo às posições cujo `y_true ∈ labels` (as linhas com classe
    do gold — sem_classe/nao_pontuável nunca pontuam, D-20/D-21) e devolve:
    {"n": len(escopo), "macro_f1": float, "por_classe": {classe:
    {precision, recall, f1, support}}, "matriz": 3×3 na ordem `labels`,
    "n_pred_sem_classe": predições FORA de `labels` no escopo (erro CONTADO,
    nunca excluído — decisão 5), "predicoes_fora_das_classes": contagem por
    valor fora}. `labels=labels` EXPLÍCITO em toda chamada sklearn (nunca
    ordem alfabética inferida); `zero_division=0` CONSCIENTE — o support de
    cada classe acompanha todo valor no relatório (mold AI-SPEC D1). A matriz
    do sklearn exclui os pares com predição fora de `labels` — ela fecha com
    `n − n_pred_sem_classe` (os erros fora de classe ficam contados ao lado).
    """
    y_true, y_pred = list(y_true), list(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"avaliar: y_true ({len(y_true)}) e y_pred ({len(y_pred)}) com "
            "tamanhos divergentes — alinhamento por mention_id violado; "
            "métrica de vetores desalinhados fabrica número (T-03D-03)"
        )
    escopo = [i for i in range(len(y_true)) if y_true[i] in labels]
    if not escopo:
        raise ValueError(
            "avaliar: nenhum par com classe no escopo (join vazio) — métrica "
            "de vetor vazio não existe; verifique o alinhamento antes de "
            "reportar"
        )
    t = [y_true[i] for i in escopo]
    p = [y_pred[i] for i in escopo]
    prec, rec, f1s, sup = precision_recall_fscore_support(
        t, p, labels=labels, zero_division=0
    )
    por_classe = {
        c: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1s[i]),
            "support": int(sup[i]),
        }
        for i, c in enumerate(labels)
    }
    fora: dict = {}
    for pv in p:
        if pv not in labels:
            fora[str(pv)] = fora.get(str(pv), 0) + 1
    return {
        "n": len(escopo),
        "macro_f1": float(
            f1_score(t, p, labels=labels, average="macro", zero_division=0)
        ),
        "por_classe": por_classe,
        "matriz": confusion_matrix(t, p, labels=labels).tolist(),
        "n_pred_sem_classe": sum(fora.values()),
        "predicoes_fora_das_classes": fora,
    }


def predicoes_llm_zeroshot(
    paths, escopo_esperado: int = ESCOPO_GOLD_COM_CLASSE
) -> tuple[list, list, dict]:
    """Degrau LLM zero-shot (RIGOR-07 degrau 3) DO CACHE — zero chamada nova.

    Lê `data/gold/gold_set.parquet` (mold _sans_nan), mantém as linhas COM
    classe (`label ∈ LABELS` — o escopo do degrau) e faz join por mention_id
    com `data/gold/silver/silver_labels.parquet` restrito às partidas
    held-out Santos (`HELD_OUT_MATCH_IDS` importada de annotation_app.sampling
    — reexport mold silver.py:69-74, NUNCA lista paralela de match_id).

    Identidade AFIRMADA antes de devolver (violação → ValueError; mold
    kappa.py:170-197 — join que não fecha não reporta, T-03D-03):
    - mention_id sem duplicata no join (join desalinhado fabricaria métrica);
    - n pares == n gold com classe (join fecha — nenhuma menção perdida);
    - n gold com classe == `escopo_esperado` (default ESCOPO_GOLD_COM_CLASSE
      = 687 — pin do gold congelado D-27/D-37; divergência é emenda, nunca
      silêncio; o parâmetro existe para o mundo sintético dos testes);
    - UMA tupla distinta (model_id, prompt_version) nas linhas do join — a
      v4 congelada; anotador misturado no corpus é violação D-35.

    Devolve (y_true, y_pred, meta) alinhados por mention_id, onde meta carrega
    a tupla, as contagens e os flags `dificil` do gold (fatia de ironia — o
    relatório SEMPRE a reporta junto, T-04A-03). ZERO chamada de rede: este
    módulo não importa client/openai/urllib (D-43 — gastar aqui é violação
    direta).
    """
    gold_path = Path(paths.data_gold) / GOLD_SET_NAME
    silver_path = Path(paths.data_gold) / "silver" / SILVER_CACHE_NAME
    if not gold_path.exists():
        raise FileNotFoundError(
            f"gold set não encontrado: {gold_path} — o degrau LLM zero-shot "
            "avalia o professor v4 contra o gold congelado (D-27/D-37); nada "
            "a re-derivar (o gold NUNCA é re-gerado para avaliar)"
        )
    if not silver_path.exists():
        raise FileNotFoundError(
            f"cache silver não encontrado: {silver_path} — rode "
            "`uv run termometro-silver` (piloto D-37 + treino 03-05) antes do "
            "degrau; as predições v4 sobre o held-out JÁ estão no cache — "
            "NUNCA chamada nova de LLM aqui (D-43)"
        )
    gold = pd.read_parquet(gold_path)
    com_classe = gold[gold["label"].isin(LABELS)]
    silver = pd.read_parquet(silver_path)
    fatia_held = silver[silver["match_id"].isin(HELD_OUT_MATCH_IDS)]
    if fatia_held["mention_id"].duplicated().any():
        duplicados = sorted(
            fatia_held.loc[fatia_held["mention_id"].duplicated(), "mention_id"]
            .astype(str)
            .unique()
        )
        raise ValueError(
            f"degrau llm-zeroshot: mention_id duplicado na fatia held-out do "
            f"cache silver ({duplicados[:5]}…) — o cache é 1 linha por menção "
            "por tupla (D-24); join que não alinha não reporta (T-03D-03)"
        )
    j = com_classe.merge(
        fatia_held[["mention_id", "label", "model_id", "prompt_version"]],
        on="mention_id",
        how="inner",
        suffixes=("_gold", "_pred"),
    )
    if j["mention_id"].duplicated().any():
        duplicados = sorted(
            j.loc[j["mention_id"].duplicated(), "mention_id"]
            .astype(str)
            .unique()
        )
        raise ValueError(
            f"degrau llm-zeroshot: mention_id duplicado no join gold×silver "
            f"({duplicados[:5]}…) — alinhamento por mention_id violado; "
            "relatório que não alinha não é gravado (T-03D-03)"
        )
    if len(j) != len(com_classe):
        perdidos = sorted(
            set(com_classe["mention_id"].astype(str))
            - set(j["mention_id"].astype(str))
        )
        raise ValueError(
            f"degrau llm-zeroshot: join não fecha — {len(j)} pares != "
            f"{len(com_classe)} linhas do gold com classe ({perdidos[:5]}…) — "
            "nenhuma menção do escopo pode ficar sem predição do professor; "
            "relatório que não fecha não é gravado (T-02C-01)"
        )
    if len(com_classe) != escopo_esperado:
        raise ValueError(
            f"degrau llm-zeroshot: escopo do gold com classe mudou — "
            f"{len(com_classe)} != {escopo_esperado} (ESCOPO_GOLD_COM_CLASSE "
            "— gold congelado D-27/D-37; divergência é EMENDA registrada, "
            "nunca silêncio)"
        )
    tuplas = sorted(
        {
            (str(r.get("model_id")), str(r.get("prompt_version")))
            for r in (_sans_nan(rec) for rec in j.to_dict("records"))
        }
    )
    if len(tuplas) != 1:
        raise ValueError(
            f"degrau llm-zeroshot: MAIS de uma tupla de anotador no join: "
            f"{tuplas} — nunca misturar anotador no meio do corpus (D-35); "
            "o κ do degrau mede O anotador de produção"
        )
    j = j.sort_values("mention_id", kind="stable")
    y_true = [str(v) for v in j["label_gold"].tolist()]
    y_pred = [str(v) for v in j["label_pred"].tolist()]
    flags_dificil = (
        j["dificil"].fillna(False).astype(bool).tolist()
        if "dificil" in j.columns
        else [False] * len(j)
    )
    n_dificil_gold = (
        int(gold["dificil"].fillna(False).astype(bool).sum())
        if "dificil" in gold.columns
        else None
    )
    meta = {
        "degrau": "llm-zeroshot",
        "tupla": {"model_id": tuplas[0][0], "prompt_version": tuplas[0][1]},
        "n_pares": len(j),
        "n_gold_com_classe": int(len(com_classe)),
        "n_silver_held_out": int(len(fatia_held)),
        "flags_dificil": flags_dificil,
        # fatia dificil do gold INTEIRO (inclui as sem_classe — 257 reais no
        # gold congelado; as avaliáveis dentro dela são as com classe, 253)
        "n_dificil_gold": n_dificil_gold,
    }
    return y_true, y_pred, meta


def relatorio_degrau(
    nome: str,
    y_true,
    y_pred,
    paths,
    tupla: dict | None = None,
    gold_flags=None,
    n_dificil_gold: int | None = None,
) -> dict:
    """Relatório JSON auditável de UM degrau (mold kappa.py:170-236).

    Métricas do `avaliar()` no escopo completo + fatia `dificil` SEMPRE junto
    (T-04A-03: o relatório que omite a fatia não fecha o contrato do schema —
    `gold_flags` é obrigatório). A fatia carrega os DOIS números honestamente:
    `n` = a fatia de ironia do gold INTEIRO quando `n_dificil_gold` é
    informado pelo caller (257 reais no gold congelado — inclui as sem_classe)
    ou, no mundo sintético/tests, as linhas com flag alinhadas aos vetores; e
    `n_com_classe` = linhas avaliáveis dentro dela (as com classe — sem_classe
    nunca pontua, D-20/D-21); as métricas são computadas SÓ sobre as
    avaliáveis (a função `avaliar` permanece pura).

    Grava `logs/audit/ladder-<nome>[-<model_id com / → ->@<prompt_version>].json`
    (anti-clobber mold kappa.py:224-233; tupla só existe no degrau LLM — os
    outros degraus gravam ladder-<nome>.json). `json.dumps` ensure_ascii=False
    indent=2 UTF-8; devolve o relatório com o caminho relativo (try/except
    ValueError mold kappa.py:236). Nenhum texto cru/author_hash no JSON
    (T-04A-04 — só métricas + contagens).
    """
    if gold_flags is None:
        raise ValueError(
            "relatorio_degrau: gold_flags ausente — a fatia dificil é "
            "reportada SEMPRE junto (T-04A-03: o relatório que omite a fatia "
            "não fecha o contrato do schema); passe os flags D-31 do gold"
        )
    y_true, y_pred = list(y_true), list(y_pred)
    flags = [bool(f) for f in gold_flags]
    if len(flags) != len(y_true):
        raise ValueError(
            f"relatorio_degrau: gold_flags ({len(flags)}) e y_true "
            f"({len(y_true)}) com tamanhos divergentes — a fatia precisa "
            "cobrir o MESMO escopo alinhado do degrau"
        )
    if n_dificil_gold is not None:
        n_com_flag_alinhadas = sum(flags)
        if n_dificil_gold < n_com_flag_alinhadas:
            raise ValueError(
                f"relatorio_degrau: n_dificil_gold ({n_dificil_gold}) < "
                f"flags alinhadas ao escopo ({n_com_flag_alinhadas}) — a "
                "fatia do gold inteiro nunca é menor que a fatia avaliável; "
                "chamador passou contagens de tabelas diferentes"
            )
    metricas = avaliar(y_true, y_pred)
    idx_dif = [i for i, f in enumerate(flags) if f]
    dif = avaliar(
        [y_true[i] for i in idx_dif], [y_pred[i] for i in idx_dif]
    ) if idx_dif else {
        "n": 0,
        "macro_f1": float("nan"),
        "por_classe": {
            c: {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
            for c in LABELS
        },
        "matriz": [[0] * len(LABELS) for _ in LABELS],
        "n_pred_sem_classe": 0,
        "predicoes_fora_das_classes": {},
    }
    fatia = {
        **dif,
        "n": len(idx_dif) if n_dificil_gold is None else int(n_dificil_gold),
        "n_com_classe": dif["n"],
    }
    # distribuição de predições no escopo: classes canônicas + valores fora
    # (ex.: sem_classe) contados EXPLICITAMENTE — nada some do relatório
    escopo_idx = [i for i in range(len(y_true)) if y_true[i] in LABELS]
    distribuicao = {c: 0 for c in LABELS}
    for i in escopo_idx:
        pv = str(y_pred[i])
        distribuicao[pv] = distribuicao.get(pv, 0) + 1
    report = {
        "nome": nome,
        "gerado_em": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tupla": tupla,
        "n": metricas["n"],
        "macro_f1": metricas["macro_f1"],
        "por_classe": metricas["por_classe"],
        "matriz": metricas["matriz"],
        "n_por_classe": n_por_classe(y_true),
        "distribuicao_pred": distribuicao,
        "n_pred_sem_classe": metricas["n_pred_sem_classe"],
        "predicoes_fora_das_classes": metricas["predicoes_fora_das_classes"],
        "fatia_dificil": fatia,
    }
    report_dir = Path(paths.logs_cost).parent / "audit"
    report_dir.mkdir(parents=True, exist_ok=True)
    if tupla:
        sufixo = (
            f"{str(tupla.get('model_id', '')).replace('/', '-')}"
            f"@{tupla.get('prompt_version', '')}"
        )
        report_path = report_dir / f"ladder-{nome}-{sufixo}.json"
    else:
        report_path = report_dir / f"ladder-{nome}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    try:
        report["relatorio"] = report_path.relative_to(Path(paths.root)).as_posix()
    except ValueError:  # pragma: no cover — paths fora do root (testes)
        report["relatorio"] = str(report_path)
    return report


# ---------------------------------------------------------------------------
# Ladder completo (04-05) — comparação dos degraus no MESMO escopo/métrica
# ---------------------------------------------------------------------------


def pares_degrau_parquet(
    paths, degrau: str, escopo_esperado: int = ESCOPO_GOLD_COM_CLASSE
) -> tuple[list, list, list, "int | None"]:
    """(y_true, y_pred, flags_dificil, n_dificil_gold) de UM degrau parquet.

    Lê `data/predictions/ladder-<degrau>.parquet` (schema único do ladder:
    mention_id, pred[, prob_<classe>]) e faz o MESMO join por mention_id
    contra o gold congelado usado pelo degrau LLM (predicoes_llm_zeroshot) —
    identidade AFIRMADA antes de devolver (mold kappa.py:170-197):
    - mention_id duplicado no parquet → ValueError (T-03D-03);
    - mention do gold SEM predição → FileNotFoundError nomeando o PLANO
      ENTREGADOR do degrau (lexico → 04-03; pretrained-zeroshot/finetuned →
      04-04 — insumo ausente é recusado, nunca ladder incompleto);
    - escopo ≠ `escopo_esperado` → ValueError (divergência é EMENDA).
    """
    entregador = PLANOS_ENTREGADORES.get(degrau)
    if entregador is None:
        raise ValueError(
            f"pares_degrau_parquet: degrau desconhecido '{degrau}' — os "
            "parquets materializados são "
            + ", ".join(sorted(PLANOS_ENTREGADORES))
        )
    pred_path = Path(paths.data_predictions) / f"ladder-{degrau}.parquet"
    gold_path = Path(paths.data_gold) / GOLD_SET_NAME
    if not pred_path.exists():
        raise FileNotFoundError(
            f"parquet do degrau '{degrau}' não encontrado: {pred_path} — "
            f"o degrau é entregue pelo plano {entregador} "
            f"(ladder-{degrau}.parquet no schema único do ladder; rode o "
            "comando entregador antes do --degrau todos)"
        )
    if not gold_path.exists():
        raise FileNotFoundError(
            f"gold set não encontrado: {gold_path} — os degraus avaliam o "
            "gold congelado (D-27/D-37); nada a re-derivar"
        )
    gold = pd.read_parquet(gold_path)
    com_classe = gold[gold["label"].isin(LABELS)]
    pred = pd.read_parquet(pred_path)
    if pred["mention_id"].duplicated().any():
        duplicados = sorted(
            pred.loc[pred["mention_id"].duplicated(), "mention_id"]
            .astype(str)
            .unique()
        )
        raise ValueError(
            f"degrau {degrau}: mention_id duplicado no parquet de predição "
            f"({duplicados[:5]}…) — o ladder é 1 linha por menção "
            "(D-24); join que não alinha não reporta (T-03D-03)"
        )
    j = com_classe.merge(
        pred[["mention_id", "pred"]], on="mention_id", how="inner"
    )
    if len(j) != len(com_classe):
        perdidos = sorted(
            set(com_classe["mention_id"].astype(str))
            - set(j["mention_id"].astype(str))
        )
        raise FileNotFoundError(
            f"degrau {degrau}: {len(j)} pares != {len(com_classe)} linhas do "
            f"gold com classe ({perdidos[:5]}…) — parquet incompleto ou de "
            f"outro escopo; o degrau é entregue pelo plano {entregador} "
            "(predição AUSENTE para menção do escopo nunca é silêncio)"
        )
    if len(com_classe) != escopo_esperado:
        raise ValueError(
            f"degrau {degrau}: escopo do gold com classe mudou — "
            f"{len(com_classe)} != {escopo_esperado} (ESCOPO_GOLD_COM_CLASSE; "
            "divergência é EMENDA registrada, nunca silêncio)"
        )
    j = j.sort_values("mention_id", kind="stable")
    y_true = [str(v) for v in j["label"].tolist()]
    y_pred = [str(v) for v in j["pred"].tolist()]
    flags = (
        j["dificil"].fillna(False).astype(bool).tolist()
        if "dificil" in j.columns
        else [False] * len(j)
    )
    n_dificil_gold = (
        int(gold["dificil"].fillna(False).astype(bool).sum())
        if "dificil" in gold.columns
        else None
    )
    return y_true, y_pred, flags, n_dificil_gold


def _entrada_degrau(y_true, y_pred, flags, n_dificil_gold) -> dict:
    """Entrada comparável de UM degrau (a MESMA avaliar() para todos)."""
    metricas = avaliar(y_true, y_pred)
    idx_dif = [i for i, f in enumerate(flags) if f]
    dif = (
        avaliar([y_true[i] for i in idx_dif], [y_pred[i] for i in idx_dif])
        if idx_dif
        else {
            "n": 0,
            "macro_f1": float("nan"),
            "por_classe": {
                c: {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
                for c in LABELS
            },
            "matriz": [[0] * len(LABELS) for _ in LABELS],
            "n_pred_sem_classe": 0,
            "predicoes_fora_das_classes": {},
        }
    )
    fatia = {
        **dif,
        "n": len(idx_dif) if n_dificil_gold is None else int(n_dificil_gold),
        "n_com_classe": dif["n"],
    }
    escopo_idx = [i for i in range(len(y_true)) if y_true[i] in LABELS]
    distribuicao = {c: 0 for c in LABELS}
    for i in escopo_idx:
        distribuicao[str(y_pred[i])] = distribuicao.get(str(y_pred[i]), 0) + 1
    return {
        "n": metricas["n"],
        "macro_f1": metricas["macro_f1"],
        "por_classe": metricas["por_classe"],
        "matriz": metricas["matriz"],
        "n_por_classe": n_por_classe(y_true),
        "distribuicao_pred": distribuicao,
        "n_pred_sem_classe": metricas["n_pred_sem_classe"],
        "predicoes_fora_das_classes": metricas["predicoes_fora_das_classes"],
        "fatia_dificil": fatia,
    }


def relatorio_ladder_todos(paths, gerado_em: str | None = None) -> dict:
    """Ladder COMPLETO (04-05, RIGOR-07) — os degraus comparáveis em UM
    relatório com veredito estrutural da barra D-40.

    TODOS os degraus passam pela MESMA `avaliar()` sobre O MESMO escopo (as
    687 linhas com classe do gold — Pitfall 10: ladder incomparável é o que
    a banca derruba):
    - llm-zeroshot via `predicoes_llm_zeroshot()` (cache v4, D-43);
    - lexico / pretrained-zeroshot / finetuned via `pares_degrau_parquet()`
      (join por mention_id; parquet ausente nomeia o plano entregador).
    O y_true de todos é AFIRMADO idêntico (mesmas linhas, mesma ordem) —
    métrica sobre vetores desalinhados fabrica comparação (T-03D-03).

    `veredito_d40` (D-40: o fine-tunado deve ter o melhor macro-F1 no gold,
    acima de TODOS os degraus — sem piso absoluto): margem
    macro_f1(finetuned) − macro_f1(degrau) por degrau + flag de empate com o
    professor na janela ±0.02 do Pitfall 1 — o empate é desfecho
    esperado-e-gerenciável que o gate D-41 resolve, NUNCA bug escondido
    (proibição do plano).

    Grava `logs/audit/ladder-todos-<gerado_em>.json` (gerado_em no NOME —
    relatório de fechamento histórico, anti-clobber por timestamp; sem ':'
    no nome do arquivo — Windows proíbe o caractere). Devolve o relatório
    com o caminho relativo.
    """
    y_llm, pred_llm, meta_llm = predicoes_llm_zeroshot(paths)
    n_dificil_gold = meta_llm["n_dificil_gold"]
    degraus: dict = {
        "llm-zeroshot": _entrada_degrau(
            y_llm, pred_llm, meta_llm["flags_dificil"], n_dificil_gold
        )
    }
    tupla_llm = meta_llm["tupla"]
    for degrau in sorted(PLANOS_ENTREGADORES):
        yt, yp, flags, ndg = pares_degrau_parquet(paths, degrau)
        if (
            ndg is not None
            and n_dificil_gold is not None
            and ndg != n_dificil_gold
        ):
            raise ValueError(
                f"degrau {degrau}: n_dificil_gold ({ndg}) diverge do degrau "
                f"LLM ({n_dificil_gold}) — os degraus avaliam o MESMO gold "
                "congelado; tabela incomparável não é gravada (Pitfall 10)"
            )
        if yt != y_llm:
            raise ValueError(
                f"degrau {degrau}: y_true diverge do degrau LLM — o join por "
                "mention_id alinhou linhas diferentes; métrica sobre vetores "
                "desalinhados fabrica comparação (T-03D-03/Pitfall 10)"
            )
        degraus[degrau] = _entrada_degrau(yt, yp, flags, n_dificil_gold)

    mf_ft = degraus["finetuned"]["macro_f1"]
    mf_professor = degraus["llm-zeroshot"]["macro_f1"]
    margens = {
        d: float(mf_ft - degraus[d]["macro_f1"])
        for d in degraus
        if d != "finetuned"
    }
    veredito = {
        "barra": "D-40: o fine-tunado deve ter o melhor macro-F1 no gold, "
        "acima de TODOS os degraus (sem piso absoluto)",
        "macro_f1_fine_tunado": float(mf_ft),
        "margens": margens,
        "fine_tunado_venceu": {
            d: bool(mf_ft > degraus[d]["macro_f1"])
            for d in degraus
            if d != "finetuned"
        },
        "venceu_todos": bool(all(m > 0 for m in margens.values())),
        "empate_com_professor": bool(
            abs(mf_ft - mf_professor) <= JANELA_EMPATE_PROFESSOR
        ),
        "janela_empate": JANELA_EMPATE_PROFESSOR,
    }
    report = {
        "gerado_em": gerado_em
        or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "escopo": ESCOPO_GOLD_COM_CLASSE,
        "tupla_professor": tupla_llm,
        "degraus": degraus,
        "veredito_d40": veredito,
    }
    report_dir = Path(paths.logs_cost).parent / "audit"
    report_dir.mkdir(parents=True, exist_ok=True)
    # gerado_em no NOME (relatório de fechamento histórico, anti-clobber por
    # timestamp); carimbo SEM ':' — Windows proíbe o caractere em nome de
    # arquivo
    carimbo = gerado_em or time.strftime("%Y-%m-%dT%H%M%SZ", time.gmtime())
    report_path = report_dir / f"ladder-todos-{carimbo}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    try:
        report["relatorio"] = report_path.relative_to(
            Path(paths.root)
        ).as_posix()
    except ValueError:  # pragma: no cover — paths fora do root (testes)
        report["relatorio"] = str(report_path)
    return report
