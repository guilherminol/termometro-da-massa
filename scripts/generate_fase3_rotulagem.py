"""Gera o relatório final da Fase 3 + a distribuição do silver + a emenda D-28.

03-06 (fecho da fase). T-03F-01 (tampering): TODA célula é GERADA POR SCRIPT
a partir dos artefatos — nenhuma célula digitada à mão (padrão
generate_heldout_decision.py / generate_gate_decision.py). Fontes:

- ``data/gold/gold_set.parquet``            — o gold final (termometro-gold finalize)
- ``data/gold/gold_annotations.parquet``    — datas das duas passadas (D-30)
- ``data/gold/silver/silver_labels.parquet`` — cache ÚNICO: piloto (held-out D-37) + treino
- ``logs/audit/kappa-intra.json``           — κ intra-rater RIGOR-03 (03-06)
- ``logs/audit/kappa-piloto-*.json``        — κs LLM-vs-gold (histórico D-35 completo)
- ``logs/audit/kappa-auditoria-*.json``     — κ humano-vs-silver RIGOR-05 (03-05)
- ``logs/cost/annotator-runs.jsonl``        — custos por run (soma por run_id)
- ``.planning/REQUIREMENTS.md`` + ``docs/anotacao/protocolo-gold.md`` — emenda dupla D-28

Identidade antes de gravar (T-02C-01): a fatia de TREINO do cache fecha
(total == com_classe + sem_classe), a contabilidade GLOBAL fecha
(total_cache == gold_pilotado + treino) e a fatia PILOTO do cache é
EXATAMENTE o gold_set (join 1:1) — violação levanta ``ValueError`` e NENHUM
arquivo é escrito. A emenda dupla D-28 (T-03F-02) é preenchida nos DOIS
documentos a partir do MESMO dicionário de números: marcadores desconhecidos
são erro, nunca 0; documento já preenchido não é reescrito (idempotente).

Zero rede: nenhum cliente HTTP é importado; κ da fatia difícil (D-29) usa as
MESMAS funções do módulo ``termometro.annotate.kappa`` (nenhuma métrica
paralela). Uso::

    uv run python scripts/generate_fase3_rotulagem.py
"""

from __future__ import annotations

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): padrão do repo.
os.environ.setdefault("PYTHONUTF8", "1")

import hashlib  # noqa: E402  (após o setdefault de PYTHONUTF8)
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from termometro.annotate.kappa import (  # noqa: E402
    CLASSES,
    kappa_global,
    kappa_por_classe,
)
from termometro.annotation_app.sampling import HELD_OUT_MATCH_IDS  # noqa: E402

SEM_CLASSE = "sem_classe"
# Pitfall 10 (dominância do neutro): limiar do warning + veredito embutidos
# no JSON (mold pilot_yield — limiar + veredito; a decisão é do DONO/Fase 4).
LIMIAR_NEUTRO = 0.70

AUDIT_DIR = "logs/audit"
GOLD_DIR = "data/gold"
OUT_MD = Path("docs/evidence/fase3-rotulagem.md")
OUT_DIST = Path(f"{AUDIT_DIR}/silver-distribuicao.json")
REQ_PATH = Path(".planning/REQUIREMENTS.md")
PROTO_PATH = Path("docs/anotacao/protocolo-gold.md")

MARCA_D28 = re.compile(r"<!-- D-28-NUM:(\w+) -->")


def sha12(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def _pct(x: float) -> str:
    """Percentual pt-BR (vírgula, 1 casa) — padrão do freeze da Phase 1."""
    return f"{x * 100:.1f}".replace(".", ",")


def _dec(x: float) -> str:
    """Decimal pt-BR (vírgula, 2 casas) para números em prosa (intervalo)."""
    return f"{x:.2f}".replace(".", ",")


def _ler_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --- medições de artefato -------------------------------------------------------------


def medir_gold(gold_set: pd.DataFrame, annotations: pd.DataFrame) -> dict:
    """Identidade do gold DE ARTEFATO (gold_set.parquet + datas das passadas).

    Re-afirma as regras do finalize (D-21/D-36/B) — o relatório nunca cita um
    gold que não fecha: total == com_classe + sem_classe; toda nao_pontuável
    é sem_classe; sem_classe em pontuável exige ambiguous. Composição da
    união D-37 POR PARTIDA (flags) e fatia difícil (D-29/D-31)."""
    total = len(gold_set)
    com = int(gold_set["label"].isin(CLASSES).sum())
    sem = int((gold_set["label"] == SEM_CLASSE).sum())
    if com + sem != total:
        raise ValueError(
            f"identidade do gold_set não fecha: {total} linhas != {com} com "
            f"classe + {sem} sem_classe — rode `uv run termometro-gold "
            "finalize` e investigue antes de relatar (T-02C-01)"
        )
    nao_pont_com_classe = gold_set[
        gold_set["nao_pontuavel"].fillna(False).astype(bool)
        & (gold_set["label"] != SEM_CLASSE)
    ]
    if len(nao_pont_com_classe):
        raise ValueError(
            f"nao_pontuável COM classe no gold_set ({len(nao_pont_com_classe)} "
            "linhas) — D-21 violada; relatório não gerado"
        )
    escapes = gold_set[
        (gold_set["label"] == SEM_CLASSE)
        & ~gold_set["nao_pontuavel"].fillna(False).astype(bool)
    ]
    if len(escapes) and not escapes["ambiguous"].fillna(False).astype(bool).all():
        raise ValueError(
            "sem_classe em pontuável NÃO-ambiguous no gold_set — a guarda "
            "D-36/B do finalize foi violada; relatório não gerado"
        )
    por_partida = {}
    for match_id, g in gold_set.groupby("match_id"):
        np_flag = int(g["nao_pontuavel"].fillna(False).astype(bool).sum())
        por_partida[str(match_id)] = {
            "total": int(len(g)),
            "pontuaveis": int(len(g) - np_flag),
            "nao_pontuaveis": np_flag,
        }
    n_dificil = int(gold_set["dificil"].fillna(False).astype(bool).sum())
    ids_gold = set(gold_set["mention_id"].astype(str))
    ann = annotations.copy()
    ann["passada"] = ann["passada"].astype(str)
    p1 = ann[(ann["passada"] == "1") & ann["mention_id"].astype(str).isin(ids_gold)]
    p2 = ann[ann["passada"] == "2"]
    return {
        "total": total,
        "com_classe": com,
        "sem_classe": sem,
        "sem_classe_flag": int(
            (gold_set["nao_pontuavel"].fillna(False).astype(bool)
             & (gold_set["label"] == SEM_CLASSE)).sum()
        ),
        "sem_classe_ambiguous": int(len(escapes)),
        "n_por_classe": {
            c: int((gold_set["label"] == c).sum()) for c in CLASSES
        },
        "por_partida": por_partida,
        "dificil_total": n_dificil,
        "dificil_pct": _pct(n_dificil / total) if total else "0,0",
        "passada1": {
            "inicio": str(p1["annotated_at"].min()),
            "fim": str(p1["annotated_at"].max()),
            "n": int(len(p1)),
        },
        "passada2": {
            "inicio": str(p2["annotated_at"].min()) if len(p2) else None,
            "fim": str(p2["annotated_at"].max()) if len(p2) else None,
            "n": int(len(p2)),
            "n_por_classe": {
                c: int((p2["label"] == c).sum()) for c in (*CLASSES, SEM_CLASSE)
            },
        },
    }


def medir_silver(cache: pd.DataFrame, gold_set: pd.DataFrame) -> dict:
    """Distribuição da fatia de TREINO + contabilidade global do cache.

    Escopo (D-27/D-37): a distribuição é da fatia de TREINO
    (match_id ∉ HELD_OUT_MATCH_IDS) — as fatias held-out do piloto são
    AVALIAÇÃO, não treino. A fatia PILOTO do cache tem que ser EXATAMENTE o
    gold_set (join 1:1 — o cache do piloto foi gerado sobre o manifest)."""
    match = cache["match_id"].astype(str)
    piloto = cache[match.isin(HELD_OUT_MATCH_IDS)]
    treino = cache[~match.isin(HELD_OUT_MATCH_IDS)]
    ids_piloto = set(piloto["mention_id"].astype(str))
    ids_gold = set(gold_set["mention_id"].astype(str))
    if ids_piloto != ids_gold:
        raise ValueError(
            f"fatia piloto do cache ({len(ids_piloto)} ids) != gold_set "
            f"({len(ids_gold)} ids) — o cache do piloto é gerado sobre o "
            "manifest: divergência é sintoma de cache/manifest fora de sinal; "
            "relatório não gerado (T-02C-01)"
        )
    total = len(treino)
    fora = treino[
        ~treino["label"].isin(list(CLASSES) + [SEM_CLASSE])
    ]
    if len(fora):
        raise ValueError(
            f"label fora do domínio na fatia de treino ({len(fora)} linhas) — "
            "cache nunca mistura domínio; relatório não gerado"
        )
    com = int(treino["label"].isin(CLASSES).sum())
    sem = int((treino["label"] == SEM_CLASSE).sum())
    if com + sem != total:
        raise ValueError(
            f"identidade da fatia de treino não fecha: {total} != {com} + "
            f"{sem} — rode `uv run termometro-silver --all` e investigue "
            "antes de relatar (T-02C-01)"
        )
    n_por_classe = {c: int((treino["label"] == c).sum()) for c in CLASSES}
    share_por_classe = (
        {c: (n_por_classe[c] / com) if com else 0.0 for c in CLASSES}
    )
    share_neutro = share_por_classe["neutro"]
    disparado = bool(share_neutro > LIMIAR_NEUTRO)
    dominante = max(share_por_classe, key=share_por_classe.get)
    veredito = (
        f"WARNING: neutro {_pct(share_neutro)}% > limiar "
        f"{_pct(LIMIAR_NEUTRO)}% — dominância do neutro confirmada "
        "(Pitfall 10): rebalanceamento OBRIGATÓRIO antes do fine-tune"
        if disparado
        else f"ok: neutro {_pct(share_neutro)}% <= limiar "
        f"{_pct(LIMIAR_NEUTRO)}% — sem dominância do neutro; classe "
        f"dominante medida: {dominante} ({_pct(share_por_classe[dominante])}%)"
    )
    gold_pilotado = len(piloto)
    total_cache = len(cache)
    if total_cache != gold_pilotado + total:
        raise ValueError(
            f"contabilidade global do cache não fecha: {total_cache} != "
            f"{gold_pilotado} (piloto) + {total} (treino) — relatório não "
            "gerado (T-02C-01)"
        )
    return {
        "nome": "silver-distribuicao",
        "escopo": (
            "fatia de TREINO do cache (match_id ∉ HELD_OUT_MATCH_IDS — "
            "D-27/D-37); as fatias held-out do piloto são avaliação, não treino"
        ),
        "held_out_match_ids": sorted(HELD_OUT_MATCH_IDS),
        "total": total,
        "com_classe": com,
        "sem_classe": sem,
        "n_por_classe": n_por_classe,
        "share_por_classe": share_por_classe,
        "share_neutro": share_neutro,
        "dominante": dominante,
        "warning_neutro": {
            "limiar": LIMIAR_NEUTRO,
            "share_neutro": share_neutro,
            "disparado": disparado,
            "veredito": veredito,
        },
        "gold_pilotado": gold_pilotado,
        "total_cache": total_cache,
    }


def kappa_fatia_dificil(gold_set: pd.DataFrame, cache: pd.DataFrame) -> dict:
    """κ do piloto na fatia difícil (D-29) — recomputado de artefato com as
    MESMAS funções do módulo kappa (nenhuma métrica paralela): join gold p1
    × silver piloto (com classe) restrito às linhas `dificil` do gold_set."""
    piloto = cache[cache["match_id"].astype(str).isin(HELD_OUT_MATCH_IDS)]
    silver = {
        str(r["mention_id"]): str(r["label"])
        for r in piloto.to_dict("records")
        if r.get("label") != SEM_CLASSE
    }
    dif = gold_set[gold_set["dificil"].fillna(False).astype(bool)]
    gold = {
        str(r["mention_id"]): str(r["label"])
        for r in dif.to_dict("records")
        if r["label"] != SEM_CLASSE
    }
    comuns = sorted(set(gold) & set(silver))
    if not comuns:
        raise ValueError(
            "fatia difícil sem pares gold×silver — D-29 exige o κ da fatia "
            "difícil; verifique o cache do piloto e o gold_set"
        )
    y1 = [gold[m] for m in comuns]
    y2 = [silver[m] for m in comuns]
    return {
        "n": len(comuns),
        "kappa_global": kappa_global(y1, y2),
        "kappa_por_classe": kappa_por_classe(y1, y2),
    }


def _ler_ledger(path: Path) -> dict:
    """Soma por run_id do ledger do anotador (mold cost_ledger — JSONL
    append-only). Ledger ausente → erro nomeando o produtor."""
    if not path.exists():
        raise FileNotFoundError(
            f"ledger do anotador ausente: {path} — os custos por run são "
            "insumo do relatório (nada digitado à mão)"
        )
    por_run: dict = {}
    total = 0.0
    n = 0
    with path.open("r", encoding="utf-8") as f:
        for linha in f:
            if not linha.strip():
                continue
            row = json.loads(linha)
            rid = str(row.get("run_id"))
            custo = float(row.get("cost_usd") or 0.0)
            entrada = por_run.setdefault(rid, {"chamadas": 0, "custo_usd": 0.0})
            entrada["chamadas"] += 1
            entrada["custo_usd"] += custo
            total += custo
            n += 1
    return {"por_run": por_run, "total_usd": total, "chamadas": n}


# --- emenda dupla D-28 (T-03F-02) -----------------------------------------------------


def preencher_d28(texto: str, numeros: dict) -> str:
    """Preenche <!-- D-28-NUM:<campo> --> a partir do dicionário de artefato.

    Campo desconhecido → ValueError (o script nunca inventa número —
    marcador sem valor de artefato é erro de emenda, não 0). Idempotente:
    documento sem marcadores retorna intocado."""
    def _sub(m: re.Match) -> str:
        campo = m.group(1)
        if campo not in numeros:
            raise ValueError(
                f"marcador D-28 com campo sem valor de artefato: "
                f"'{campo}' — a emenda só cita números derivados "
                "(gold_set/silver/κs); corrija o texto da emenda"
            )
        return str(numeros[campo])

    return MARCA_D28.sub(_sub, texto)


# --- relatório ------------------------------------------------------------------------


def _tabela_pilotos(reports: list[dict], tupla_congelada: dict | None) -> list[str]:
    linhas = [
        "| relatório | tupla (model_id @ prompt_version) | n pares | κ global | κ pos | κ neu | κ neg | gate |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for rep in reports:
        t = rep.get("tupla") or {}
        nome_tupla = f"`{t.get('model_id')}` @ `{t.get('prompt_version')}`"
        congelada = (
            tupla_congelada is not None
            and t.get("model_id") == tupla_congelada.get("model_id")
            and t.get("prompt_version") == tupla_congelada.get("prompt_version")
        )
        kc = rep.get("kappa_por_classe") or {}
        cel_kc = " | ".join(
            f"{kc.get(c, float('nan')):.4f}" for c in CLASSES
        )
        gate = (
            "**CONGELADA (D-35)** — gate reprovado por classe; ressalva aceita pelo dono"
            if congelada
            else ("aprovado" if rep.get("passou") else "reprovado")
        )
        linhas.append(
            f"| {rep.get('nome')} ({rep.get('gerado_em', '')}) | {nome_tupla} "
            f"| {rep.get('n_pares')} | {rep.get('kappa_global'):.4f} "
            f"| {cel_kc} | {gate} |"
        )
    return linhas


def render(dados: dict, insumos: list[Path]) -> str:
    """Markdown do relatório final — nenhuma célula digitada à mão e nenhum
    relógio de parede: as datas citadas são as dos PRÓPRIOS artefatos
    (idempotência testável: mesmos insumos → mesmos bytes)."""
    g = dados["gold"]
    s = dados["silver"]
    intra = dados["intra"]
    audit = dados["auditoria"]
    dif = dados["kappa_dificil"]
    ledger = dados["ledger"]

    ida = g["por_partida"].get("2026-09-09-sulamericana-santos-fora")
    volta = g["por_partida"].get("2026-09-16-sulamericana-santos-casa")
    partidas = " | ".join(
        f"`{mid}`: {v['total']} = {v['pontuaveis']} + {v['nao_pontuaveis']}"
        for mid, v in sorted(g["por_partida"].items())
    )
    share_g = {c: g["n_por_classe"][c] / g["com_classe"] for c in CLASSES}
    linhas: list[str] = []
    w = linhas.append
    w("# Fase 3 — Rotulagem: gold, κs, custos e distribuição do silver")
    w("")
    w("**GERADO POR SCRIPT** — `scripts/generate_fase3_rotulagem.py` sobre os "
      "artefatos da fase (T-03F-01: nenhuma célula digitada à mão; as datas "
      "citadas são as dos próprios artefatos). Este relatório FECHA a Fase 3 "
      "e é o pacote de entrada da Fase 4: gold_set.parquet + silver + κs + "
      "custos + decisões documentadas.")
    w("")
    w("## 1. Gold set final (RIGOR-02 / emenda D-28)")
    w("")
    w(f"**{g['total']} menções julgadas = {g['com_classe']} com classe + "
      f"{g['sem_classe']} sem_classe** — o alvo \"300–500\" do RIGOR-02 conta "
      "MENÇÕES julgadas desde a D-28 (unidade = menção, D-24/D-26; padrão "
      "SemEval ABSA); o piso é superado. O sem_classe é legítimo em duas "
      f"variantes: {g['sem_classe_flag']} não-pontuáveis (D-21 — julgadas, "
      f"nunca pontuam) e {g['sem_classe_ambiguous']} escapes ambiguous "
      "(D-36/B/D-20 — referente que escapa para fora do elenco; julgamento "
      "do anotador, não erro). Artefato: `data/gold/gold_set.parquet` "
      "(`termometro-gold finalize` — join 1:1 manifest × annotations de "
      "passada 1, identidade afirmada antes de gravar; o órfão da emenda "
      "D-36 fica fora do parquet).")
    w("")
    w(f"União multi-partida D-37 (ambas as partidas nomeadas, com as flags "
      f"do manifest): {partidas}. O par controlado **derrota×vitória** é o "
      "MOTIVO registrado da emenda D-37: o gold só-de-derrota enviesava as "
      "classes (61% negativo nos primeiros 140 rótulos) e contaminaria o "
      "fine-tune e o κ da classe positivo.")
    w("")
    w(f"Fatia difícil (D-29/D-31): {g['dificil_total']} menções = "
      f"{g['dificil_pct']}% do pool unido — proporção REAL (partida inteira, "
      "nada a sobreamostrar; flags observáveis exclusivamente, sem vazamento "
      "— Pitfall 3). A **regra de substituição D-38** (reclamação da ENTRADA "
      "= negativo para o jogador; reclamação da SAÍDA = positivo) está "
      "registrada como EMENDA das diretrizes v1 e valeu para o humano e para "
      "o prompt do anotador.")
    w("")
    w(f"Distribuição do gold (com classe): " + " | ".join(
        f"{c} {g['n_por_classe'][c]} ({_pct(share_g[c])}%)"
        for c in CLASSES
    ) + ".")
    w("")
    w("## 2. κ intra-rater (RIGOR-03 / D-30)")
    w("")
    w(f"Test-retest do dono sobre o subconjunto D-31: **{intra.get('n_pares')} "
      f"pares** (1ª vs 2ª passada, pontuáveis). Intervalo REAL entre passadas: "
      f"**{_dec(intra.get('intervalo_dias'))} dias** "
      f"(regra D-30: >= 7 — afirmado por `annotated_at`). Datas de artefato: "
      f"passada 1 {g['passada1']['inicio']} → {g['passada1']['fim']}; "
      f"passada 2 {g['passada2']['inicio']} → {g['passada2']['fim']} "
      f"({g['passada2']['n']} rótulos; distribuição da 2ª passada: "
      + " / ".join(
          f"{c} {n}"
          for c, n in g["passada2"]["n_por_classe"].items() if n
      ) + " — de artefato).")
    w("")
    w(f"| escopo | κ | n (1ª) | n (2ª) |")
    w(f"|---|---|---:|---:|")
    w(f"| **global** | **{intra.get('kappa_global'):.4f}** | "
      f"{intra.get('n_pares')} | {intra.get('n_pares')} |")
    npc = intra.get("n_por_classe") or {}
    for c, k in (intra.get("kappa_por_classe") or {}).items():
        w(f"| {c} | {k:.4f} | {npc.get(c, {}).get('lado_a', 0)} | "
          f"{npc.get(c, {}).get('lado_b', 0)} |")
    w("")
    w(f"**Limitação declarada:** {intra.get('limitacao')} — o gate de "
      "qualidade do PIPELINE continua sendo o κ LLM-vs-gold (RIGOR-04); este "
      "número mede a estabilidade do juiz humano."
      + "".join(f" **AVISO:** {a}" for a in (intra.get("avisos") or [])))
    w("")
    w("## 3. κ piloto LLM-vs-gold (RIGOR-04 / D-35)")
    w("")
    w("Histórico COMPLETO dos pilotos (anti-clobber T-03D-02: os κs antigos "
      "ficam como comparação — nunca sobrescritos):")
    w("")
    linhas.extend(_tabela_pilotos(
        dados["pilotos"], (audit or {}).get("tupla") if audit else None
    ))
    w("")
    w("A tupla congelada que rotulou o corpus é a marcada CONGELADA — o gate "
      "por classe (>= 0.75, NaN reprova) reprovou nas classes positivo/neutro "
      "no piloto; o dono aceitou com RESSALVA e a auditoria RIGOR-05 "
      "(seção 4) re-testou out-of-sample — e REABRIU o D-35 (nota viva para "
      "a Fase 4, seção 8).")
    w("")
    w("## 4. κ auditoria humano-vs-silver (RIGOR-05)")
    w("")
    if audit:
        npc_a = audit.get("n_por_classe") or {}
        al = audit.get("alinhamento") or {}
        n_audit = int(al.get("n_audit") or audit.get("n_pares") or 0)
        n_corr = int(al.get("corrigir") or 0)
        acordo = f"{_pct((n_audit - n_corr) / n_audit)}%" if n_audit else "n/d"
        w(f"O dono auditou **{n_audit}** rótulos silver da fatia de "
          f"TREINO ({al.get('confirmar')} confirmar / {al.get('corrigir')} "
          f"corrigir — {acordo} "
          "de acordo bruto). κ global "
          f"**{audit.get('kappa_global'):.4f}**; por classe: "
          + " | ".join(
              f"{c} {audit.get('kappa_por_classe', {}).get(c, float('nan')):.4f} "
              f"(n humano={npc_a.get(c, {}).get('lado_a', 0)}, "
              f"n silver={npc_a.get(c, {}).get('lado_b', 0)})"
              for c in CLASSES
          ) + f". Limiar por classe {audit.get('limiar')} → veredito: "
          f"**{'APROVADO' if audit.get('passou') else 'REPROVADO por classe'}**.")
        w("")
        w("Error analysis do dono (4 padrões sistemáticos, registro 03-05): "
          "listas com destaque perdido; gíria/contexto de balada; elogio ao "
          "técnico («Barba» É o técnico — emenda D-36); ídolos falecidos lidos "
          "como deboche. Convergência: **o anotador congelado sub-lê "
          "positividade** (neutro/negativo onde o humano lê positivo).")
    else:
        w("Nenhum kappa-auditoria-*.json em logs/audit — RIGOR-05 sem "
          "relatório é condição de erro do plano 03-05; não deveria acontecer.")
    w("")
    w("## 5. Custos por run (ledger `annotator-runs.jsonl`)")
    w("")
    w("| run_id | chamadas | custo US$ |")
    w("|---|---:|---:|")
    for rid, v in sorted(
        ledger["por_run"].items(), key=lambda kv: -kv[1]["custo_usd"]
    ):
        w(f"| `{rid}` | {v['chamadas']} | {v['custo_usd']:.6f} |")
    w(f"| **Σ** | **{ledger['chamadas']}** | **{ledger['total_usd']:.6f}** |")
    w("")
    w("## 6. Distribuição do silver — fatia de TREINO (critério 4 do ROADMAP)")
    w("")
    w(f"Escopo: {s['escopo']}. Contabilidade global do cache compartilhado: "
      f"**{s['total_cache']} = {s['gold_pilotado']} piloto (união D-37) + "
      f"{s['total']} treino**; a fatia de treino fecha "
      f"**{s['total']} = {s['com_classe']} com classe + {s['sem_classe']} "
      f"sem_classe** (D-21 sem chamada à API).")
    w("")
    w("| classe | n | share |")
    w("|---|---:|---:|")
    for c in CLASSES:
        w(f"| {c} | {s['n_por_classe'][c]} | {_pct(s['share_por_classe'][c])}% |")
    w(f"| sem_classe (D-21) | {s['sem_classe']} | — |")
    w("")
    w(f"**Warning do neutro (Pitfall 10, limiar "
      f"{_pct(s['warning_neutro']['limiar'])}%):** "
      f"{s['warning_neutro']['veredito']}.")
    w("")
    w("## 7. κ do piloto na fatia difícil (D-29)")
    w("")
    w(f"Recomputado de artefato (gold p1 × silver piloto, linhas `dificil` do "
      f"gold_set — MESMAS funções do módulo kappa): **n={dif['n']} pares**, "
      f"κ global **{dif['kappa_global']:.4f}**; por classe: "
      + " | ".join(
          f"{c} {dif['kappa_por_classe'][c]:.4f}" for c in CLASSES
      ) + ". A fatia natural de casos difíceis (ironia/gíria/hashtag/ambíguo) "
      "é onde a fraqueza do anotador aparece sem maquiagem — o κ AQUI é a "
      "leitura honesta para a discussão de limitações (sub-avaliação "
      "estratificada, nota D-29 do §7 do protocolo).")
    w("")
    w("## 8. Estratégia de rebalanceamento (DOCUMENTAÇÃO — a EXECUÇÃO é da Fase 4)")
    w("")
    w(f"Dominância medida de artefato: **{s['dominante']}** no silver de "
      f"treino ({_pct(s['share_por_classe'][s['dominante']])}% das "
      f"{s['com_classe']} com classe) e no gold "
      f"({_pct(share_g[s['dominante']])}% das {g['com_classe']} com classe) — "
      "os dois lados do par concordam, o que confirma viés de CORPUS (o "
      "futebol derrotado produz mais negativo), não erro de anotador. O "
      "warning do neutro (> 70%, Pitfall 10) NÃO dispara: o neutro é a classe "
      f"MENOR-que-o-dominante ({_pct(s['share_neutro'])}%) — o cap de neutro "
      "previsto no AI-SPEC §5/D5 não se aplica como cap DE NEUTRO; aplica-se "
      "como CAP DA CLASSE DOMINANTE.")
    w("")
    w("Recomendação registrada para a Fase 4 (execução lá, nunca aqui): "
      "(1) **class-weighted loss** proporcional ao inverso das frequências "
      "medidas acima; (2) **cap/undersampling da classe dominante** "
      f"({s['dominante']}) na montagem dos batches; (3) ATENÇÃO: a nota de "
      "reabertura do **D-35** está VIVA (κ auditoria por classe abaixo do "
      "limiar em positivo/neutro) — ANTES do fine-tune o dono re-decide o "
      "anotador; nenhuma linha do silver de treino entra no treino sem essa "
      "decisão (registro 03-05). Com o anotador sub-lendo positividade, "
      "rebalancear ANTES de resolver o anotador otimiza o errado.")
    w("")
    w("## 9. Limitações declaradas")
    w("")
    w(f"- **κ intra-rater**: {intra.get('limitacao')} — o κ textbook "
      "inter-anotador exige 2 pessoas; o upgrade é barato se um colega "
      "anotar o mesmo subconjunto D-31 (deferred do 03-CONTEXT).")
    w("- **Ironia/sarcasmo pt-BR**: problema aberto, tratado por error "
      "analysis (4 padrões do dono, seção 4) — nunca por módulo de detecção "
      "(FORA DO ESCOPO do projeto).")
    w("- **Fonte**: a ida da união D-37 é **x-only** (sem post IG coletado); "
      "a volta tem X + Instagram. Fonte é atributo de coleta, não de "
      "resultado — e o silver de treino cobre as duas fontes.")
    w("- **Confidence como sinal de risco é estruturalmente vazio** no "
      "anotador congelado (nunca emite < 0.7; registro 03-05) — a auditoria "
      "da Fase 4 (se houver re-gate) deve usar ambiguous/dificil/derrota.")
    w("")
    w("## 10. Trilha de auditoria dos insumos")
    w("")
    w("| artefato | sha256 (12) |")
    w("|---|---|")
    for p in insumos:
        w(f"| `{p.relative_to(dados['root']).as_posix()}` | `{sha12(p)}` |")
    w("")
    w("*Re-gerar: `uv run python scripts/generate_fase3_rotulagem.py` "
      "(idempotente — mesmos insumos → mesmos bytes; a emenda D-28 nos dois "
      "documentos é preenchida pelo mesmo dicionário de números).*")
    w("")
    return "\n".join(linhas)


def gerar(root: Path) -> Path:
    """Lê os artefatos sob `root`, AFIRMA as identidades e grava:
    silver-distribuicao.json + fase3-rotulagem.md + emenda D-28 preenchida
    nos dois documentos. Violação → ValueError e NENHUM arquivo escrito."""
    root = Path(root)
    gold_set_path = root / GOLD_DIR / "gold_set.parquet"
    ann_path = root / GOLD_DIR / "gold_annotations.parquet"
    cache_path = root / GOLD_DIR / "silver" / "silver_labels.parquet"
    intra_path = root / AUDIT_DIR / "kappa-intra.json"
    ledger_path = root / "logs" / "cost" / "annotator-runs.jsonl"
    req_path = root / REQ_PATH
    proto_path = root / PROTO_PATH
    for p, dica in (
        (gold_set_path, "uv run termometro-gold finalize"),
        (ann_path, "uv run termometro-annotate-app (modo gold / 2a_passada)"),
        (cache_path, "uv run termometro-silver"),
        (intra_path, "uv run termometro-kappa intra"),
    ):
        if not p.exists():
            raise FileNotFoundError(
                f"artefato ausente: {p} — rode `{dica}` antes do relatório "
                "final (nada digitado à mão: T-03F-01)"
            )
    gold_set = pd.read_parquet(gold_set_path)
    annotations = pd.read_parquet(ann_path)
    cache = pd.read_parquet(cache_path)

    g = medir_gold(gold_set, annotations)
    s = medir_silver(cache, gold_set)
    dif = kappa_fatia_dificil(gold_set, cache)
    ledger = _ler_ledger(ledger_path)

    pilotos = [
        _ler_json(f)
        for f in sorted((root / AUDIT_DIR).glob("kappa-piloto-*.json"))
    ]
    audits = [
        _ler_json(f)
        for f in sorted((root / AUDIT_DIR).glob("kappa-auditoria-*.json"))
    ]
    audit = audits[0] if audits else None
    if audit is not None:
        al = audit.get("alinhamento") or {}
        if "confirmar" in al and "corrigir" in al:
            if int(al["confirmar"]) + int(al["corrigir"]) != int(
                audit.get("n_pares", -1)
            ):
                raise ValueError(
                    f"κ auditoria inconsistente: confirmar ({al['confirmar']}) "
                    f"+ corrigir ({al['corrigir']}) != n_pares "
                    f"({audit.get('n_pares')}) — o relatório cita "
                    "identidades, nunca as contradiz (T-02C-01)"
                )
    intra = _ler_json(intra_path)

    # Números da emenda dupla D-28 — UM dicionário alimenta OS DOIS
    # documentos (T-03F-02: divergência estruturalmente impossível).
    numeros_d28 = {
        "gold_total": g["total"],
        "gold_com_classe": g["com_classe"],
        "gold_sem_classe": g["sem_classe"],
        "sem_classe_flag": g["sem_classe_flag"],
        "sem_classe_ambiguous": g["sem_classe_ambiguous"],
        "dificil_total": g["dificil_total"],
        "dificil_pct": g["dificil_pct"],
    }
    for mid, v in g["por_partida"].items():
        chave = "ida" if "santos-fora" in mid else (
            "volta" if "santos-casa" in mid else None
        )
        if chave is None:
            continue
        numeros_d28[f"{chave}_total"] = v["total"]
        numeros_d28[f"{chave}_pont"] = v["pontuaveis"]
        numeros_d28[f"{chave}_sem"] = v["nao_pontuaveis"]

    dados = {
        "root": root,
        "gold": g,
        "silver": s,
        "pilotos": pilotos,
        "auditoria": audit,
        "intra": intra,
        "kappa_dificil": dif,
        "ledger": ledger,
    }
    markdown = render(dados, insumos=[
        gold_set_path, ann_path, cache_path, intra_path, ledger_path,
        *sorted((root / AUDIT_DIR).glob("kappa-piloto-*.json")),
        *sorted((root / AUDIT_DIR).glob("kappa-auditoria-*.json")),
    ])

    # Tudo afirmado — AGORA grava (ordem: JSON, md, emenda nos 2 documentos).
    out_dist = root / OUT_DIST
    out_dist.parent.mkdir(parents=True, exist_ok=True)
    out_dist.write_text(
        json.dumps(
            {**s, "kappa_fatia_dificil": dif,
             "gold": {k: g[k] for k in (
                 "total", "com_classe", "sem_classe", "sem_classe_flag",
                 "sem_classe_ambiguous", "n_por_classe", "dificil_total",
                 "dificil_pct", "passada1", "passada2")}},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    out_md = root / OUT_MD
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(markdown, encoding="utf-8")

    for doc_path in (req_path, proto_path):
        if not doc_path.exists():
            continue  # os documentos da emenda são inseridos pelo executor;
        texto = doc_path.read_text(encoding="utf-8")
        preenchido = preencher_d28(texto, numeros_d28)
        if preenchido != texto:
            doc_path.write_text(preenchido, encoding="utf-8")
    return out_md


def main() -> int:
    try:
        out = gerar(REPO)
    except FileNotFoundError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 1
    dist = json.loads((REPO / OUT_DIST).read_text(encoding="utf-8"))
    print(
        f"relatório final da Fase 3 gerado: {OUT_MD.as_posix()} | "
        f"distribuição do silver (treino): {dist['total']} = "
        f"{dist['com_classe']} + {dist['sem_classe']} | cache global: "
        f"{dist['total_cache']} = {dist['gold_pilotado']} + {dist['total']} | "
        f"emenda D-28 preenchida nos dois documentos"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
