"""Gera docs/evidence/fase3-gate-kappa.md — pacote de decisão D-35 (03-04).

O markdown é GERADO POR SCRIPT (mold generate_heldout_decision.py — T-02E-01:
nenhuma célula digitada à mão). Fontes:

- ``logs/audit/kappa-piloto-*.json``       — κ global/por classe com n (o mais
  recente por mtime, ou o indicado em --kappa-report) e o HISTÓRICO de
  tentativas (κs antigos ficam como comparação — T-03D-02)
- ``logs/audit/silver-run-*.json``         — identidade e custos dos runs do piloto
- ``data/gold/silver/silver_labels.parquet`` — rótulo/confiance/justificativa do LLM
- ``data/gold/gold_annotations.parquet``   — rótulos gold (passada 1)
- ``data/gold/gold_manifest.parquet``      — comentário + spans (discordâncias)

NENHUM acesso de rede — a tabela de candidatos carrega preços ESTÁTICOS com
fonte e data citadas (API de modelos OpenRouter, consulta 2026-09-18; custo
do trial corrente do probe vivo do dono, 2026-09-21).

Identidade (T-02C-01): o join gold×silver por mention_id recalculado TEM que
fechar com o ``n_pares`` do κ report — as contagens do κ são CITADAS, nunca
recomputadas de forma divergente — e as discordâncias listadas somam <= total
de pares avaliados. Violação estrutural levanta ``ValueError`` e NENHUM
arquivo é escrito.

Idempotente: mesmos insumos → mesmo documento (a seção de decisão muda só
com ``--decide``, que registra a escolha do DONO com data e justificativa
verbatim — mold DECIDIDO do held-out-decision, T-02E-02).

Uso::

    uv run python scripts/generate_gate_decision.py
    uv run python scripts/generate_gate_decision.py --kappa-report \
        logs/audit/kappa-piloto-typesafe-jev-1.13@v2.json
    uv run python scripts/generate_gate_decision.py --decide \
        --option novo-prompt-version \
        --justification "1-2 frases do dono" [--date YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from termometro.annotation_app.sampling import HELD_OUT_MATCH_IDS  # noqa: E402

AUDIT = REPO / "logs/audit"
GOLD = REPO / "data/gold"
OUT = REPO / "docs/evidence/fase3-gate-kappa.md"

# Limiar do gate RIGOR-04 — MESMO valor de annotate/kappa.py (importado para
# não duplicar constante; o pacote cita, nunca reinventa).
from termometro.annotate.kappa import GATE_KAPPA  # noqa: E402
from termometro.annotate.silver import SEM_CLASSE  # noqa: E402

# Preços ESTÁTICOS com fonte e data — o script NUNCA consulta preço vivo.
# Fonte: API de modelos OpenRouter, consulta 2026-09-18 (03-RESEARCH §Sources);
# custo do trial corrente: probe vivo do dono, 2026-09-21 (gate Wave 0).
CANDIDATOS = (
    {
        "model_id": "typesafe/jev-1.13",
        "papel": "TRIAL PRIMÁRIO (diretriz do dono 2026-09-21) — REPROVADO "
                 "em v2 (0.4685) e v3 (0.4698)",
        "transporte": "decisions (Decisions API alpha)",
        "preco": "≈ US$0,000015/chamada (probe vivo do dono, 2026-09-21; custo "
                 "real medido no ledger do smoke: US$0,0000417/chamada)",
    },
    {
        "model_id": "google/gemini-2.5-flash-lite",
        "papel": "TRIAL CORRENTE (fallback documentado D-35 — opção (a)): "
                 "REPROVADO em v4 (0.5414); v5 = 2ª iteração de PROMPT sobre "
                 "o mesmo modelo (diretriz do dono 2026-09-29 — 3 correções-"
                 "alvo das discordâncias v4 medidas)",
        "transporte": "chat (envelope AI-SPEC §3; privacidade POR REQUEST "
                      "volta a valer: require_parameters + data_collection deny)",
        "preco": "US$0.10/1M input · US$0.40/1M output (API de modelos "
                 "OpenRouter, consulta 2026-09-18)",
    },
    {
        "model_id": "google/gemini-2.5-flash",
        "papel": "UPGRADE de qualidade — degrau restante NÃO-trialado da "
                 "escada D-35",
        "transporte": "chat (envelope AI-SPEC §3)",
        "preco": "US$0.30/1M input · US$2.50/1M output (API de modelos "
                 "OpenRouter, consulta 2026-09-18)",
    },
)

OPTION_LABELS = {
    "congelar-tupla": (
        "CONGELAR a tupla corrente (model_id + prompt_version) no cabeçalho "
        "do annotator.yaml e prosseguir para o silver em escala (03-05) — "
        "opção válida quando o gate da tupla corrente estiver APROVADO"
    ),
    "trocar-model-id": (
        "Trocar model_id — o degrau restante não-trialado da escada D-35 é "
        "o upgrade google/gemini-2.5-flash via transporte chat (annotator."
        "yaml: model_id, model_version; transport permanece chat)"
    ),
    "novo-prompt-version": (
        "Ajustar o prompt e bumpar prompt_version + re-piloto integral"
    ),
    "aceitar-ressalva": (
        "Aceitar o anotador com ressalva documentada (registrada nesta "
        "seção, com efeito declarado)"
    ),
}

EFEITO_PADRAO = (
    "Em qualquer opção: a NOVA tupla re-rotula do zero (cache MISS garantido "
    "pela regra de cache D-24) e o κ antigo fica nesta página como "
    "comparação — nunca misturar anotador no meio do corpus (regra STATE)."
)

MAX_DISCORDANCIAS = 20


def sha12(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def _esc(texto) -> str:
    """Texto para célula de tabela: pipes e quebras de linha neutralizados."""
    return str(texto or "").replace("|", "/").replace("\n", " ").strip()


def _carrega_kappa_report(audit: Path, kappa_path: Path | None) -> Path:
    """κ report do piloto — o indicado ou o mais recente por mtime."""
    if kappa_path is not None:
        # .resolve(): caminho RELATIVO passado em --kappa-report tem que fechar
        # com root na trilha sha12 (p.relative_to(root) falha com Path relativo
        # — bug de Windows achado ao registrar o DECIDIDO; Rule 1 do 03-04).
        p = Path(kappa_path).resolve()
        if not p.exists():
            raise ValueError(f"kappa report indicado não existe: {p}")
        return p
    candidatos = sorted(audit.glob("kappa-piloto-*.json"))
    if not candidatos:
        raise ValueError(
            "nenhum kappa-piloto-*.json em logs/audit — rode "
            "`uv run termometro-kappa piloto` antes de gerar o pacote D-35"
        )
    return max(candidatos, key=lambda p: p.stat().st_mtime)


def _join_pares(silver: pd.DataFrame, gold: pd.DataFrame, tupla: dict):
    """Join gold passada 1 × silver (held-out, tupla do report) por mention_id.

    Devolve (pares_ids ordenados, mapa gold, mapa silver, mapa confidence,
    mapa justificativa). O lado silver é FILTRADO a match_id ∈
    HELD_OUT_MATCH_IDS e à tupla do report — defensivo contra o crescimento
    do cache com treino no 03-05 (mesmo filtro do kappa CLI). AMBOS os
    lados excluem `sem_classe` (D-21/escapes D-20): o κ avalia só
    pontuáveis com classe nos dois lados — MESMO filtro do kappa CLI, senão
    o join recalculado diverge do n_pares do report (identidade T-02C-01)."""
    t = tupla or {}
    sil = silver[silver["match_id"].isin(HELD_OUT_MATCH_IDS)]
    if t:
        sil = sil[
            (sil["model_id"] == t.get("model_id"))
            & (sil["prompt_version"] == t.get("prompt_version"))
        ]
    gold_p1 = gold[
        (gold["passada"].astype(str) == "1")
        & (gold["label"].astype(str) != SEM_CLASSE)
    ]
    sil = sil[sil["label"].astype(str) != SEM_CLASSE]
    sil = sil.assign(
        _mid=sil["mention_id"].astype(str),
        _label=sil["label"].astype(str),
        _conf=pd.to_numeric(sil["confidence"], errors="coerce"),
        _just=sil["justificativa"].fillna("").astype(str),
    )
    gold_map = dict(
        zip(gold_p1["mention_id"].astype(str), gold_p1["label"].astype(str))
    )
    sil_map = dict(zip(sil["_mid"], sil["_label"]))
    sil_conf = dict(zip(sil["_mid"], sil["_conf"]))
    sil_just = dict(zip(sil["_mid"], sil["_just"]))
    pares_ids = sorted(set(gold_map) & set(sil_map))
    return pares_ids, gold_map, sil_map, sil_conf, sil_just


def _marcar_span(row: dict) -> str:
    """Comentário do manifest com o span da menção marcado «assim» (mold
    prompt.build_mention_prompt — tolerante ao round-trip do Parquet)."""
    texto = str(row.get("text_original") or "")
    spans_raw = row.get("spans")
    try:
        spans = [(int(s[0]), int(s[1])) for s in (spans_raw or [])]
    except (TypeError, ValueError, KeyError):
        spans = []
    marcado = texto
    for start, end in sorted(spans, reverse=True):
        marcado = marcado[:start] + "«" + marcado[start:end] + "»" + marcado[end:]
    return marcado


def _linha_kappa(valor) -> str:
    return "nan" if pd.isna(valor) else f"{float(valor):.4f}"


def render(
    rep: dict,
    runs: list,
    historico: list,
    discordancias: list,
    n_disc_total: int,
    n_pares: int,
    kappa_path: Path,
    insumos: list,
    decided: dict | None,
    root: Path,
) -> str:
    """Monta o markdown do pacote — TODAS as células vêm dos insumos."""
    t = rep.get("tupla") or {}
    kc = rep["kappa_por_classe"]
    npc = rep["n_por_classe"]
    lines: list[str] = []
    w = lines.append

    w("# Pacote de decisão do gate κ — RIGOR-04 / D-35 (fase 3)")
    w("")
    w(
        f"**Gerado por `scripts/generate_gate_decision.py`** a partir do κ "
        f"report `{kappa_path.name}` ({rep.get('gerado_em', 's/ data')}) — "
        "markdown produzido POR SCRIPT: nenhuma célula digitada à mão "
        "(T-02E-01). O script NÃO consulta rede: os preços da tabela de "
        "candidatos são estáticos, com fonte e data citadas."
    )
    w("")
    w(
        "**Regra que o pacote serve (D-35):** falha do gate (qualquer κ por "
        f"classe < {GATE_KAPPA}, com NaN contando como falha) NUNCA decide "
        "sozinha — o pipeline PARA e este pacote dá ao DONO a informação "
        "para escolher: trocar `model_id`, ajustar o prompt com novo "
        "`prompt_version` + re-piloto, ou aceitar com ressalva documentada. "
        "Nada avança para o silver em escala (D-34) sem decisão registrada."
    )
    w("")

    # --- 1. κ medido ---------------------------------------------------------
    w("## 1. κ medido (gold passada 1 vs silver LLM — pares alinhados por mention_id)")
    w("")
    w(
        f"- **Tupla avaliada:** `{t.get('model_id')}` @ `{t.get('prompt_version')}` "
        f"(model_version pinada `{t.get('model_version')}`)"
    )
    w(
        f"- **Pares avaliados:** {n_pares} (n do κ report — CITADO, não "
        "recomputado); **veredito do gate:** "
        f"{'APROVADO' if rep.get('passou') else 'REPROVADO'} "
        f"(limiar {GATE_KAPPA} por classe; NaN = falha)"
    )
    w(f"- **κ global:** {_linha_kappa(rep.get('kappa_global'))}")
    w("")
    w("| classe | κ one-vs-rest | n gold (lado A) | n silver (lado B) | limiar | situação |")
    w("|---|---:|---:|---:|---:|---|")
    for classe in ("positivo", "neutro", "negativo"):
        k = kc.get(classe)
        n = (npc.get(classe) or {})
        nan_ou_baixo = pd.isna(k) or not (float(k) >= GATE_KAPPA)
        w(
            f"| {classe} | {_linha_kappa(k)} | {n.get('lado_a', 's/n')} "
            f"| {n.get('lado_b', 's/n')} | {GATE_KAPPA} | "
            f"{'REPROVA (nan ou abaixo do limiar)' if nan_ou_baixo else 'ok'} |"
        )
    w("")

    # --- 2. runs do piloto ----------------------------------------------------
    w("## 2. Runs do piloto (relatórios silver-run da tupla avaliada)")
    w("")
    if runs:
        w("| pool | rotuladas | pendentes | sem_classe | total | chamadas | custo (US$) |")
        w("|---|---:|---:|---:|---:|---:|---:|")
        custo_total = 0.0
        for r in runs:
            st = r.get("stages") or {}
            ch = (r.get("chamadas") or {})
            custo = float(ch.get("custo_total_usd") or 0.0)
            custo_total += custo
            w(
                f"| `{r.get('match_id')}` [{r.get('source')}] "
                f"| {st.get('rotuladas')} | {st.get('pendentes')} "
                f"| {st.get('sem_classe')} | {st.get('total')} "
                f"| {ch.get('miss')} | {custo:.6f} |"
            )
        w(f"| **Σ** | — | — | — | — | — | **{custo_total:.6f}** |")
    else:
        w("_Sem relatórios silver-run da tupla avaliada em logs/audit._")
    w("")

    # --- 3. Discordâncias reais ------------------------------------------------
    w("## 3. Discordâncias reais (gold vs LLM — ordenadas por confidence crescente)")
    w("")
    w(
        f"**{min(n_disc_total, MAX_DISCORDANCIAS)} de {n_disc_total} "
        "discordâncias** (menor confidence do LLM primeiro — dificuldade "
        "aparente; nas tentativas jev-1.13 v2/v3, transporte decisions, a "
        "justificativa vinha VAZIA — resposta tipada sem texto livre, a "
        "discordância lia-se por confidence + rótulos; sob o transporte chat "
        "da tupla corrente a justificativa vem preenchida e deve resolver "
        "ironia/gíria, não copiar o comentário)."
    )
    w("")
    if discordancias:
        w("| mention_id | comentário (span «», jogador) | gold | LLM | confidence | justificativa |")
        w("|---|---|---|---|---:|---|")
        for d in discordancias:
            conf = d["confidence"]
            conf_txt = "s/n" if conf is None or pd.isna(conf) else f"{float(conf):.2f}"
            w(
                f"| `{d['mention_id']}` | {_esc(d['comentario'])} "
                f"({d['player_slug']}) | {d['gold']} | {d['llm']} "
                f"| {conf_txt} | {_esc(d['justificativa']) or '—'} |"
            )
    else:
        w("_Nenhuma discordância nos pares avaliados._")
    w("")

    # --- 4. Candidatos com preço ------------------------------------------------
    w("## 4. Candidatos para a decisão (preços ESTÁTICOS — fonte e data citadas)")
    w("")
    w("| candidato | papel | transporte | preço (fonte, data) |")
    w("|---|---|---|---|")
    for c in CANDIDATOS:
        w(
            f"| `{c['model_id']}` | {c['papel']} | {c['transporte']} "
            f"| {c['preco']} |"
        )
    w("")
    w(
        "Trocar de transporte/modelo exige re-piloto INTEGRAL sobre o gold "
        "(nova tupla = cache MISS) e novo gate κ por classe — o custo de "
        "re-piloto é ~US$0,03 ao custo real medido do trial corrente."
    )
    w("")

    # --- 5. Histórico de tentativas (anti-p-hacking) -----------------------------
    w("## 5. Histórico de tentativas de piloto (κs antigos ficam como comparação)")
    w("")
    if len(historico) > 1:
        w("| κ report (tupla) | κ global | κ positivo | κ neutro | κ negativo | veredito |")
        w("|---|---:|---:|---:|---:|---|")
        for h in historico:
            ht = h["tupla"] or {}
            nome = f"`{h['arquivo']}` ({ht.get('model_id')}@{ht.get('prompt_version')})"
            if h["arquivo"] == kappa_path.name:
                nome = f"**{nome} — ESTE pacote**"
            kch = h["kappa_por_classe"]
            w(
                f"| {nome} | {_linha_kappa(h.get('kappa_global'))} "
                f"| {_linha_kappa(kch.get('positivo'))} "
                f"| {_linha_kappa(kch.get('neutro'))} "
                f"| {_linha_kappa(kch.get('negativo'))} "
                f"| {'APROVADO' if h.get('passou') else 'REPROVADO'} |"
            )
    else:
        w(
            f"Uma única tentativa registrada: `{kappa_path.name}` — histórico "
            "de runs sem pacote correspondente seria warning sign (T-03D-02)."
        )
    w("")
    # Nota estática de overfitting (honestidade metodológica — diretriz do
    # dono 2026-09-29): o prompt já foi afinado 2x sobre os MESMOS pares gold
    # do piloto — κs de tentativa afinada tendem otimistas; a checagem
    # out-of-sample é a auditoria RIGOR-05 e o gold jamais visto.
    w(
        "**Nota de overfitting:** o prompt já foi iterado 2x sobre os MESMOS "
        "pares gold do piloto (v3 afinou nas discordâncias jev@v2; v5 nas "
        "discordâncias gemini@v4) — κs de tentativa afinada tendem "
        "OTIMISTAS; a checagem out-of-sample é a auditoria RIGOR-05 "
        "(intra-rater, 03-06) e o gold jamais visto."
    )
    w("")

    # --- 6. Decisão ---------------------------------------------------------------
    w("## 6. Decisão do DONO")
    w("")
    w("Opções (D-35):")
    w("")
    for opt, label in OPTION_LABELS.items():
        w(f"- **`{opt}`** — {label}")
    w("")
    w(EFEITO_PADRAO)
    w("")
    if decided:
        w(
            f"**DECIDIDO: `{decided['opcao']}` em {decided['data']}.**"
        )
        w("")
        w(f"- **Opção:** {decided['opcao']} — {OPTION_LABELS.get(decided['opcao'], decided['opcao'])}")
        # A tupla que o corpus SEGUE é a tupla gateada neste pacote (o κ
        # report é a âncora — nenhuma célula digitada à mão, T-02E-01).
        w(
            f"- **Tupla que segue no corpus (gateada neste pacote):** "
            f"`{t.get('model_id')}` @ `{t.get('prompt_version')}` "
            f"(model_version pinada `{t.get('model_version')}`)"
        )
        w(f"- **Justificativa do dono:** {decided['justificativa']}")
        if decided.get("opcao") == "aceitar-ressalva":
            w(
                "- **Efeito específico:** o corpus segue com o anotador "
                "corrente; a ressalva permanece registrada aqui e vai para "
                "as limitações declaradas do relatório."
            )
    else:
        w(
            "**AGUARDANDO DECISÃO DO DONO** — gate D-35 (checkpoint "
            "`blocking-human` do plano 03-04). Nada avança para o silver em "
            "escala (03-05) enquanto esta seção não registrar `DECIDIDO: "
            "<opção> em <data>` com justificativa."
        )
    w("")

    # --- 7. Trilha de auditoria dos insumos ---------------------------------------
    w("## 7. Trilha de auditoria dos insumos")
    w("")
    w("| artefato | sha256 (12) |")
    w("|---|---|")
    for p in insumos:
        p = Path(p)
        w(f"| `{p.relative_to(root).as_posix()}` | `{sha12(p)}` |")
    w("")
    w(
        "*Re-gerar: `uv run python scripts/generate_gate_decision.py` "
        "(offline — regeneração idempotente com os mesmos insumos; a seção "
        "de decisão muda só com `--decide`).*"
    )
    w("")
    return "\n".join(lines)


def gerar(
    root: Path = REPO,
    kappa_path: Path | None = None,
    decided: dict | None = None,
) -> Path:
    """Gera o pacote D-35 a partir dos insumos — identidade afirmada antes de
    gravar (violação → ValueError e NENHUM arquivo). `root` é injetável — os
    testes usam tmp_path; `decided` materializa a seção DECIDIDO do dono."""
    root = Path(root)
    audit = root / "logs/audit"
    gold_dir = root / "data/gold"
    kappa_path = _carrega_kappa_report(audit, kappa_path)
    rep = json.loads(kappa_path.read_text(encoding="utf-8"))
    n_pares_rep = int(rep.get("n_pares") or 0)

    cache_path = gold_dir / "silver" / "silver_labels.parquet"
    gold_path = gold_dir / "gold_annotations.parquet"
    manifest_path = gold_dir / "gold_manifest.parquet"
    for p, nome in (
        (cache_path, "silver_labels.parquet"),
        (gold_path, "gold_annotations.parquet"),
        (manifest_path, "gold_manifest.parquet"),
    ):
        if not p.exists():
            raise ValueError(
                f"insumo ausente: {p} — rode o fluxo do piloto "
                f"(termometro-gold build / termometro-annotate-app / "
                "termometro-silver / termometro-kappa piloto) antes de gerar "
                "o pacote D-35"
            )
    silver = pd.read_parquet(cache_path)
    gold = pd.read_parquet(gold_path)
    manifest = pd.read_parquet(manifest_path)

    pares_ids, gold_map, sil_map, sil_conf, sil_just = _join_pares(
        silver, gold, rep.get("tupla")
    )
    # (a) identidade estrutural ANTES de qualquer gravação (T-02C-01): o join
    # recalculado fecha com o n_pares do κ report — contagens CITADAS
    if len(pares_ids) != n_pares_rep:
        raise ValueError(
            f"identidade violada: join gold×silver recalculado "
            f"({len(pares_ids)} pares) != n_pares do κ report "
            f"({n_pares_rep}) — insumos divergentes do κ reportado; NENHUM "
            "arquivo gravado (regenere o κ piloto sobre o mesmo estado)"
        )
    man_map = {str(r.get("mention_id")): r for r in manifest.to_dict("records")}
    divergentes = [m for m in pares_ids if gold_map[m] != sil_map[m]]
    # (b) discordâncias listadas somam <= total de pares avaliados
    if len(divergentes) > n_pares_rep:
        raise ValueError(
            f"identidade violada: discordâncias ({len(divergentes)}) > pares "
            f"avaliados ({n_pares_rep})"
        )
    discordancias = sorted(
        divergentes,
        key=lambda m: (
            0.0 if sil_conf.get(m) is None or pd.isna(sil_conf.get(m))
            else float(sil_conf.get(m)),
            m,
        ),
    )[:MAX_DISCORDANCIAS]
    discordancias_render = [
        {
            "mention_id": m,
            "comentario": _marcar_span(man_map.get(m, {})),
            "player_slug": man_map.get(m, {}).get("player_slug", "s/n"),
            "gold": gold_map[m],
            "llm": sil_map[m],
            "confidence": sil_conf.get(m),
            "justificativa": sil_just.get(m, ""),
        }
        for m in discordancias
    ]

    runs = []
    for f in sorted(audit.glob("silver-run-*.json")):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        t = rep.get("tupla") or {}
        if (
            r.get("match_id") in HELD_OUT_MATCH_IDS
            and (r.get("tupla") or {}).get("model_id") == t.get("model_id")
            and (r.get("tupla") or {}).get("prompt_version") == t.get("prompt_version")
        ):
            runs.append(r)

    historico = []
    for f in sorted(audit.glob("kappa-piloto-*.json")):
        try:
            h = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        h["arquivo"] = f.name
        historico.append(h)
    historico.sort(key=lambda h: h["arquivo"])

    insumos = (
        [kappa_path]
        + [audit / f"silver-run-{r['run_id']}.json" for r in runs]
        + [cache_path, gold_path, manifest_path]
    )
    markdown = render(
        rep,
        runs,
        historico,
        discordancias_render,
        len(divergentes),
        n_pares_rep,
        kappa_path,
        insumos,
        decided,
        root,
    )
    out = root / "docs" / "evidence" / "fase3-gate-kappa.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown, encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--kappa-report",
        default=None,
        help="κ report específico (default: o mais recente kappa-piloto-*.json)",
    )
    ap.add_argument("--decide", action="store_true", help="registra a DECISÃO do dono")
    ap.add_argument("--option", choices=sorted(OPTION_LABELS), default=None)
    ap.add_argument("--justification", default=None)
    ap.add_argument(
        "--date",
        default=None,
        help="data da decisão em ISO YYYY-MM-DD; default: hoje UTC — usar "
        "quando o registro ocorre em sessão posterior à decisão do dono",
    )
    args = ap.parse_args()

    decided = None
    if args.decide:
        if not args.justification or not args.option:
            print(
                "ERRO: --decide exige --option e --justification",
                file=sys.stderr,
            )
            return 2
        date_iso = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        try:
            datetime.strptime(date_iso, "%Y-%m-%d")
        except ValueError:
            print(
                f"ERRO: --date fora do padrão ISO YYYY-MM-DD: {args.date}",
                file=sys.stderr,
            )
            return 2
        decided = {
            "opcao": args.option,
            "justificativa": args.justification.strip(),
            "data": date_iso,
        }

    try:
        kappa_path = (
            Path(args.kappa_report) if args.kappa_report else None
        )
        out = gerar(root=REPO, kappa_path=kappa_path, decided=decided)
    except ValueError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 1
    print(
        "pacote D-35 gerado: "
        f"{out.relative_to(REPO).as_posix()}"
        + (
            f"; DECIDIDO: {decided['opcao']} em {decided['data']}"
            if decided
            else "; AGUARDANDO decisão do dono"
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
