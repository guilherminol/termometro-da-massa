"""Gera docs/evidence/held-out-decision.md a partir dos artefatos do funil.

Pacote de decisão D-27 do plano 02-05. T-02E-01 (tampering): o markdown é
GERADO POR SCRIPT — nenhuma célula é digitada à mão. Fontes:

- ``logs/audit/funnel-aggregate.json``    — contagens por partida + V/E/D (02-03)
- ``logs/audit/funnel-<match>-<source>.json`` — recorte por fonte + ambíguas (D-20)
- ``configs/matches.yaml``                — adversário/data/local/resultado (COLETA-04)
- ``logs/audit/yield-<match>-<source>.json`` — yield pré-dicionário (freeze §4, comparativo)

Identidade antes de gravar (padrão do funil T-02C-01): a soma dos relatórios
por fonte TEM que fechar com o agregado por partida — violação levanta
``ValueError`` e NENHUM arquivo é escrito.

Uso::

    uv run python scripts/generate_heldout_decision.py
    uv run python scripts/generate_heldout_decision.py --decide <match_id> \
        --option recommended|biggest-volume|user-named --justification "1-2 frases" \
        [--date YYYY-MM-DD]   # data da decisão; default: hoje UTC (usar quando
                              # o registro ocorre em sessão posterior à decisão)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from termometro.config import load_matches  # noqa: E402

AGGREGATE = REPO / "logs/audit/funnel-aggregate.json"
AUDIT = REPO / "logs/audit"
OUT = REPO / "docs/evidence/held-out-decision.md"

OPTION_LABELS = {
    "recommended": "Seguir a recomendação do pacote (held-out-decision.md)",
    "biggest-volume": "A partida com maior volume de menções",
    "user-named": "Outra partida nomeada pelo usuário com justificativa",
}

# Piso para "volume na casa das centenas" — candidata plausível ao critério de
# volume do D-27 (protocolo-gold.md §3: sustentar a fatia gold de 300–500).
VOLUME_FLOOR = 100


def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def load_sources() -> dict[tuple[str, str], dict]:
    """Lê os relatórios por fonte e indexa por (match_id, source)."""
    out: dict[tuple[str, str], dict] = {}
    for f in sorted(AUDIT.glob("funnel-*-*.json")):
        if f.name == "funnel-aggregate.json":
            continue
        stem = f.name[len("funnel-") : -len(".json")]
        match_id, _, source = stem.rpartition("-")
        if not match_id:
            raise ValueError(f"nome de relatório fora do padrão: {f.name}")
        out[(match_id, source)] = json.loads(f.read_text(encoding="utf-8"))
    if not out:
        raise ValueError(
            "nenhum funnel-<match>-<source>.json em logs/audit — rode "
            "`uv run termometro-funnel --all` antes de gerar o pacote"
        )
    return out


def load_yield(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], int]:
    """Yield pré-dicionário (piloto PROVISIONAL_ALIASES, freeze §4 da Phase 1).

    Lê SOMENTE os `yield-<match>-<source>.json` dos pares (match, fonte) que
    existem no funil atual — os `yield-<match>.json` legados (era pré-anti-
    clobber, cópia do último relatório gravado) NÃO são insumo e ficam fora.
    Par sem relatório de yield → 0 ("novo" no comparativo).
    """
    out: dict[tuple[str, str], int] = {}
    for match_id, source in pairs:
        f = AUDIT / f"yield-{match_id}-{source}.json"
        if f.exists():
            data = json.loads(f.read_text(encoding="utf-8"))
            out[(match_id, source)] = int(data["n_com_mencao"])
        else:
            out[(match_id, source)] = 0
    return out


def check_identity(
    per_source: dict[tuple[str, str], dict], aggregate: dict
) -> None:
    """Afirmado antes de gravar: Σ por fonte == agregado por partida."""
    by_match: dict[str, list[dict]] = {}
    for (match_id, _source), rep in per_source.items():
        by_match.setdefault(match_id, []).append(rep)
    for match_id, agg in aggregate["por_partida"].items():
        reps = by_match.get(match_id, [])
        if not reps:
            raise ValueError(f"agregado tem '{match_id}' sem relatório por fonte")
        fontes = sorted(r["source"] for r in reps)
        if sorted(agg.get("fontes", [])) != fontes:
            raise ValueError(
                f"{match_id}: fontes do agregado {agg.get('fontes')} != arquivos {fontes}"
            )
        for campo in (
            "coletados",
            "relevantes",
            "com_mencao",
            "mencoes",
            "mencoes_nao_pontuaveis",
        ):
            total = sum(int(r["stages"][campo]) for r in reps)
            if total != int(agg[campo]):
                raise ValueError(
                    f"{match_id}: Σ {campo} por fonte ({total}) != agregado "
                    f"({agg[campo]}) — pacote NÃO gerado"
                )


def fmt(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def br(x: float) -> str:
    """Decimal pt-BR (vírgula) — mesmo padrão do freeze da Phase 1 (5,71%)."""
    return f"{x:.1f}".replace(".", ",")


def build_rows(
    aggregate: dict, per_source: dict[tuple[str, str], dict], matches: dict
) -> list[dict]:
    rows = []
    for match_id, agg in aggregate["por_partida"].items():
        amb = sum(
            int(r["stages"]["mencoes_ambiguas"])
            for (m, _s), r in per_source.items()
            if m == match_id
        )
        meta = matches[match_id]
        rows.append(
            {
                "match_id": match_id,
                "opponent": meta["opponent"],
                "date": meta["date"],
                "venue": meta["venue"],
                "result": agg["resultado"],
                "coletados": int(agg["coletados"]),
                "relevantes": int(agg["relevantes"]),
                "com_mencao": int(agg["com_mencao"]),
                "mencoes": int(agg["mencoes"]),
                "pontuaveis": int(agg["mencoes_pontuaveis"]),
                "nao_pontuaveis": int(agg["mencoes_nao_pontuaveis"]),
                "ambiguas": amb,
                "fontes": agg.get("fontes", []),
            }
        )
    rows.sort(key=lambda r: r["com_mencao"], reverse=True)
    return rows


def analyse(rows: list[dict], pre: dict[tuple[str, str], int]) -> dict:
    com_mencao_total = sum(r["com_mencao"] for r in rows)
    pontuaveis_total = sum(r["pontuaveis"] for r in rows)
    mencoes_total = sum(r["mencoes"] for r in rows)
    composition: dict[str, int] = {}
    for r in rows:
        composition[r["result"]] = composition.get(r["result"], 0) + 1
    majority = max(composition, key=lambda k: (composition[k], k))
    candidates = [r for r in rows if r["com_mencao"] >= VOLUME_FLOOR]
    diversifying = [r for r in candidates if r["result"] != majority]
    pool = diversifying or candidates or rows
    recommended = max(pool, key=lambda r: r["com_mencao"])
    pre_total = sum(pre.values())
    return {
        "com_mencao_total": com_mencao_total,
        "pontuaveis_total": pontuaveis_total,
        "mencoes_total": mencoes_total,
        "composition": composition,
        "majority": majority,
        "candidates": candidates,
        "recommended": recommended,
        "pre_total": pre_total,
        "gain": (com_mencao_total / pre_total) if pre_total else None,
    }


def render(
    rows: list[dict],
    per_source: dict[tuple[str, str], dict],
    pre: dict[tuple[str, str], int],
    analysis: dict,
    matches_meta: dict,
    decided: dict | None,
) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    a = analysis
    rec = a["recommended"]
    others = [r for r in rows if r["match_id"] != rec["match_id"]]
    runner = others[0] if others else None
    comp = " / ".join(f"{k}: {v}" for k, v in sorted(a["composition"].items()))
    inputs = sorted(
        [AGGREGATE]
        + [
            AUDIT / f"funnel-{m}-{s}.json"
            for (m, s) in per_source
        ]
        + [
            AUDIT / f"yield-{m}-{s}.json"
            for (m, s) in pre
            if (AUDIT / f"yield-{m}-{s}.json").exists()
        ]
        + [REPO / "configs/matches.yaml"]
    )
    lines: list[str] = []
    w = lines.append
    w("# Decisão da partida held-out — pacote de decisão (D-27)")
    w("")
    w(f"**Gerado:** {now} por `scripts/generate_heldout_decision.py` — "
      "markdown produzido POR SCRIPT a partir dos JSONs do funil + "
      "`configs/matches.yaml` (T-02E-01: nenhuma célula digitada à mão; "
      "padrão do freeze da Phase 1).")
    w("")
    w("**Regra que o pacote serve (D-27):** a partida held-out é 1 partida "
      "INTEIRA fora de treino (nunca fatia — `protocolo-gold.md` §2) e precisa "
      "satisfazer DOIS critérios simultâneos (§3): **volume de menções "
      "suficiente** para sustentar a fatia gold de 300–500 (RIGOR-02) e "
      "**resultado que diversifique V/E/D** do conjunto. A decisão FINAL é do "
      "usuário (checkpoint blocking-human do 02-05) e fica registrada aqui e "
      "no §5 do protocolo — ANTES de qualquer rótulo existir.")
    w("")
    w("## 1. Tabela por partida (funil real, ordem por volume)")
    w("")
    w("Fonte: `funnel-aggregate.json` + `funnel-<match>-<source>.json` "
      "(ambíguas = Σ `mencoes_ambiguas` por fonte); V/E/D, adversário, data e "
      "local de `configs/matches.yaml` (join por `match_id`).")
    w("")
    w("| partida | adversário | data | local | resultado | coletados | relevantes | com menção | menções | pontuáveis | não-pontuáveis | ambíguas (D-20) | fontes |")
    w("|---|---|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---|")
    tot = {k: 0 for k in ("coletados", "relevantes", "com_mencao", "mencoes", "pontuaveis", "nao_pontuaveis", "ambiguas")}
    for r in rows:
        for k in tot:
            tot[k] += r[k]
        w(
            f"| `{r['match_id']}` | {r['opponent']} | {r['date']} | {r['venue']} "
            f"| {r['result']} | {fmt(r['coletados'])} | {fmt(r['relevantes'])} "
            f"| **{fmt(r['com_mencao'])}** | {fmt(r['mencoes'])} "
            f"| {fmt(r['pontuaveis'])} | {fmt(r['nao_pontuaveis'])} "
            f"| {fmt(r['ambiguas'])} | {', '.join(r['fontes'])} |"
        )
    w(
        f"| **Σ** | — | — | — | — | **{fmt(tot['coletados'])}** "
        f"| **{fmt(tot['relevantes'])}** | **{fmt(tot['com_mencao'])}** "
        f"| **{fmt(tot['mencoes'])}** | **{fmt(tot['pontuaveis'])}** "
        f"| **{fmt(tot['nao_pontuaveis'])}** | **{fmt(tot['ambiguas'])}** | — |"
    )
    w("")
    w("`pontuados` segue **null por contrato** na Fase 2 — o volume de decisão "
      "é **com menção / pontuáveis** (menções pontuáveis + não-pontuáveis "
      "discriminadas); scores só nascem na Phase 5 (ROADMAP critério 3).")
    w("")
    w("## 2. Recorte por fonte (mesmos JSONs)")
    w("")
    w("| partida | fonte | coletados | relevantes | com menção | menções | ambíguas (D-20) | não-pontuáveis |")
    w("|---|---|---:|---:|---:|---:|---:|---:|")
    for (match_id, source), rep in sorted(per_source.items(), key=lambda kv: (-kv[1]["stages"]["com_mencao"], kv[0])):
        st = rep["stages"]
        w(
            f"| `{match_id}` | {source} | {fmt(st['coletados'])} "
            f"| {fmt(st['relevantes'])} | {fmt(st['com_mencao'])} "
            f"| {fmt(st['mencoes'])} | {fmt(st['mencoes_ambiguas'])} "
            f"| {fmt(st['mencoes_nao_pontuaveis'])} |"
        )
    w("")
    w("## 3. Leitura da regra D-27 sobre os números")
    w("")
    w(f"- **Composição V/E/D do corpus (matches.yaml): {comp}** — nenhuma "
      "partida E; resultado majoritário: **" + a["majority"] + "**. Gold que "
      "herda o resultado majoritário reproduz o viés do conjunto "
      "(vitória empieta elogios; derrota empieta críticas — protocolo §3).")
    w(f"- **Critério de volume:** alvo gold 300–500 com menção (RIGOR-02). "
      f"Nenhuma partida isolada chega ao piso de 300 hoje — máximo "
      f"{fmt(max(r['com_mencao'] for r in rows))}. Candidatas com volume na "
      f"casa das centenas (≥ {fmt(VOLUME_FLOOR)} com menção): "
      + (", ".join(f"**{r['opponent']}** ({fmt(r['com_mencao'])}, {r['result']})" for r in a["candidates"]) if a["candidates"] else "nenhuma")
      + ". O gap até 300 tem dois caminhos registrados no protocolo §4: "
      "coleta incremental G-3 da partida escolhida (cache, sem recobrar runs "
      "antigos) ou aceite documentado do usuário de um gold menor.")
    w("- **Pré vs pós-dicionário (ganho de cobertura):** o piloto da Phase 1 "
      "(freeze §4, `yield-*.json`, detector PROVISIONAL_ALIASES descartável) "
      "contava "
      f"{fmt(a['pre_total'])} comentários com menção; o funil atual (02-03, "
      f"dicionário CONGELADO D-23) conta {fmt(a['com_mencao_total'])} — "
      + (f"ganho de {br(a['gain'])}x" if a["gain"] else "ganho n/d")
      + ". A decisão usa os números PÓS-dicionário; o pré fica como "
      "comparativo honesto do que o dicionário resgatou.")
    w("")
    w("| partida | fonte | com menção pré-dicionário (freeze §4) | com menção pós-dicionário (funil) | ganho |")
    w("|---|---|---:|---:|---:|")
    for (match_id, source), rep in sorted(per_source.items(), key=lambda kv: (-kv[1]["stages"]["com_mencao"], kv[0])):
        pos = rep["stages"]["com_mencao"]
        pre_n = pre.get((match_id, source), 0)
        ganho = f"{br(pos / pre_n)}x" if pre_n else "novo"
        w(f"| `{match_id}` | {source} | {fmt(pre_n)} | {fmt(pos)} | {ganho} |")
    w("")
    w("## 4. Recomendação (agente — a decisão é do usuário)")
    w("")
    w(f"**Recomendado: `{rec['match_id']}`** — {rec['opponent']} ({rec['date']}, "
      f"{rec['venue']}, resultado **{rec['result']}**).")
    w("")
    w(f"- **Volume:** {fmt(rec['com_mencao'])} comentários com menção "
      f"({br(rec['com_mencao'] / a['com_mencao_total'] * 100)}% dos "
      f"{fmt(a['com_mencao_total'])}) e {fmt(rec['pontuaveis'])} menções "
      f"pontuáveis ({br(rec['pontuaveis'] / a['pontuaveis_total'] * 100)}% das "
      f"{fmt(a['pontuaveis_total'])}) — o maior volume do corpus, o que dá ao "
      "gold o maior n possível de UMA partida.")
    w(f"- **Diversificação V/E/D:** resultado **{rec['result']}** contra o "
      f"conjunto {comp} — o gold NÃO herda o resultado majoritário "
      f"({a['majority']}); a fatia gold enxerga às cegas o tipo de resultado "
      "que o treino terá em menor proporção.")
    if runner is not None:
        w(f"- **O que o treino perde:** a partida recomendada é a mais rica — "
          f"removida, o treino fica com {fmt(a['com_mencao_total'] - rec['com_mencao'])} "
          f"com menção e o backbone passa a ser {runner['opponent']} "
          f"({fmt(runner['com_mencao'])}, {runner['result']}). "
          f"A partida recomendada concentra "
          f"{br(rec['pontuaveis'] / a['mencoes_total'] * 100)}% de todas as "
          "menções do corpus — concentração conhecida e documentada desde o "
          "02-03 (`fase2-funil.md`).")
    fontes_rec = rec["fontes"]
    if len(fontes_rec) < 2:
        w(f"- **Trade-off de fonte:** o gold fica **{fontes_rec[0]}-only** "
          "(a partida não tem post IG coletado); a cobertura IG do corpus "
          "(Fluminense, 27 com menção IG) permanece inteira no treino — "
          "fonte é atributo de coleta, não de resultado, e o D-27 não a "
          "exige do gold.")
    w(f"- **Alternativa principal:** {runner['opponent'] if runner else '—'} "
      + (f"({fmt(runner['com_mencao'])} com menção, {runner['result']}, única "
      "partida com 2 fontes — X + IG). Escolher-la colocaria o gold no "
      f"resultado majoritário ({a['majority']}) e retiraria do treino a partida "
      "que sustenta a cobertura multi-fonte." if runner else ""))
    w("")
    w("A recomendação cita números e a regra — nunca preferência. As opções "
      "de decisão (recomendação aceita / maior volume / outra partida "
      "nomeada) estão no checkpoint D-27 do plano 02-05.")
    w("")
    w("## 5. Estado congelado da fase (qualquer mudança daqui custa reanotação)")
    w("")
    w("- **Dicionário congelado (D-23):** `configs/aliases.yaml` congelado pelo "
      "dono em **2026-09-17** (commit `6ecefd0`; registro em "
      "`docs/evidence/alias-candidates.md`) — 32 perfis do elenco 2026, "
      "7 nao_pontuável (3 ex-jogadores), 3 handles verificados. Imutável pelo "
      "resto da fase.")
    w("- **Política de corpus composta (D-18):** near-duplicate colapsa por "
      "`author_hash` + texto idêntico dentro da mesma partida (primeiro "
      "vence, contador no funil) — mudar a política muda a composição do "
      "corpus de menções e invalida anotações feitas sobre ela (reversibility: "
      "costly).")
    w("- **Granularidade de menção (D-24):** 1 linha por jogador×comentário com "
      "todos os spans; `mention_id` determinístico é a chave do cache de "
      "anotação silver da Phase 3 (pinado em teste no 02-03) — mudar a "
      "granularidade invalida os ids e o cache (reversibility: costly).")
    w("- **Nenhum rótulo gold/silver existe nesta fase** (RIGOR-01): "
      "diretrizes v1 (D-26) e protocolo do gold (D-27) foram escritos ANTES "
      "(02-04); a decisão desta página precede qualquer rótulo.")
    w("")
    w("## 6. Decisão")
    w("")
    if decided:
        w(f"**DECIDIDO: `{decided['match_id']}` em {decided['date']}.**")
        w("")
        w(f"- **Opção:** {decided['option_id']} — {OPTION_LABELS.get(decided['option_id'], decided['option_id'])}")
        w(f"- **Justificativa do usuário:** {decided['justification']}")
        r = next(x for x in rows if x["match_id"] == decided["match_id"])
        w(f"- **Contagens que informaram (funil na data da decisão):** "
          f"coletados {fmt(r['coletados'])} / relevantes {fmt(r['relevantes'])} / "
          f"com menção {fmt(r['com_mencao'])} / menções {fmt(r['mencoes'])} "
          f"(pontuáveis {fmt(r['pontuaveis'])}, não-pontuáveis "
          f"{fmt(r['nao_pontuaveis'])}, ambíguas {fmt(r['ambiguas'])}) — "
          f"fontes: {', '.join(r['fontes'])}; resultado {r['result']} "
          "(matches.yaml).")
        w("- **Efeito:** a partida escolhida fica EXCLUÍDA de qualquer treino "
          "futuro; os 300–500 rótulos gold da Phase 3 vêm dela; os "
          "congelamentos D-23/D-18/D-24 permanecem — reabrir qualquer um "
          "custa reanotação e exige nova decisão do usuário (protocolo §5).")
    else:
        w("**AGUARDANDO DECISÃO DO DONO** — gate D-27 (checkpoint "
          "`blocking-human` do plano 02-05). Nenhum rótulo gold/silver existe "
          "enquanto esta seção não registrar `DECIDIDO: <match_id> em <data>`; "
          "a mesma escolha é registrada no §5 do `protocolo-gold.md` com data, "
          "contagens e justificativa — os dois documentos não podem divergir "
          "(T-02E-02).")
    w("")
    w("## 7. Trilha de auditoria dos insumos")
    w("")
    w("| artefato | sha256 (12) |")
    w("|---|---|")
    for p in inputs:
        w(f"| `{p.relative_to(REPO).as_posix()}` | `{sha12(p)}` |")
    w("")
    w(f"*Re-gerar: `uv run python scripts/generate_heldout_decision.py` "
      f"(após `uv run termometro-funnel --all` se o corpus mudar — e o corpus "
      f"não muda: está congelado sob D-18/D-23).*")
    w("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--decide", metavar="MATCH_ID", default=None)
    ap.add_argument("--option", choices=sorted(OPTION_LABELS), default=None)
    ap.add_argument("--justification", default=None)
    ap.add_argument(
        "--date",
        default=None,
        help="data da decisão em ISO YYYY-MM-DD; default: hoje UTC — usar "
        "quando o registro acontece em sessão posterior à decisão do dono",
    )
    args = ap.parse_args()

    if not AGGREGATE.exists():
        print("ERRO: funnel-aggregate.json ausente — rode `uv run termometro-funnel --all`", file=sys.stderr)
        return 2
    aggregate = json.loads(AGGREGATE.read_text(encoding="utf-8"))
    per_source = load_sources()
    matches = {
        m.match_id: {
            "opponent": m.opponent,
            "date": str(m.date),
            "venue": m.venue,
            "result": m.result,
        }
        for m in load_matches(REPO / "configs/matches.yaml").matches
    }
    check_identity(per_source, aggregate)
    for match_id, agg in aggregate["por_partida"].items():
        meta = matches.get(match_id)
        if meta is None:
            raise ValueError(f"{match_id}: ausente do matches.yaml (backbone COLETA-04)")
        if agg.get("resultado") != meta["result"]:
            raise ValueError(
                f"{match_id}: resultado do agregado ({agg.get('resultado')}) != "
                f"matches.yaml ({meta['result']})"
            )

    decided = None
    if args.decide:
        if not args.justification or not args.option:
            print("ERRO: --decide exige --option e --justification", file=sys.stderr)
            return 2
        if args.decide not in aggregate["por_partida"]:
            print(f"ERRO: {args.decide} não está no agregado do funil", file=sys.stderr)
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
            "match_id": args.decide,
            "option_id": args.option,
            "justification": args.justification.strip(),
            "date": date_iso,
        }

    rows = build_rows(aggregate, per_source, matches)
    pre = load_yield(list(per_source.keys()))
    analysis = analyse(rows, pre)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        render(rows, per_source, pre, analysis, matches, decided),
        encoding="utf-8",
    )
    cobertos = len(rows)
    print(
        f"pacote ok: {cobertos} partidas cobertas; recomendado: "
        f"{analysis['recommended']['match_id']}"
        + (f"; DECIDIDO: {decided['match_id']}" if decided else "; aguardando o dono")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
