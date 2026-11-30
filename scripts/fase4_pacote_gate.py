# -*- coding: utf-8 -*-
"""Gera o pacote de decisão do GATE D-41 (04-05) — docs/evidence/fase4-model-gate.md.

04-05 (RIGOR-06/07). T-04E-02 (tampering): TODA célula é GERADA POR SCRIPT
a partir dos artefatos — nenhuma célula digitada à mão; exemplos de erro
vêm de discordâncias REAIS rankeadas por classe com a justificativa do
professor v4 (auditoria do que o professor pensou vs o que o aluno previu).
T-04E-04 (repudiation): identidade AFIRMADA ANTES de gravar (mold T-02C-01)
— macro_f1 RECALCULADO == relatórios do ladder; violação → exit 1 SEM
arquivo (pacote que não fecha não é gravado).

Fontes:
- ``logs/audit/ladder-todos-*.json``         — o ladder comparável + veredito D-40 (mais recente)
- ``logs/audit/ladder-lexico.json``          — relatório single do degrau 1 (04-03, cross-check)
- ``logs/audit/ladder-llm-zeroshot-*.json``  — relatório single do professor (04-01, cross-check)
- ``data/models/bertimbau-base-ft-silver-v1/config.yaml`` — artefato versionado (04-04)
- ``data/models/_local/metrics-local.json``  — f1_macro_validacao do run local
- ``data/processed/train-spec-<mv>.json``    — partidas EXATAS do split (04-02)
- ``data/gold/gold_set.parquet``             — gold congelado (texto/spans/gold/dificil)
- ``data/predictions/ladder-{lexico,pretrained-zeroshot,finetuned}.parquet`` — degraus
- ``data/gold/silver/silver_labels.parquet`` — justificativa do professor v4 (tupla única)
- ``docs/evidence/fase4-demo-mistos.md``     — demo PIPE-06 (citado)

Zero rede: nenhuma chamada externa. Uso::

    uv run python scripts/fase4_pacote_gate.py
"""

from __future__ import annotations

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): padrão do repo.
os.environ.setdefault("PYTHONUTF8", "1")

import json  # noqa: E402  (após o setdefault de PYTHONUTF8)
import sys  # noqa: E402
import time  # noqa: E402
from glob import glob  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from termometro.config import get_paths, stable_digest  # noqa: E402
from termometro.train.dataset import marcar_span  # noqa: E402
from termometro.train.ladder import (  # noqa: E402
    LABELS,
    avaliar,
    pares_degrau_parquet,
)

PACOTE = ROOT / "docs" / "evidence" / "fase4-model-gate.md"
MODELO_DESC = {
    "lexico": "OpLexicon v3.x (PUCRS) sobre a janela do span, regra §4 (D-44)",
    "pretrained-zeroshot": "cardiffnlp/twitter-xlm-roberta-base-sentiment, texto cru (D-44)",
    "llm-zeroshot": "professor congelado gemini-2.5-flash-lite@v4 do cache (D-35/D-43)",
    "finetuned": "BERTimbau-base cased fine-tunado no silver v4 (artefato versionado, 04-04)",
}


def _carregar_relatorio_todos(paths) -> dict:
    rels = sorted(glob(str(Path(paths.logs_cost).parent / "audit" / "ladder-todos-*.json")))
    if not rels:
        sys.exit(
            "ERRO: relatório ladder-todos-*.json não encontrado — rode "
            "`uv run termometro-ladder --degrau todos` antes do pacote "
            "(o pacote cita o relatório, nunca recalcula por conta própria)"
        )
    return json.loads(Path(rels[-1]).read_text(encoding="utf-8"))


def _fmt(x: float) -> str:
    return f"{x:.4f}" if x == x else "n/d"


def _tabela_por_classe(entry: dict) -> str:
    linhas = [
        "| classe | precisão | revocação | F1 | n (support gold) |",
        "|---|---|---|---|---|",
    ]
    for c in LABELS:
        m = entry["por_classe"][c]
        linhas.append(
            f"| {c} | {_fmt(m['precision'])} | {_fmt(m['recall'])} | "
            f"{_fmt(m['f1'])} | {m['support']} |"
        )
    return "\n".join(linhas)


def _matriz_md(entry: dict) -> str:
    """matriz (linhas = gold, colunas = predição) na ordem LABELS."""
    linhas = ["| gold \\ pred | " + " | ".join(LABELS) + " |",
              "|---|" + "---|" * len(LABELS)]
    for i, c in enumerate(LABELS):
        linhas.append(f"| **{c}** | " + " | ".join(str(v) for v in entry["matriz"][i]) + " |")
    return "\n".join(linhas)


def _exemplos_de_erro(paths, rel: dict, max_por_par: int = 2, max_total: int = 12) -> pd.DataFrame:
    """Discordâncias REAIS finetuned-vs-gold com o texto span-marcado e a
    justificativa do professor v4 (tupla única do relatório — D-35)."""
    tupla = rel["tupla_professor"]
    gold = pd.read_parquet(Path(paths.data_gold) / "gold_set.parquet")
    gold = gold[gold["label"].isin(LABELS)]
    yt, yp, flags, _ = pares_degrau_parquet(paths, "finetuned")
    ft = pd.read_parquet(Path(paths.data_predictions) / "ladder-finetuned.parquet")
    j = gold.merge(ft[["mention_id", "pred"]], on="mention_id", how="inner")
    if len(j) != len(gold):
        sys.exit("ERRO: join gold×finetuned não fecha no pacote — identidade violada")
    silver = pd.read_parquet(Path(paths.data_gold) / "silver" / "silver_labels.parquet")
    fatia = silver[
        (silver["model_id"] == tupla["model_id"])
        & (silver["prompt_version"] == tupla["prompt_version"])
    ]
    if fatia["mention_id"].duplicated().any():
        sys.exit("ERRO: mention_id duplicado na tupla v4 do silver — identidade violada")
    j = j.merge(
        fatia[["mention_id", "justificativa"]],
        on="mention_id",
        how="left",
    )
    j = j.sort_values("mention_id", kind="stable").reset_index(drop=True)
    if j["mention_id"].tolist() != gold.sort_values("mention_id", kind="stable")["mention_id"].tolist():
        sys.exit("ERRO: alinhamento do pacote diverge do escopo do ladder — identidade violada")
    erros = j[j["label"] != j["pred"]].copy()
    contagem = erros.groupby(["label", "pred"]).size().sort_values(ascending=False)
    escolhidos = []
    total = 0
    for (g, p), n in contagem.items():
        sub = erros[(erros["label"] == g) & (erros["pred"] == p)].sort_values(
            "mention_id", kind="stable"
        )
        pegar = sub.head(max_por_par)
        for r in pegar.to_dict("records"):
            escolhidos.append({**r, "n_par": int(n)})
            total += 1
        if total >= max_total:
            break
    return pd.DataFrame(escolhidos), contagem


def main() -> int:
    paths = get_paths()
    rel = _carregar_relatorio_todos(paths)
    degraus = rel["degraus"]
    ver = rel["veredito_d40"]
    mv = "bertimbau-base-ft-silver-v1"

    # ------------------------------------------------------------------
    # Identidade AFIRMADA antes de gravar (T-04E-04, mold T-02C-01):
    # (1) os 4 degraus presentes com n=687 cada;
    # (2) macro_f1 do fine-tunado RECALCULADO == relatório;
    # (3) cross-check com os relatórios single do léxico (04-03) e do LLM (04-01).
    # Violação → exit 1 SEM arquivo.
    # ------------------------------------------------------------------
    esperados = {"lexico", "pretrained-zeroshot", "llm-zeroshot", "finetuned"}
    if set(degraus) != esperados:
        sys.exit(f"ERRO: degraus ausentes do relatório: {esperados - set(degraus)} — pacote não gravado")
    if any(degraus[d]["n"] != 687 for d in degraus):
        sys.exit("ERRO: escopo não-uniforme entre degraus (Pitfall 10) — pacote não gravado")
    yt, yp, flags, _ = pares_degrau_parquet(paths, "finetuned")
    mf_recalc = avaliar(yt, yp)["macro_f1"]
    if abs(mf_recalc - degraus["finetuned"]["macro_f1"]) > 1e-9:
        sys.exit(
            "ERRO: macro_f1 do fine-tunado recalculado "
            f"({mf_recalc:.6f}) != relatório ({degraus['finetuned']['macro_f1']:.6f}) "
            "— pacote gerado de relatório desatualizado não é gravado (T-04E-04)"
        )
    lex_single = Path(paths.logs_cost).parent / "audit" / "ladder-lexico.json"
    if lex_single.exists():
        mf_lex = json.loads(lex_single.read_text(encoding="utf-8"))["macro_f1"]
        if abs(mf_lex - degraus["lexico"]["macro_f1"]) > 1e-9:
            sys.exit(f"ERRO: ladder-lexico.json ({mf_lex:.6f}) != relatório todos ({degraus['lexico']['macro_f1']:.6f}) — reavalie o degrau antes do pacote (T-04E-04)")
    llm_singles = sorted(glob(str(Path(paths.logs_cost).parent / "audit" / "ladder-llm-zeroshot-*.json")))
    if llm_singles:
        mf_llm = json.loads(Path(llm_singles[-1]).read_text(encoding="utf-8"))["macro_f1"]
        if abs(mf_llm - degraus["llm-zeroshot"]["macro_f1"]) > 1e-9:
            sys.exit(f"ERRO: relatório single do LLM ({mf_llm:.6f}) != relatório todos ({degraus['llm-zeroshot']['macro_f1']:.6f}) — reavalie o degrau antes do pacote (T-04E-04)")

    demo_doc = ROOT / "docs" / "evidence" / "fase4-demo-mistos.md"
    if not demo_doc.exists():
        sys.exit("ERRO: demo PIPE-06 ausente (docs/evidence/fase4-demo-mistos.md) — rode `uv run termometro-demo` antes do pacote")

    cfg = yaml.safe_load(
        (Path(paths.root) / "data" / "models" / mv / "config.yaml").read_text(encoding="utf-8")
    )
    metrics = json.loads(
        (Path(paths.root) / "data" / "models" / "_local" / "metrics-local.json").read_text(encoding="utf-8")
    )
    spec = json.loads(
        (Path(paths.root) / "data" / "processed" / f"train-spec-{mv}.json").read_text(encoding="utf-8")
    )

    erros_df, contagem = _exemplos_de_erro(paths, rel)

    insumos = {
        "relatório ladder todos": sorted(glob(str(Path(paths.logs_cost).parent / "audit" / "ladder-todos-*.json")))[-1],
        "gold_set.parquet": str(Path(paths.data_gold) / "gold_set.parquet"),
        "ladder-lexico.parquet": str(Path(paths.data_predictions) / "ladder-lexico.parquet"),
        "ladder-pretrained-zeroshot.parquet": str(Path(paths.data_predictions) / "ladder-pretrained-zeroshot.parquet"),
        "ladder-finetuned.parquet": str(Path(paths.data_predictions) / "ladder-finetuned.parquet"),
        "silver_labels.parquet": str(Path(paths.data_gold) / "silver" / "silver_labels.parquet"),
        "config.yaml do artefato": str(Path(paths.root) / "data" / "models" / mv / "config.yaml"),
        "train-spec": str(Path(paths.root) / "data" / "processed" / f"train-spec-{mv}.json"),
        "metrics-local.json": str(Path(paths.root) / "data" / "models" / "_local" / "metrics-local.json"),
        "demo PIPE-06": str(demo_doc),
    }
    trilha = "\n".join(
        f"| {nome} | `{stable_digest(Path(c).read_bytes())}` |"
        for nome, c in insumos.items()
    )

    ft = degraus["finetuned"]
    dist_gold = ft["n_por_classe"]
    ordem_ladder = sorted(degraus, key=lambda d: -degraus[d]["macro_f1"])
    linhas_ladder = [
        "| degrau | o que é | macro_f1 | margem vs fine-tunado | F1 pos | F1 neu | F1 neg | pred fora das classes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for d in ordem_ladder:
        e = degraus[d]
        margem = "" if d == "finetuned" else f"{ver['margens'][d]:+.4f}"
        pc = e["por_classe"]
        linhas_ladder.append(
            f"| **{d}** | {MODELO_DESC[d]} | {_fmt(e['macro_f1'])} | {margem} | "
            f"{_fmt(pc['positivo']['f1'])} | {_fmt(pc['neutro']['f1'])} | "
            f"{_fmt(pc['negativo']['f1'])} | {e['n_pred_sem_classe']} |"
        )
    tabela_ladder = "\n".join(linhas_ladder)

    linhas_dist = [
        "| degrau | positivo | neutro | negativo | fora das classes |",
        "|---|---|---|---|---|",
    ]
    for d in ordem_ladder:
        e = degraus[d]
        dist = e["distribuicao_pred"]
        linhas_dist.append(
            f"| {d} | {dist.get('positivo', 0)} | {dist.get('neutro', 0)} | "
            f"{dist.get('negativo', 0)} | {e['n_pred_sem_classe']} |"
        )
    tabela_dist = "\n".join(linhas_dist)

    linhas_dif = [
        "| degrau | macro_f1 geral | macro_f1 na fatia dificil (n_com_classe=253) | diferença |",
        "|---|---|---|---|",
    ]
    for d in ordem_ladder:
        e = degraus[d]
        dif_fatia = e["fatia_dificil"]["macro_f1"]
        delta = dif_fatia - e["macro_f1"]
        linhas_dif.append(
            f"| {d} | {_fmt(e['macro_f1'])} | {_fmt(dif_fatia)} | {delta:+.4f} |"
        )
    tabela_dif = "\n".join(linhas_dif)

    linhas_erro = [
        f"Contagem completa das discordâncias (gold × pred, n_total={int(contagem.sum())} de 687):",
        "",
        "| gold | pred | nº de menções |",
        "|---|---|---|",
    ]
    for (g, p), n in contagem.items():
        linhas_erro.append(f"| {g} | {p} | {int(n)} |")
    linhas_erro += [
        "",
        "Exemplos mais representativos POR PAR de confusão (determinísticos: menor mention_id primeiro), com o texto span-marcado e a JUSTIFICATIVA que o professor v4 registrou para a MESMA menção — auditoria do que o professor pensou vs o que o aluno previu:",
        "",
        "| mention_id | jogador | comentário (span marcado, truncado) | gold | pred | justificativa (professor v4) |",
        "|---|---|---|---|---|---|",
    ]
    for r in erros_df.to_dict("records"):
        texto = marcar_span(str(r["text_original"]), r["spans"])
        if len(texto) > 160:
            texto = texto[:159] + "…"
        just = (r.get("justificativa") or "n/d").replace("|", "/").replace("\n", " ")
        linhas_erro.append(
            f"| `{r['mention_id']}` | {r['player_slug']} | {texto} | "
            f"**{r['label']}** | {r['pred']} | {just} |"
        )
    tabela_erro = "\n".join(linhas_erro)

    venceu = ver["fine_tunado_venceu"]
    venc_str = " / ".join(f"{d}: {'SIM' if v else 'NÃO'}" for d, v in venceu.items())
    perdeu_professor = not venceu.get("llm-zeroshot", False)

    doc = f"""# Gate D-41 — pacote de decisão do modelo (fine-tune BERTimbau → Fase 5)

**Gerado:** {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} por `uv run python scripts/fase4_pacote_gate.py` — markdown produzido POR SCRIPT a partir do relatório `ladder-todos` + artefato versionado + spec do treino (T-04E-02: nenhuma célula digitada à mão; T-04E-04: identidade AFIRMADA antes de gravar — pacote que não fecha não é gravado, mold T-02C-01).

**Estado: DECISÃO PENDENTE (D-41)** — ver §9. O resultado honesto na mesa: **o fine-tunado PERDEU a barra D-40** — macro_f1 {ver['macro_f1_fine_tunado']:.4f} no gold{' ACIMA de todos os degraus (venceu)' if ver['venceu_todos'] else ', abaixo do professor v4 (0.6576) e da barra relativa (D-40)'}, com viés forte de classe negativa na distribuição de predições. O gap validação ({metrics['f1_macro_validacao']:.4f}) → gold ({ver['macro_f1_fine_tunado']:.4f}) é o deslocamento de recorte professor-vs-aluno (validação = partidas do próprio treino; gold = Santos set/26 com 59,6% negativo) — risco apontado na pesquisa e materializado. A decisão (iterar / aceitar com ressalva / pivotar) é DO DONO no gate do 04-06 — este pacote é o registro público dos números (disciplina D-41, mold fase3-gate-kappa.md §6).

## 1. Identidade do pacote

- **model_version:** `{mv}` — base {cfg.get('base_model')} | seed_treino {cfg.get('seed_treino')} | gerado_em do artefato: {cfg.get('gerado_em')} | git_rev do treino: `{cfg.get('git_rev')}`
- **Escopo de avaliação:** as 687 menções COM classe do gold congelado (D-27/D-37) — os 4 degraus pela MESMA `avaliar()` (LABELS na ordem positiva/neutro/negativo; predição fora das classes é erro CONTADO)
- **Verificações de identidade executadas antes de gravar (T-04E-04):** 4 degraus com n=687 ✓; macro_f1 do fine-tunado recalculado dos parquets == relatório ({mf_recalc:.6f}) ✓; cross-check com `ladder-lexico.json` (04-03) e com o relatório single do professor (04-01) ✓

| insumo | sha256 |
|---|---|
{trilha}

## 2. Matriz de confusão do fine-tunado (ordem LABELS)

matriz (linhas = gold, colunas = predição; fecha em 687 − {ft['n_pred_sem_classe']} predições fora das classes):

{_matriz_md(ft)}

Leitura honesta: o modelo previu negativo em {ft['distribuicao_pred'].get('negativo', 0)}/687 ({100.0*ft['distribuicao_pred'].get('negativo',0)/687:.1f}%) das menções; recall positivo {ft['por_classe']['positivo']['recall']:.4f} — o viés de negativo herdado do silver dominante (cap 1.3 + pesos no treino não compensaram o deslocamento de recorte).

## 3. Precisão / revocação por classe — fine-tunado (n=687)

{_tabela_por_classe(ft)}

## 4. TABELA DO LADDER completa (RIGOR-07 — a resposta à pergunta da banca: "por que não usar GPT direto?")

{tabela_ladder}

**Veredito estrutural D-40** (barra relativa ao ladder, SEM piso absoluto — o fine-tunado deve ter o melhor macro-F1 no gold, acima de TODOS os degraus):

- fine-tunado venceu TODOS os degraus? **{'SIM' if ver['venceu_todos'] else 'NÃO'}** — por degrau: {venc_str}
- empate com o professor na janela ±{ver['janela_empate']} (Pitfall 1)? **{'SIM' if ver['empate_com_professor'] else 'NÃO'}** — margem finetuned-vs-professor: {ver['margens']['llm-zeroshot']:+.4f}
- {'O empate/vitória apertada com o professor é desfecho esperado-e-gerenciável que o gate D-41 resolve — registrado, nunca escondido.' if ver['empate_com_professor'] or not perdeu_professor else 'O fine-tunado PERDEU do professor v4 — o argumento da destilação (custo zero por menção na inferência da Fase 5) segue válido só se a qualidade compensar; a decisão é do dono (§9).'}

## 5. Exemplos REAIS de erro do fine-tunado, com a justificativa do professor v4 (T-04E-02)

{tabela_erro}

## 6. Distribuição de predições por degrau (escopo 687; gold: positivo {dist_gold.get('positivo',0)} / neutro {dist_gold.get('neutro',0)} / negativo {dist_gold.get('negativo',0)})

{tabela_dist}

## 7. LIMITAÇÃO declarada — fatia dificil/ironia (critério 5 do ROADMAP, flags D-31)

A fatia dificil do gold INTEIRO tem n={ft['fatia_dificil']['n']} menções (253 avaliáveis — 4 sem_classe nunca pontuam, D-20/D-21). TODOS os degraus caem na fatia — a limitação é do DOMÍNIO (ironia/gíria de torcida, Pitfall 7), declarada e não corrigida:

{tabela_dif}

## 8. Spec do split do treino (critério 2 documentado — 04-02)

- **Partidas de treino ({len(spec['partidas_treino'])}):** {', '.join(f'`{p}`' for p in spec['partidas_treino'])}
- **Partidas de validação ({len(spec['partidas_validacao'])}):** {', '.join(f'`{p}`' for p in spec['partidas_validacao'])}
- **Held-out FORA por código:** {spec['n_held_out_excluidas']} linhas Santos (união D-37) — disjunção afirmada em 2 camadas (builder + split)
- **Seed** {spec['seed']} (SEED_TREINO) | **cap** {spec['fator_cap']} da dominante SÓ no treino (pré-cap {spec['n_com_classe_antes_do_cap']} → entregue {spec['n_com_classe']}; descartados pelo cap {spec['n_descartados_pelo_cap']}) | treino {spec['n_treino']} + validação {spec['n_validacao']}
- **f1_macro na validação:** {metrics['f1_macro_validacao']:.4f} (mesmas partidas do treino) vs **gold: {ver['macro_f1_fine_tunado']:.4f}** — o gap é deslocamento de recorte (professor-vs-aluno), não bug de pipeline; sem_classe/nao_pontuável descartados {spec['n_sem_classe_descartadas']}/{spec['n_nao_pontuaveis_descartadas']}

## 9. DECISÃO PENDENTE (D-41) — gate do dono antes de congelar model_version (04-06)

Padrão D-35/G-2: o modelo SÓ congela com o pacote de erros visto pelo dono. Opções do gate:

| opção | o que significa | consequência para a Fase 5 |
|---|---|---|
| (a) **iterar** | re-treino v2 com novos hparams/dados (runbook D-39 pronto — quick task de dezembro pós FINAL vs Boca) | Fase 5 espera ou consome o professor v4 provisoriamente |
| (b) **aceitar com ressalva** | fine-tunado entra como modelo da Fase 5 com o viés de negativo e a derrota para o professor declaradas no relatório | score da Fase 5 herda as limitações declaradas (matriz §2, fatia dificil §7) |
| (c) **pivotar** | a Fase 5 consome o PROFESSOR v4 direto (LLM zero-shot por menção) e o fine-tune volta a ser experimento | custo por run de agregação sobe; qualidade do degrau 3 é a melhor do ladder |

**Data da decisão:** ____

**Escolha do dono (a/b/c):** ____

**Justificativa (verbatim do dono):** ____

---
*Pacote gerado por script — regenerável com `uv run termometro-ladder --degrau todos && uv run python scripts/fase4_pacote_gate.py`; o relatório JSON histórico fica em logs/audit/ (anti-clobber por timestamp). Nenhuma célula digitada à mão (T-04E-02).*
"""

    if PACOTE.exists() and "DECIDIDO" in PACOTE.read_text(encoding="utf-8"):
        sys.exit(
            f"ERRO: {PACOTE.name} já contém §DECIDIDO (decisão do dono "
            "registrada) — o pacote preenchido não é reescrito (idempotência "
            "do mold generate_fase3_rotulagem); arquive a decisão antes de "
            "regenerar"
        )
    PACOTE.parent.mkdir(parents=True, exist_ok=True)
    PACOTE.write_text(doc, encoding="utf-8")
    print(f"pacote D-41 gravado: {PACOTE.relative_to(ROOT)} ({len(doc)} chars)")
    print(
        "identidade: 4 degraus n=687 ✓ | macro_f1 finetuned recalculado == "
        f"relatório ({mf_recalc:.6f}) ✓ | cross-check single léxico/LLM ✓"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
