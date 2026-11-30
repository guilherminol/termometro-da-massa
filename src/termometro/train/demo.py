"""Demo PIPE-06 (04-05) — comentários mistos REAIS do gold resolvidos POR
MENÇÃO com as predições do degrau fine-tunado (o valor central do produto:
dado um comentário misto "O Hulk foi bem demais, mas o Scarpa sumiu",
atribuir positivo ao Hulk e negativo ao Scarpa — PROJECT.md).

MOLDES (04-PATTERNS / RESEARCH):
- Seleção determinística com seed gravada = `sampling.py:464-472`: sort
  estável por mention_id → UM `sample(frac=1.0, random_state=seed)` →
  ordem/seed registradas na saída (GOLD_SEED/SEED_TREINO têm o mesmo padrão).
- Join por mention_id AFIRMADO = `kappa.py:170-197`/`ladder.py`: join que
  não fecha não reporta (T-03D-03) — mention faltante no parquet de predição
  é ValueError citando o checkpoint Colab do 04-04 (nunca demo parcial
  silencioso).
- Doc gerado POR SCRIPT = `docs/evidence/held-out-decision.md`: markdown
  inteiro produzido do dado — NENHUM exemplo fabricado ou número digitado à
  mão (T-04E-02: exemplo escolhido/editado a dedo é tampering do veredito).

REGRAS (behavior do plano):
- misto = comentário cujas menções COM classe (`label ∈ LABELS`) carregam
  ≥ 2 classes distintas; sem_classe/nao_pontuável nunca pontuam (D-20/D-21).
- Canário: comentário misto com menções de Hulk E Scarpa com classes gold
  OPOSTAS é marcado `hulk_scarpa=True` e vai primeiro. O canário literal
  pode não existir no gold real (Hulk saiu do clube e é nao_pontuável,
  D-23) — nesse caso o primeiro par OPOSTO (positivo+negativo) do gold
  destaca-se e a RESSALVA fica registrada no doc; exemplos são SEMPRE
  reais (proibição do plano: nunca fabricar/ajustar manualmente).
- Span marcado `[ENT]…[/ENT]` com a MESMA `marcar_span` do treino
  (dataset.py 04-02 — o PIPE-06 mora na span-marcagem, RESEARCH Pattern 4).

Este módulo é Puro cálculo + I/O de doc: NENHUMA chamada de rede, NENHUM
segredo; torch/transformers NUNCA são importados aqui (D-42/D-43).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import time  # noqa: E402  (após o setdefault de PYTHONUTF8)
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from termometro.config import stable_digest  # noqa: E402
from termometro.train.dataset import marcar_span  # noqa: E402
from termometro.train.ladder import LABELS  # noqa: E402

# Seed do demo — constante de módulo (mold GOLD_SEED/SEED_TREINO): trocar a
# seed depois invalida a ordem registrada no doc — é emenda, nunca silêncio.
SEED_DEMO = 20261110

GOLD_SET_NAME = "gold_set.parquet"

# degrau do demo → parquet de predição do ladder (schema único 04-01/03/04).
# O default é o fine-tunado — o vencedor ESPERADO da barra D-40; o real
# (0,4929 < professor 0,6576) está no pacote D-41 e é decisão do dono.
PRED_PARQUET_NAMES = {"finetuned": "ladder-finetuned.parquet"}

DOC_NAME = "fase4-demo-mistos.md"

# Par de jogadores do canário PIPE-06 (PROJECT.md core value, verbatim).
CANARIO_PLAYERS = ("hulk", "scarpa")

# Truncamento do comentário na tabela (o canário é exibido INTEIRO).
TRUNCAR = 140


def selecionar_mistos(gold_df: pd.DataFrame, seed: int = SEED_DEMO):
    """Seleciona os comentários mistos do gold por regra DETERMINÍSTICA.

    misto = grupo (comment_id) cujas menções COM classe (`label ∈ LABELS`)
    carregam ≥ 2 classes distintas — sem_classe/nao_pontuável nunca pontuam
    (D-20/D-21). O número real EMERGE do dado e é REPORTADO (nada digitado à
    mão); os testes pinam a REGRA com fixture sintética.

    Determinismo (mold sampling.py:464-472): sort estável por mention_id →
    UM `sample(frac=1.0, random_state=seed)` → reset_index; a seed vai na
    coluna e no resumo. Devolve (df_mistos, resumo) com resumo =
    {n_mistos, n_mencoes_mistos, seed}.
    """
    com_classe = gold_df[gold_df["label"].isin(LABELS)]
    if com_classe.empty:
        raise ValueError(
            "selecionar_mistos: nenhuma menção com classe no gold de entrada "
            "(label ∈ LABELS) — sem_classe/nao_pontuável nunca pontuam "
            "(D-20/D-21); confira o parquet (coluna 'label' preenchida)"
        )
    por_comentario = com_classe.groupby("comment_id")["label"].nunique()
    ids_mistos = set(por_comentario[por_comentario > 1].index)
    df_mistos = com_classe[com_classe["comment_id"].isin(ids_mistos)].copy()
    # ordem às cegas determinística (mold sampling.py:464-472)
    df_mistos = (
        df_mistos.sort_values("mention_id", kind="stable")
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    df_mistos["seed"] = int(seed)
    resumo = {
        "n_mistos": int(len(ids_mistos)),
        "n_mencoes_mistos": int(len(df_mistos)),
        "seed": int(seed),
    }
    return df_mistos, resumo


def priorizar_canario(df_mistos: pd.DataFrame):
    """Marca e MOVE PARA FRENTE o canário PIPE-06 (determinístico).

    Canário literal: comentário misto contendo menções de Hulk E Scarpa
    (player_slug) com classes gold OPOSTAS → `hulk_scarpa=True`. Sem par
    Hulk/Scarpa (o gold real: Hulk é ex-jogador nao_pontuável, D-23):
    o primeiro comentário com par OPOSTO (positivo+negativo) é o destacado
    e a RESSALVA vai registrada — exemplos são SEMPRE reais (proibição do
    plano). A ordem do restante segue determinística pelo menor mention_id
    de cada comentário (nenhuma dependência da ordem física do df).

    Devolve (df_ordenado, canario_info) com canario_info =
    {comment_id, hulk_scarpa, classes, ressalva}.
    """
    grupos = {
        str(cid): sub
        for cid, sub in df_mistos.groupby("comment_id", sort=False)
    }
    _players = {
        cid: {str(p).lower(): set(g[g["player_slug"].str.lower() == p]["label"])
              for p in g["player_slug"].str.lower().unique()}
        for cid, g in grupos.items()
    }

    def _classes(cid):
        return {p: sorted(s) for p, s in _players[cid].items()}

    canario_id, hulk_scarpa, ressalva = None, False, None
    # (1) canário literal: Hulk E Scarpa com classes opostas
    for cid in sorted(grupos):
        players = _players[cid]
        hulk_labels = players.get("hulk", set())
        scarpa_labels = players.get("scarpa", set())
        if hulk_labels and scarpa_labels and hulk_labels != scarpa_labels:
            canario_id, hulk_scarpa = cid, True
            break
    if canario_id is None:
        # (2) fallback honesto: primeiro par oposto positivo+negativo (a
        # ordem é determinística pelo menor mention_id do comentário)
        for cid in sorted(grupos, key=lambda c: str(min(grupos[c]["mention_id"].astype(str)))):
            rotulos = set().union(*_players[cid].values()) if _players[cid] else set()
            if {"positivo", "negativo"} <= rotulos:
                canario_id = cid
                ressalva = (
                    "O canário literal Hulk/Scarpa não existe no gold com "
                    "classe: Hulk saiu do clube e toda menção a ex-jogador é "
                    "nao_pontuável (D-23), logo não há menção de Hulk com "
                    "classe no held-out. O destaque abaixo é o primeiro "
                    "comentário misto REAL do gold com par de classes "
                    "opostas (positivo+negativo) — o MECANISMO demonstrado é "
                    "o mesmo (resolução por menção com spans), nenhum "
                    "exemplo foi fabricado."
                )
                break
        if canario_id is None:  # nenhum par pos+neg (ex.: só pos+neutro)
            canario_id = str(
                min(grupos, key=lambda c: str(min(grupos[c]["mention_id"].astype(str))))
            )
            ressalva = (
                "Nenhum comentário misto do gold carrega o par "
                "positivo+negativo; o destaque é o primeiro comentário "
                "misto REAL na ordem determinística (classes distintas "
                "presentes: "
                + ", ".join(sorted(set().union(*_players[canario_id].values())))
                + ")."
            )

    demais = [c for c in sorted(grupos, key=lambda c: str(min(grupos[c]["mention_id"].astype(str)))) if c != canario_id]
    ordem = [canario_id] + demais
    df_ordenado = pd.concat([grupos[c] for c in ordem], ignore_index=True)
    canario_info = {
        "comment_id": canario_id,
        "hulk_scarpa": hulk_scarpa,
        "classes": _classes(canario_id),
        "ressalva": ressalva,
    }
    return df_ordenado, canario_info


def resolver_por_mencao(df_mistos: pd.DataFrame, pred_parquet):
    """Resolve CADA menção dos mistos com a predição do degrau (join por
    mention_id AFIRMADO — mold kappa.py:170-197).

    - mention_id dos mistos AUSENTE no parquet → ValueError citando o
      checkpoint Colab do 04-04 (demo parcial silencioso = exemplo fabricado
      por omissão);
    - mention_id DUPLICADO no parquet → ValueError (join desalinhado
      fabrica métrica, T-03D-03);
    - por linha: jogador, texto span-marcado [ENT]/[/ENT] (marcar_span do
      dataset.py 04-02), gold, pred, acerto.

    `pred_parquet` é o caminho do parquet do ladder (schema único:
    mention_id, pred[, prob_<classe>]). Devolve df_resolvido com os attrs
    (`resumo`/`canario`/`degrau`/`insumos`) copiados da entrada.
    """
    pred = pd.read_parquet(pred_parquet)
    if pred["mention_id"].duplicated().any():
        duplicados = sorted(
            pred.loc[pred["mention_id"].duplicated(), "mention_id"]
            .astype(str)
            .unique()
        )
        raise ValueError(
            f"resolver_por_mencao: mention_id duplicado no parquet de "
            f"predição ({duplicados[:5]}…) — join desalinhado fabrica "
            "métrica (T-03D-03); o parquet do ladder é 1 linha por menção"
        )
    ids_gold = set(df_mistos["mention_id"].astype(str))
    ids_pred = set(pred["mention_id"].astype(str))
    faltantes = sorted(ids_gold - ids_pred)
    if faltantes:
        raise ValueError(
            f"resolver_por_mencao: {len(faltantes)} mention_id(s) dos mistos "
            f"SEM predição no parquet ({faltantes[:5]}…) — o join por "
            "mention_id não fecha e um demo parcial é exemplo fabricado por "
            "omissão; traga o parquet completo do checkpoint Colab do 04-04 "
            "(data/predictions/ladder-finetuned.parquet, 687 linhas — "
            "`uv run --with torch --with transformers==5.22.1 python "
            "scripts/d44_treino_local.py --infer` no runtime local)"
        )
    j = df_mistos.merge(
        pred[["mention_id", "pred"]],
        on="mention_id",
        how="inner",
        suffixes=("_gold", "_pred"),
        validate="1:1",
    )
    j["texto_marcado"] = [
        marcar_span(str(t), s) for t, s in zip(j["text_original"], j["spans"])
    ]
    j["jogador"] = j["player_slug"].astype(str)
    j["gold"] = j["label"].astype(str)
    j["pred"] = j["pred"].astype(str)
    j["acerto"] = j["gold"] == j["pred"]
    j.attrs = dict(df_mistos.attrs)  # resumo/canario/degrau/insumos seguem
    return j


def _truncar(texto: str) -> str:
    return texto if len(texto) <= TRUNCAR else texto[: TRUNCAR - 1] + "…"


def gerar_doc_demo(df_resolvido: pd.DataFrame, paths) -> Path:
    """Gera docs/evidence/fase4-demo-mistos.md POR SCRIPT (mold
    held-out-decision.md: markdown inteiro produzido do dado — NENHUMA
    edição manual de número/texto; T-04E-02).

    `paths` é a RAIZ do repo (Path) OU o objeto Paths do config (tem
    `.data_gold`) — o doc nasce em <raiz>/docs/evidence/fase4-demo-mistos.md.
    Os metadados (resumo, canário, degrau, insumos) vêm dos attrs do
    df_resolvido (setados pelo comando termometro-demo); attrs ausentes
    degradam para o que o próprio df prova (n_mistos = comentários
    distintos presentes).
    """
    # Paths do config tem .data_gold; um pathlib.Path TAMBÉM tem `.root`
    # (a raiz do drive, string '\\') — detectar por data_gold, nunca por
    # root (bug do primeiro GREEN: Path('\\')/docs jogou o doc na raiz do
    # disco em silêncio).
    raiz = Path(paths.root) if hasattr(paths, "data_gold") else Path(paths)
    resumo = dict(getattr(df_resolvido, "attrs", {}).get("resumo", {}))
    if not resumo:
        resumo = {
            "n_mistos": int(df_resolvido["comment_id"].nunique()),
            "n_mencoes_mistos": int(len(df_resolvido)),
            "seed": int(df_resolvido["seed"].iloc[0]) if "seed" in df_resolvido.columns else SEED_DEMO,
        }
    canario = dict(getattr(df_resolvido, "attrs", {}).get("canario", {}))
    degrau = getattr(df_resolvido, "attrs", {}).get("degrau", "finetuned")
    insumos = getattr(df_resolvido, "attrs", {}).get("insumos", {})

    linhas = [
        "# Demo PIPE-06 — comentários mistos resolvidos por menção",
        "",
        f"**Gerado:** {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
        "por `uv run termometro-demo` — markdown produzido POR SCRIPT a "
        "partir do gold congelado + das predições do degrau fine-tunado "
        "(T-04E-02: nenhuma célula digitada à mão — padrão "
        "held-out-decision.md).",
        "",
        "**Regra dos mistos:** comentários cujas menções COM classe carregam "
        "≥ 2 classes distintas (LABELS; sem_classe nunca pontua, D-20/D-21) "
        f"— n_mistos: {resumo['n_mistos']} comentários / "
        f"{resumo['n_mencoes_mistos']} menções (número REAL do gold, "
        "medido por script; a pesquisa estimava ~79/~212 VERIFIED).",
        f"**Seed:** {resumo['seed']} (mold GOLD_SEED — sort estável → um "
        "shuffle com seed → ordem registrada; trocar a seed é emenda).",
        "",
        "## Identidade dos insumos",
        "",
        "| insumo | sha256 |",
        "|---|---|",
    ]
    for nome, caminho in insumos.items():
        caminho = Path(caminho)
        digest = stable_digest(caminho.read_bytes()) if caminho.exists() else "AUSENTE"
        linhas.append(f"| {nome} ({caminho.name}) | `{digest}` |")
    linhas += [
        f"| degrau do demo | `{degrau}` |",
        "",
        "## CANÁRIO",
        "",
    ]
    if canario.get("ressalva"):
        linhas += [f"**Ressalva:** {canario['ressalva']}", ""]
    rotulo_canario = (
        "Canário literal Hulk + Scarpa (classes opostas — PIPE-06)"
        if canario.get("hulk_scarpa")
        else "Destaque (primeiro par oposto REAL do gold — ressalva acima)"
    )
    linhas += [f"**{rotulo_canario}** — comment_id `{canario.get('comment_id', 'n/d')}`:", ""]

    id_canario = canario.get("comment_id")
    sub = df_resolvido[df_resolvido["comment_id"] == id_canario] if id_canario else df_resolvido
    linhas += ["| mention_id | comentário (span marcado, INTEIRO) | jogador | gold | pred | ✓/✗ |",
               "|---|---|---|---|---|---|"]
    for r in sub.to_dict("records"):
        marca = "✓" if r["acerto"] else "✗"
        linhas.append(
            f"| `{r['mention_id']}` | {_truncar(r['texto_marcado'])} "
            f"| {r['jogador']} | {r['gold']} | {r['pred']} | {marca} |"
        )

    linhas += [
        "",
        "## Tabela dos mistos (todas as menções, ordem determinística)",
        "",
        "| mention_id | comentário (span marcado, truncado) | jogador | gold | pred | ✓/✗ |",
        "|---|---|---|---|---|---|",
    ]
    for r in df_resolvido.to_dict("records"):
        marca = "✓" if r["acerto"] else "✗"
        linhas.append(
            f"| `{r['mention_id']}` | {_truncar(r['texto_marcado'])} "
            f"| {r['jogador']} | {r['gold']} | {r['pred']} | {marca} |"
        )

    n_total = int(len(df_resolvido))
    n_acertos = int(df_resolvido["acerto"].sum())
    por_classe_gold = (
        df_resolvido.groupby("gold")["acerto"].agg(["sum", "count"]).to_dict("index")
    )
    linhas += [
        "",
        "## Contagem final (acertos por menção nos mistos)",
        "",
        f"- acertos: **{n_acertos}/{n_total}** "
        f"({(100.0 * n_acertos / n_total):.1f}% do exemplo PIPE-06 no degrau "
        f"`{degrau}`) — o número honesto inclui os ERROS acima; o veredito "
        "completo do ladder está no pacote D-41 "
        "(docs/evidence/fase4-model-gate.md).",
        "- por classe gold:",
    ]
    for classe, m in sorted(por_classe_gold.items()):
        linhas.append(
            f"  - {classe}: {int(m['sum'])}/{int(m['count'])} acertos"
        )
    linhas += [
        "",
        "Esta é a MESMA resolução por menção que o score da Fase 5 consome "
        "(comentário misto → predições por menção com spans).",
        "",
    ]

    destino = raiz / "docs" / "evidence" / DOC_NAME
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(linhas), encoding="utf-8")
    return destino
