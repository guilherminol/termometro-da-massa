"""Build determinístico do manifest do gold set (RIGOR-02 — D-28/D-29/D-31/D-37).

Unidade do gold é a MENÇÃO julgada (D-28/D-24: 1 linha por jogador×comentário,
a granularidade já colapsada pelo extrator — este módulo NUNCA re-deriva). O
manifest cobre o held-out INTEIRO sem amostragem (D-29) — e, DESDE a emenda
D-37 (2026-09-21, dono durante o gate RIGOR-02), o held-out tem DUAS partidas:
a ida D-27 (Santos fora, D 0x2) + a volta (Santos casa, V 4x2) INTEIRA
(X + instagram). O build default é a UNIÃO dos pools com UM shuffle GLOBAL:
a ordem às cegas nunca clusteriza por partida (bloco ida → volta revelaria o
resultado pela posição); todas as linhas de todos os pools entram, incluindo
as nao_pontuáveis (julgadas sem classe, D-21).

A ordem às cegas (protocolo §6) é determinística e registrada: ordenação
canônica por mention_id → UM shuffle com `random_state=seed` (GOLD_SEED,
constante do protocolo) → coluna `ordem` (1..N) e `lote` (blocos de
GOLD_LOTE_TAMANHO). Mesma seed → mesma ordem byte a byte — auditável pela
banca (T-03B-04).

O subconjunto da 2ª passada (D-30/D-31) é estratificado APENAS por flags
observáveis pré-existentes (coluna `ambiguous`, kkk/🤡 no text_norm, gírias do
slang.yaml via load_slang_lexicon, hashtag) — A CLASSE NÃO EXISTE no momento do
sorteio: sortear por qualquer derivado de rótulo (de LLM ou de modelo) infla o
κ circularmente (avaliação circular, Pitfall 3; proibição do frontmatter). O
subconjunto é sorteado de DENTRO das pontuáveis — κ computável em 100% da
amostra (recomendação registrada do RESEARCH Open Question 1).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import re  # noqa: E402  (após o setdefault de PYTHONUTF8)
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from termometro.aliases import load_slang_lexicon  # noqa: E402

# --- constantes do protocolo (mudar é EMENDA ao §5 do protocolo-gold.md, com
# registro no 03-06 — nunca edição silenciosa de constante; frontmatter do plano).
GOLD_LOTE_TAMANHO = 50  # §6: lotes de ~50 com pausa (fadiga vira ruído de rótulo)
GOLD_RETEST_ALVO = 100  # D-31: subconjunto da 2ª passada ≈100 menções (~60 comentários)
# Seed da ordem às cegas da 1ª passada — gravada no manifest (coluna `seed`);
# trocá-la DEPOIS de anotar invalida os rótulos humanos e o κ (reversibility: costly).
GOLD_SEED = 20260918
# Seed PRÓPRIA da 2ª passada (D-30: ordem RE-embaralhada entre passadas) —
# distinta da principal por construção.
SEED_RETEST = 20260919
# Partida held-out da decisão D-27 e fonte do pool singular — hoje são os
# defaults do OVERRIDE --match/--source da CLI (reprodutibilidade de um pool;
# §5 do protocolo-gold.md). O build DEFAULT é a união GOLD_POOLS_DEFAULT (D-37).
GOLD_MATCH_DEFAULT = "2026-09-09-sulamericana-santos-fora"
GOLD_SOURCE_DEFAULT = "x"

# D-37 (emenda de protocolo, 2026-09-21, dono durante o gate RIGOR-02): o
# held-out passa a ter DUAS partidas — a ida D-27 (Santos fora, D 0x2) + a
# volta (Santos casa, V 4x2, 16/09) INTEIRA (X + instagram). Mesmo adversário,
# resultado oposto = par controlado: o gold só-de-derrota enviesava as classes
# (61% negativo nos primeiros rótulos do dono), contaminando o fine-tune (F4)
# e fragilizando o κ da classe positivo no gate. O conjunto NUNCA entra no
# silver — o assert de disjunção da 03-05 consome HELD_OUT_MATCH_IDS.
HELD_OUT_MATCH_IDS = frozenset({
    GOLD_MATCH_DEFAULT,
    "2026-09-16-sulamericana-santos-casa",
})

# Pools (match_id, source) do build DEFAULT — a união do held-out inteiro
# (volta inteira = X + instagram, decisão do dono). O override --match/
# --source da CLI reproduz um pool único; o default materializa a D-37.
GOLD_POOLS_DEFAULT = (
    (GOLD_MATCH_DEFAULT, GOLD_SOURCE_DEFAULT),
    ("2026-09-16-sulamericana-santos-casa", "x"),
    ("2026-09-16-sulamericana-santos-casa", "instagram"),
)

# Schema pinado do manifest: as 13 colunas de menção (mesma ordem do contrato
# 02-03) + as 5 colunas do gold — NUNCA re-ordenado nem estendido por conveniência.
GOLD_MANIFEST_COLUMNS = (
    "mention_id",
    "comment_id",
    "match_id",
    "source",
    "player_slug",
    "ambiguous",
    "nao_pontuavel",
    "spans",
    "matched_aliases",
    "text_original",
    "text_norm",
    "author_hash",
    "lang",
    "dificil",
    "segunda_passada",
    "lote",
    "ordem",
    "seed",
)

GOLD_MANIFEST_NAME = "gold_manifest.parquet"


def marcar_dificeis(df: pd.DataFrame, slang_terms) -> pd.Series:
    """Flag `dificil` (fatia de casos difíceis do §7) SOMENTE de fontes
    observáveis pré-existentes (D-31): coluna `ambiguous` + kkk/🤡 no text_norm
    (lower) + termos de gíria do slang.yaml (re.escape — termo é dado, nunca
    regex) + hashtag #\\w+. Os termos vêm do dicionário validado do repo —
    nunca lista paralela no módulo (mesmo princípio D-22/D-23).
    """
    texto = df["text_norm"].fillna("").astype(str).str.lower()
    flags = df["ambiguous"].fillna(False).astype(bool)
    flags = flags | texto.str.contains("kkk", regex=False, na=False)
    flags = flags | texto.str.contains("🤡", regex=False, na=False)
    termos = sorted(set(slang_terms))
    if termos:
        flags = flags | texto.str.contains(
            "|".join(re.escape(t) for t in termos), regex=True, na=False
        )
    flags = flags | texto.str.contains(r"#\w+", regex=True, na=False)
    return flags


def _subconjunto_retest(
    df: pd.DataFrame,
    alvo: int = GOLD_RETEST_ALVO,
    seed: int = SEED_RETEST,
) -> pd.DataFrame:
    """Sorteio D-31 do subconjunto da 2ª passada — SÓ pontuáveis, estratificado
    por `dificil` (flag observável): ~50 por estrato quando o estrato permite;
    estrato curto entra INTEIRO e o complemento topa o alvo operacional ≈100
    (nunca excede). Seed PRÓPRIA (SEED_RETEST), distinta da seed da ordem —
    determinístico: mesma entrada → mesmo subconjunto.
    """
    pontuaveis = df[~df["nao_pontuavel"].astype(bool)]
    por_estrato = alvo // 2
    escolhidos = []
    for valor in (True, False):
        estrato = pontuaveis[pontuaveis["dificil"] == valor]
        n = min(len(estrato), por_estrato)
        if n:
            escolhidos.append(estrato.sample(n=n, random_state=seed))
    sub = pd.concat(escolhidos) if escolhidos else pontuaveis.iloc[0:0]
    faltam = alvo - len(sub)
    if faltam > 0:
        restantes = pontuaveis.drop(sub.index)
        if len(restantes):
            sub = pd.concat(
                [sub, restantes.sample(n=min(faltam, len(restantes)), random_state=seed)]
            )
    return sub


def fila_retest(manifest: pd.DataFrame, seed: int = SEED_RETEST) -> pd.DataFrame:
    """Fila da 2ª passada (D-30): subconjunto `segunda_passada` RE-embaralhado
    com SEED_RETEST — ordem distinta da 1ª passada. O subconjunto vem do
    manifest, que NÃO tem coluna de classe: nenhum caminho de código desta fila
    pode exibir o rótulo da 1ª passada (impossível estruturalmente).
    """
    sub = manifest[manifest["segunda_passada"].astype(bool)]
    sub = sub.sort_values("mention_id", kind="stable").reset_index(drop=True)
    return sub.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _ler_pools(pools, paths) -> tuple:
    """Lê e valida o mentions parquet de CADA pool (match_id, source) e devolve
    (união, resumo por pool). Regras POR pool (mold do build singular): insumo
    ausente → FileNotFoundError nomeando `termometro-extract`; vazio →
    ValueError — o manifest nunca nasce de insumo furado. A concatenação
    preserva a ordem dos pools (irrelevante: o pipeline reordena canonicamente
    antes do shuffle global)."""
    frames = []
    resumo_pools = []
    for match_id, source in pools:
        mentions_path = Path(paths.data_interim) / f"mentions_{match_id}_{source}.parquet"
        if not mentions_path.exists():
            raise FileNotFoundError(
                f"Mentions parquet não encontrado: {mentions_path} — rode "
                f"`uv run termometro-extract --match {match_id} --source {source}` "
                "antes do build do gold (o manifest NUNCA re-deriva menções — "
                "única linhagem: mentions → gold_manifest, D-24/D-29)"
            )
        df_pool = pd.read_parquet(mentions_path)
        if df_pool.empty:
            raise ValueError(
                f"mentions parquet vazio (0 linhas): {mentions_path} — partida sem "
                "menções; o manifest do gold nunca nasce com 0 linhas"
            )
        frames.append(df_pool)
        resumo_pools.append({
            "match_id": match_id,
            "source": source,
            "total": len(df_pool),
            "nao_pontuaveis": int(df_pool["nao_pontuavel"].astype(bool).sum()),
        })
    return pd.concat(frames, ignore_index=True), resumo_pools


def _montar_manifest(df, seed, paths, slang_path=None) -> dict:
    """Pipeline compartilhado do manifest (pool único OU união D-37): a
    identidade é afirmada SOBRE A ENTRADA INTEIRA antes de gravar qualquer
    arquivo (T-02C-01); ordenação canônica → UM shuffle GLOBAL com `seed` →
    dificil/ordem/lote/segunda_passada; gravação ATÔMICA (tmp .part +
    os.replace, mold cache.py CR-03). Devolve o resumo base {total,
    pontuaveis, nao_pontuaveis, dificil, segunda_passada, seed, parquet}."""
    # Identidade AFIRMADA antes de gravar (mold T-02C-01 — manifest que não
    # fecha não é gravado): 1 linha = 1 menção única (D-24) e o total é a soma
    # exata das duas populações. Na união (D-37) o cheque é GLOBAL — a mesma
    # menção em dois pools (mesmo comment_id×jogador ⇒ mesmo mention_id) viola
    # a identidade exatamente como a duplicata dentro de um pool.
    n_duplicados = int(df["mention_id"].duplicated().sum())
    nao_pont = int(df["nao_pontuavel"].astype(bool).sum())
    pont = len(df) - nao_pont
    if n_duplicados or len(df) != pont + nao_pont:
        raise ValueError(
            f"identidade do gold violada: {len(df)} linhas != {pont} pontuáveis + "
            f"{nao_pont} nao_pontuáveis (mention_id duplicados: {n_duplicados}) — "
            "o manifest nunca nasce com granularidade re-derivada (D-24); "
            "manifest que não fecha não é gravado (T-02C-01)"
        )

    lex = load_slang_lexicon(
        slang_path if slang_path is not None else Path(paths.configs) / "slang.yaml"
    )

    # Ordem às cegas determinística (§6/D-37): entrada canônica da UNIÃO →
    # UM shuffle GLOBAL por seed — nunca shuffle por bloco de pool, que
    # clusterizaria a partida na ordem e revelaria o resultado pela posição.
    df = df.sort_values("mention_id", kind="stable").reset_index(drop=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    # Estratificação D-31 recomputada SOBRE A UNIÃO (flags observáveis —
    # nunca herdada por pool).
    df["dificil"] = marcar_dificeis(df, lex.slang.keys())
    df["ordem"] = range(1, len(df) + 1)
    df["lote"] = (df["ordem"] - 1) // GOLD_LOTE_TAMANHO + 1
    escolhidos = _subconjunto_retest(df)
    df["segunda_passada"] = df["mention_id"].isin(set(escolhidos["mention_id"]))
    df["seed"] = int(seed)

    out = df[list(GOLD_MANIFEST_COLUMNS)]
    out_path = Path(paths.data_gold) / GOLD_MANIFEST_NAME
    tmp = out_path.with_name(out_path.name + ".part")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(tmp)
    os.replace(tmp, out_path)  # atômico: crash nunca deixa manifest parcial
    return {
        "total": len(out),
        "pontuaveis": pont,
        "nao_pontuaveis": nao_pont,
        "dificil": int(out["dificil"].sum()),
        "segunda_passada": int(out["segunda_passada"].sum()),
        "seed": int(seed),
        "parquet": out_path,
    }


def build_gold_manifest(match_id, source, seed, paths, slang_path=None) -> dict:
    """mentions_<match>_<source>.parquet → data/gold/gold_manifest.parquet.

    Pool ÚNICO — desde a D-37 é o override de reprodutibilidade da CLI (o
    default dela é a união `build_gold_manifest_union`). Única linhagem do
    gold (key_link do plano): lê o mentions parquet e o NUNCA re-deriva.
    Fluxo e recusas em `_ler_pools`/`_montar_manifest`.

    Devolve o resumo {match_id, source, total, pontuaveis, nao_pontuaveis,
    dificil, segunda_passada, seed, parquet} — impresso no stdout pelo CLI.
    """
    df, _ = _ler_pools([(match_id, source)], paths)
    base = _montar_manifest(df, seed, paths, slang_path)
    return {"match_id": match_id, "source": source, **base}


def build_gold_manifest_union(pools, seed, paths, slang_path=None) -> dict:
    """UNIÃO dos pools (match_id, source) do held-out → gold_manifest.parquet
    (D-37: ida D-27 + volta inteira, X + instagram).

    Mesma linhagem e mesmas recusas do pool único; a diferença é o ESCOPO: a
    identidade (mention_id único) é afirmada sobre a UNIÃO inteira, a ordem
    às cegas é UM shuffle GLOBAL (nunca bloco por partida) e a estratificação
    D-31 (dificil + segunda_passada 100 = 50/50) é recomputada sobre a união.
    mention_id é content-stable (D-24): re-builds preservam os rótulos humanos
    já gravados por mention_id (store anexa por chave de conteúdo).

    Devolve o resumo {pools: [{match_id, source, total, nao_pontuaveis}...],
    total, pontuaveis, nao_pontuaveis, dificil, segunda_passada, seed,
    parquet} — impresso no stdout pelo CLI com a composição por pool.
    """
    df, resumo_pools = _ler_pools(list(pools), paths)
    base = _montar_manifest(df, seed, paths, slang_path)
    return {"pools": resumo_pools, **base}


# --- 03-05: amostra de auditoria RIGOR-05 (≥150 rótulos silver auditados) ------

# Piso RIGOR-05 (AI-SPEC §6/§7): a auditoria do silver de treino tem >= 150
# rótulos antes do fine-tune. Corpus com MENOS pontuáveis com classe que o
# alvo é RECUSA — a amostra nunca nasce abaixo do piso (borda dos must_haves).
AUDIT_ALVO = 150
# Seed PRÓPRIA da amostra de auditoria (determinismo auditável — mesma seed →
# mesma amostra; gravada na fila e no resumo). Distinta de GOLD_SEED/SEED_RETEST.
AUDIT_SEED = 20260929
# Sinal de risco (a): confidence baixa do anotador (AI-SPEC §7a).
AUDIT_CONF_BAIXA = 0.7

# Colunas da fila de auditoria — o conteúdo da tela: menção (display) + o
# rótulo do LLM auditado (label, confidence, justificativa) + estratos e seed.
AUDIT_FILA_COLUMNS = (
    "mention_id",
    "match_id",
    "source",
    "player_slug",
    "spans",
    "text_original",
    "ambiguous",
    "label_silver",
    "confidence",
    "justificativa",
    "dificil",
    "risco",
    "seed",
    "ordem",
    "lote",
)


def build_audit_sample(
    silver_labels: pd.DataFrame,
    mentions: pd.DataFrame,
    alvo: int = AUDIT_ALVO,
    seed: int = AUDIT_SEED,
    slang_terms=(),
    resultados: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Amostra de auditoria RIGOR-05 (03-05): >= `alvo` rótulos silver do
    TREINO estratificados com over-sampling de sinal.

    Diferença deliberada do sorteio D-31 do gold: AQUI a estratificação PODE
    usar o rótulo silver (a comparação é humano-vs-silver — o κ mede o
    anotador contra o dono; a proibição de sortear por rótulo vale para o
    GOLD, Pitfall 3). O caller entrega SOMENTE a fatia de TREINO do cache —
    qualquer match_id em HELD_OUT_MATCH_IDS é RECUSADO (a auditoria é do
    silver de treino, nunca das fatias do piloto; T-03E-01).

    Contratos:
    - SOMENTE pontuáveis COM classe entram na fila (sem_classe D-21 não tem
      rótulo de LLM para confirmar/corrigir — contado no resumo como fora);
    - cota por classe = alvo // 3, preenchida PRIMEIRO com as linhas de
      sinal de risco (over-sampling: confidence < AUDIT_CONF_BAIXA,
      ambiguous, `dificil` do marcar_dificeis, partida com resultado D) e
      completada com as demais — a proporção de risco na amostra > no corpus
      é afirmável (resumo carrega as duas);
    - classe com n < cota: TODAS as menções da classe entram e o resumo
      registra a cota não atingível com o n real (nunca inflar);
    - piso estrutural: corpus com menos de `alvo` pontuáveis com classe é
      RECUSA (a amostra nunca nasce abaixo do piso RIGOR-05);
    - determinística: canonical sort por mention_id → UM shuffle com `seed`
      → ordem/lote; seed gravada na fila e no resumo.

    Devolve (fila, resumo): fila no schema AUDIT_FILA_COLUMNS (conteúdo da
    tela do modo auditoria); resumo auditável {alvo, total, seed,
    n_por_classe, cotas, cotas_nao_atingidas, prop_risco_corpus,
    prop_risco_amostra, sinais_amostra, fora_da_fila_sem_classe,
    cache_sem_row_de_mentions}.
    """
    from termometro.annotate.kappa import CLASSES  # verdade única das 3 classes

    resultados = {str(k): str(v).upper() for k, v in (resultados or {}).items()}
    matches_fila = set(silver_labels["match_id"].astype(str))
    intersecao = sorted(matches_fila & HELD_OUT_MATCH_IDS)
    if intersecao:
        raise ValueError(
            f"fatia held-out recusada na amostra de auditoria: {intersecao} ∈ "
            f"HELD_OUT_MATCH_IDS {sorted(HELD_OUT_MATCH_IDS)} (D-27/D-37) — a "
            "auditoria RIGOR-05 é do silver de TREINO; o caller deve entregar "
            "somente match_id ∉ HELD_OUT_MATCH_IDS (o piloto do gold já foi "
            "gateado no 03-04)"
        )
    if silver_labels["mention_id"].duplicated().any():
        raise ValueError(
            "mention_id duplicado na fatia do cache — o cache silver é 1 linha "
            "por menção (D-24); amostra de auditoria nunca nasce de join furado"
        )

    # (1) só pontuáveis COM classe (o alvo da auditoria é o rótulo do LLM;
    # sem_classe D-21 foi registrado sem chamada e não tem o que confirmar)
    com = silver_labels[silver_labels["label"].isin(CLASSES)]
    fora_sem_classe = int(len(silver_labels) - len(com))

    # (2) join com mentions (conteúdo da tela) — mention_id é a chave (D-24)
    colunas_mention = [
        c
        for c in ("mention_id", "player_slug", "ambiguous", "spans", "text_original", "text_norm")
        if c in mentions.columns
    ]
    j = com.merge(mentions[colunas_mention], on="mention_id", how="inner")
    perdidas = int(len(com) - len(j))  # cache sem row de mentions: contado

    # (3) sinais de risco (AI-SPEC §7): dificil do marcar_dificeis (slang/kkk/
    # 🤡/hashtag/ambiguous) + confidence baixa + partida com resultado D
    j = j.copy()
    j["dificil"] = marcar_dificeis(j, slang_terms)
    j["risco"] = (
        j["confidence"].fillna(1.0).astype(float) < AUDIT_CONF_BAIXA
    ) | j["dificil"].fillna(False).astype(bool) | j["match_id"].astype(str).map(
        lambda m: resultados.get(m, "") == "D"
    )

    # (4) piso estrutural RIGOR-05
    if len(j) < alvo:
        raise ValueError(
            f"corpus insuficiente para o piso da auditoria: {len(j)} pontuáveis "
            f"com classe < alvo {alvo} (RIGOR-05) — a amostra nunca nasce "
            "abaixo do piso; audite o corpus existente ou amplie o alvo com "
            "decisão registrada do dono"
        )

    # (5) cota por classe preenchida RISCO-PRIMEIRO (over-sampling)
    quota = alvo // 3
    escolhas: list[pd.DataFrame] = []
    cotas: dict = {}
    for classe in CLASSES:
        pool = j[j["label"] == classe].sort_values("mention_id", kind="stable")
        risco_pool = pool[pool["risco"].fillna(False).astype(bool)]
        normal_pool = pool[~pool["risco"].fillna(False).astype(bool)]
        if len(pool) <= quota:
            # classe escassa: TODAS entram; cota registrada como não atingível
            pegos = pool
            cotas[classe] = {
                "cota": quota,
                "real": int(len(pool)),
                "atingida": len(pool) >= quota,
            }
        else:
            n_risco = min(len(risco_pool), quota)
            pegos_risco = (
                risco_pool.sample(n=n_risco, random_state=seed)
                if n_risco
                else risco_pool.iloc[0:0]
            )
            faltam = quota - len(pegos_risco)
            pegos_normal = (
                normal_pool.sample(n=faltam, random_state=seed)
                if faltam > 0 and len(normal_pool)
                else normal_pool.iloc[0:0]
            )
            pegos = pd.concat([pegos_risco, pegos_normal])
            cotas[classe] = {
                "cota": quota,
                "real": int(len(pegos)),
                "atingida": len(pegos) >= quota,
            }
        escolhas.append(pegos)
    fila = pd.concat(escolhas)

    # (6) top-up determinístico se classes escassas deixaram abaixo do alvo
    faltam_total = alvo - len(fila)
    if faltam_total > 0:
        restantes = j.drop(fila.index).sort_values("mention_id", kind="stable")
        extra = restantes.sample(
            n=min(faltam_total, len(restantes)), random_state=seed
        )
        fila = pd.concat([fila, extra])

    # (7) ordem às cegas determinística + lote + seed gravada
    fila = (
        fila.sort_values("mention_id", kind="stable")
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    fila["ordem"] = range(1, len(fila) + 1)
    fila["lote"] = (fila["ordem"] - 1) // GOLD_LOTE_TAMANHO + 1
    fila["seed"] = int(seed)
    fila = fila.rename(columns={"label": "label_silver"})
    fila = fila[list(AUDIT_FILA_COLUMNS)]

    def _prop(serie) -> float:
        serie = serie.fillna(False).astype(bool)
        return float(serie.mean()) if len(serie) else 0.0

    resumo = {
        "alvo": int(alvo),
        "total": int(len(fila)),
        "seed": int(seed),
        "n_por_classe": {
            c: int((fila["label_silver"] == c).sum()) for c in CLASSES
        },
        "cotas": cotas,
        "cotas_nao_atingidas": [c for c, v in cotas.items() if not v["atingida"]],
        "prop_risco_corpus": _prop(j["risco"]),
        "prop_risco_amostra": _prop(fila["risco"]),
        "sinais_amostra": {
            "confidence_baixa": int(
                (
                    fila["confidence"].fillna(1.0).astype(float) < AUDIT_CONF_BAIXA
                ).sum()
            ),
            "ambiguous": int(fila["ambiguous"].fillna(False).astype(bool).sum()),
            "dificil": int(fila["dificil"].fillna(False).astype(bool).sum()),
            "resultado_d": int(
                fila["match_id"]
                .astype(str)
                .map(lambda m: resultados.get(m, "") == "D")
                .sum()
            ),
        },
        "fora_da_fila_sem_classe": fora_sem_classe,
        "cache_sem_row_de_mentions": perdidas,
    }
    return fila, resumo


# --- emenda de protocolo 2026-11-04: estabilidade temporal do gold ---------------
#
# Quick task do dono ("melhorar o fine-tuning"): re-leitura ÀS CEGAS de ~170
# menções do gold ~6 semanas depois da passada 1 (gravada 2026-09-21→23) —
# estende a D-30/McHugh (κ intra-rater) da 2ª passada (100 menções, 2026-09-29)
# para uma fatia estratificada do gold inteiro. As divergências são adjudicadas
# DEPOIS pela dona → diretrizes v2 + gold v2 (nunca regra escondida, §6).

# Alvo da fila de estabilidade (emenda 2026-11-04): ~170 menções — neutro
# integral (~101) + fill de ~69 em metades positivo/negativo.
ESTABILIDADE_ALVO = 170
# Seed PRÓPRIA da estabilidade (mold GOLD_SEED/SEED_RETEST — distinta das
# demais por construção; gravada na fila e registrada na emenda).
SEED_ESTABILIDADE = 20261111

# Schema pinado da fila: o gold_set MENOS a coluna `label` (cegueira
# ESTRUTURAL — mold fila_retest: impossível exibir o rótulo da passada 1)
# + ordem/lote/seed do protocolo §6.
ESTABILIDADE_FILA_COLUMNS = (
    "mention_id",
    "comment_id",
    "match_id",
    "source",
    "player_slug",
    "ambiguous",
    "nao_pontuavel",
    "dificil",
    "spans",
    "text_original",
    "ordem",
    "lote",
    "seed",
)


def fila_estabilidade(
    gold_set: pd.DataFrame,
    seed: int = SEED_ESTABILIDADE,
    alvo: int = ESTABILIDADE_ALVO,
) -> pd.DataFrame:
    """Fila de ESTABILIDADE temporal do gold (emenda de protocolo 2026-11-04):
    re-leitura ÀS CEGAS de ~`alvo` menções do gold_set.parquet.

    Composição (determinística, seed gravada):
    - NEUTRO INTEGRAL: TODAS as linhas com label == "neutro" (~101 no corpus
      real) — a classe cuja estabilidade é a dúvida central do κ intra-rater;
    - FILL em METADES positivo/negativo até completar `alvo` (fill ímpar:
      o resto fecha na metade negativo — a fila fecha EXATA no alvo quando
      os pools permitem): dentro de cada
      metade as AMBÍGUAS (D-20) entram PRIMEIRO — seed-sorteio da pool
      ambígua; pool ambígua curta entra INTEIRA (mold _subconjunto_retest) e
      o complemento da cota vem seed-sorteado das não-ambíguas (casos difíceis
      §7 são onde a instabilidade mora);
    - sem_classe (D-21) NUNCA entra — não tem classe cuja estabilidade medir;
    - a coluna `label` é DROPADA da fila (cegueira ESTRUTURAL, mold
      fila_retest): exibir o rótulo da passada 1 é impossível por construção.
      A adjudicação das divergências é posterior (dona → diretrizes v2 +
      gold v2), cruzando esta fila com gold_set.parquet + as anotações da
      passada 3 (store.PASSADA_ESTABILIDADE).

    Recusas (mold T-02C-01 — fila que não fecha não sai): gold_set sem a
    coluna `label`; mention_id duplicado (D-24: 1 linha por menção).

    Ordem às cegas §6: canonical sort por mention_id → UM shuffle com `seed`
    → colunas ordem/lote/seed. Mesma seed → mesma fila byte a byte.
    """
    if "label" not in gold_set.columns:
        raise ValueError(
            "gold_set sem a coluna 'label' — a fila de estabilidade estratifica "
            "por rótulo julgado (neutro integral + metades); passe o "
            "gold_set.parquet (termometro-gold finalize), não o manifest"
        )
    n_duplicados = int(gold_set["mention_id"].duplicated().sum())
    if n_duplicados:
        raise ValueError(
            f"mention_id duplicado no gold_set ({n_duplicados}) — 1 linha por "
            "menção julgada (D-24/D-28); fila de estabilidade nunca nasce de "
            "insumo com granularidade re-derivada"
        )

    neutro = gold_set[gold_set["label"] == "neutro"]
    ambiguous = (
        gold_set["ambiguous"].fillna(False).astype(bool)
        if "ambiguous" in gold_set.columns
        else pd.Series(False, index=gold_set.index)
    )
    restantes = gold_set[gold_set["label"].isin(("positivo", "negativo"))]

    faltam = max(alvo - len(neutro), 0)
    # cotas das metades: piso para positivo, resto (fill ímpar) para negativo
    # — a fila fecha EXATA no alvo quando os pools permitem (nunca 169/170).
    cotas_metades = {
        "positivo": faltam // 2,
        "negativo": faltam - faltam // 2,
    }
    escolhidos = [neutro]
    for classe in ("positivo", "negativo"):
        pool = restantes[restantes["label"] == classe]
        pool_amb = pool[ambiguous.reindex(pool.index).fillna(False)]
        pegos_amb = pool_amb.sample(
            n=min(len(pool_amb), cotas_metades[classe]), random_state=seed
        )
        resto_pool = pool.drop(pegos_amb.index)
        falta_classe = cotas_metades[classe] - len(pegos_amb)
        pegos_diretos = resto_pool.sample(
            n=min(max(falta_classe, 0), len(resto_pool)), random_state=seed
        )
        escolhidos.append(pd.concat([pegos_amb, pegos_diretos]))

    sub = pd.concat(escolhidos)
    # Identidade AFIRMADA antes de expor a fila (mold T-02C-01): neutro
    # integral presente e subconjunto estrito do gold_set.
    if not set(neutro["mention_id"]).issubset(set(sub["mention_id"])):
        raise ValueError("identidade da fila de estabilidade violada: neutro incompleto")
    if not set(sub["mention_id"]).issubset(set(gold_set["mention_id"])):
        raise ValueError("identidade da fila de estabilidade violada: linha fora do gold_set")

    # Ordem às cegas §6 (mold _montar_manifest): canônica → UM shuffle da seed
    sub = (
        sub.sort_values("mention_id", kind="stable")
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    sub["ordem"] = range(1, len(sub) + 1)
    sub["lote"] = (sub["ordem"] - 1) // GOLD_LOTE_TAMANHO + 1
    sub["seed"] = int(seed)
    fila = sub.drop(columns=["label"])  # cegueira ESTRUTURAL (Pitfall 3)
    return fila[list(ESTABILIDADE_FILA_COLUMNS)]


# --- emenda de protocolo 2026-11-04: hard positives do treino --------------------
#
# Propósito B da emenda (quick task do dono "melhorar o fine-tuning"):
# auditoria COM o rótulo v4 visível dos POSITIVOS que caem em comentários
# misto-negativos — é o contexto negativo do irmão de comentário que mais
# contaminaria o fine-tune por contágio (a diretriz v1 manda julgar cada
# menção INDEPENDENTEMENTE; onde a v4 sustenta isso sob contexto negativo é
# exatamente o sinal que o treino precisa ter confirmado ou corrigido).

# Seed PRÓPRIA da ORDEM da fila (a filiação é a regra MEDIDA — sem sorteio;
# o shuffle é o §6: nunca clusterizar comentário irmão por posição).
SEED_HARDPOS = 20261112

# Schema pinado da fila: identidade + conteúdo da tela + o rótulo v4 auditado
# (label_silver/confidence/justificativa — a ancoragem NUNCA é cega, mold
# AUDIT_FILA_COLUMNS) + ordem/lote/seed do protocolo §6.
HARDPOS_FILA_COLUMNS = (
    "mention_id",
    "match_id",
    "source",
    "comment_id",
    "player_slug",
    "ambiguous",
    "spans",
    "text_original",
    "label_silver",
    "confidence",
    "justificativa",
    "ordem",
    "lote",
    "seed",
)


def fila_hard_positivos(
    silver_labels: pd.DataFrame,
    mentions: pd.DataFrame,
    seed: int = SEED_HARDPOS,
) -> tuple[pd.DataFrame, dict]:
    """Fila de HARD POSITIVES (emenda de protocolo 2026-11-04): os POSITIVOS
    da v4 que caem em comentários MISTO-NEGATIVOS — regra MEDIDA, reproduzida
    exatamente (nada aproximado, nada sorteado):

    1. silver_labels é a fatia de TREINO — qualquer match_id em
       HELD_OUT_MATCH_IDS (união D-37) é RECUSADO loudly (mold
       build_audit_sample/T-03E-01: a auditoria é do treino; o piloto do gold
       é o juiz cego — o cache único por corpora traz a fatia do piloto e o
       CALLER filtra, como _fila_auditoria);
    2. só rótulos COM classe (sem_classe D-21 não define misto — contado no
       resumo como fora);
    3. join com mentions por mention_id (chave D-24) → comment_id; cache sem
       row de mentions é contado no resumo (nunca silencioso);
    4. group by comment_id: comentários com ≥2 classes distintas = MISTOS;
       mistos contendo ≥1 negativo = MISTO-NEGATIVOS;
    5. a FILA = os rótulos POSITIVOS desses comentários (no corpus real:
       ~137 menções em ~120 comentários — o resumo carrega os números; o
       caller confere contra o esperado da emenda);
    6. ordem às cegas §6: canonical sort → UM shuffle com `seed` (o shuffle
       evita clusterizar menções irmãs do mesmo comentário na posição — a
       fila é single-mention e o comentário inteiro NUNCA aparece de uma vez)
       → colunas ordem/lote/seed.

    Devolve (fila no schema HARDPOS_FILA_COLUMNS, resumo auditável {total,
    n_comentarios_fila, n_comentarios_mistos, n_misto_negativos, seed,
    fora_da_fila_sem_classe, cache_sem_row_de_mentions}).
    """
    from termometro.annotate.kappa import CLASSES  # verdade única das 3 classes

    matches_fila = set(silver_labels["match_id"].astype(str))
    intersecao = sorted(matches_fila & HELD_OUT_MATCH_IDS)
    if intersecao:
        raise ValueError(
            f"fatia held-out recusada na fila de hard positives: {intersecao} "
            f"∈ HELD_OUT_MATCH_IDS {sorted(HELD_OUT_MATCH_IDS)} (D-27/D-37) — "
            "a auditoria é do silver de TREINO; o caller deve entregar somente "
            "match_id ∉ HELD_OUT_MATCH_IDS (mold build_audit_sample: o cache "
            "único traz a fatia do piloto e o caller filtra)"
        )
    if silver_labels["mention_id"].duplicated().any():
        raise ValueError(
            "mention_id duplicado na fatia do cache — o cache silver é 1 linha "
            "por menção (D-24); fila de hard positives nunca nasce de join furado"
        )

    # (2) só rótulos COM classe
    com = silver_labels[silver_labels["label"].isin(CLASSES)]
    fora_sem_classe = int(len(silver_labels) - len(com))

    # (3) join com mentions — o comentário é a chave da regra (irmãos de
    # comentário definem misto); conteúdo da tela vem daqui
    colunas_mention = [
        c
        for c in (
            "mention_id",
            "comment_id",
            "player_slug",
            "ambiguous",
            "spans",
            "text_original",
        )
        if c in mentions.columns
    ]
    j = com.merge(mentions[colunas_mention], on="mention_id", how="inner")
    perdidas = int(len(com) - len(j))

    # (4) regra MEDIDA: mistos (≥2 classes distintas) × misto-negativos
    n_classes = j.groupby("comment_id")["label"].nunique()
    mistos = set(n_classes[n_classes >= 2].index)
    tem_negativo = set(
        j[j["comment_id"].isin(mistos) & (j["label"] == "negativo")]["comment_id"]
    )

    # (5) a fila = os POSITIVOS dos comentários misto-negativos
    fila = j[
        j["comment_id"].isin(tem_negativo) & (j["label"] == "positivo")
    ].copy()
    fila = fila.rename(columns={"label": "label_silver"})

    # (6) ordem às cegas determinística + lote + seed gravada (§6)
    fila = (
        fila.sort_values("mention_id", kind="stable")
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    fila["ordem"] = range(1, len(fila) + 1)
    fila["lote"] = (fila["ordem"] - 1) // GOLD_LOTE_TAMANHO + 1
    fila["seed"] = int(seed)
    fila = fila[list(HARDPOS_FILA_COLUMNS)]

    resumo = {
        "total": int(len(fila)),
        "n_comentarios_fila": int(fila["comment_id"].nunique()),
        "n_comentarios_mistos": len(mistos),
        "n_misto_negativos": len(tem_negativo),
        "n_por_classe": {"positivo": int(len(fila))},
        "seed": int(seed),
        "fora_da_fila_sem_classe": fora_sem_classe,
        "cache_sem_row_de_mentions": perdidas,
    }
    return fila, resumo
