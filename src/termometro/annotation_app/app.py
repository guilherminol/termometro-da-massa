"""Mini-app Streamlit de anotação humana (D-32) — o protocolo D-27 vira CÓDIGO.

As superfícies humanas da fase (D-32): modo `gold` (manifest completo na
ordem às cegas, passada 1), modo `2a_passada` (subconjunto D-31 re-embaralhado
com SEED_RETEST, passada 2 — o rótulo da 1ª passada NUNCA é exibido; a fila
vem do manifest, que não tem coluna de classe: impossível por construção),
modo `estabilidade` (emenda de protocolo 2026-11-04): re-leitura ÀS CEGAS de
~170 menções do gold ~6 semanas depois da passada 1 (passada 3 — neutro
integral + metades positivo/negativo com ambíguas primeiro; label dropada da
fila pela sampling: cegueira estrutural; divergências adjudicadas DEPOIS →
diretrizes v2 + gold v2), modo `auditoria` (RIGOR-05, 03-05): a fila é a
amostra estratificada do silver de TREINO (build_audit_sample — >=150, seed
gravada) e a tela mostra o RÓTULO DO LLM (label + confidence + justificativa)
para o dono CONFIRMAR ou CORRIGIR — gravado NO CLIQUE em silver_audit.parquet
(AUDIT_COLUMNS) — e modo `auditoria_hardpos` (emenda de protocolo 2026-11-04):
a MESMA tela de auditoria com a fila MEDIDA de hard positives
(fila_hard_positivos — positivos da v4 em comentários misto-negativos,
mitigação do contágio de contexto negativo no fine-tune) e store próprio
(silver_audit_hardpos.parquet).

Durabilidade em ARQUIVO (RESEARCH Pattern 4 / Pitfall 1): todo rótulo grava em
Parquet NO CLIQUE via store.append_annotation/append_audit e a retomada lê o
arquivo (resume_set/resume_audit) — `st.session_state` guarda SOMENTE estado
de tela (lote visto), inicializado por membership-check. Nenhuma chamada de
LLM neste app (o anotador silver é CLI — AI-SPEC §4b async-first: este app é
anotação HUMANA).

A lógica de navegação é PURA e testável sem streamlit: `proxima_pendente`,
`lote_de`, `marcar_spans` e `_fila_auditoria` não tocam st.*; o corpo do app
(`render_app`) só roda sob `streamlit run` — `main()` é o entry point que
lança o runtime.
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
# 🤡/acentos atravessam a tela e o anotacao-log.jsonl (Pitfall 7).
os.environ.setdefault("PYTHONUTF8", "1")

import sys  # noqa: E402  (após o setdefault de PYTHONUTF8)
from pathlib import Path  # noqa: E402

from termometro.annotation_app.sampling import (  # noqa: E402
    GOLD_LOTE_TAMANHO,
    GOLD_MANIFEST_NAME,
    GOLD_SEED,
    HELD_OUT_MATCH_IDS,
    SEED_ESTABILIDADE,
    SEED_HARDPOS,
    SEED_RETEST,
    build_audit_sample,
    fila_estabilidade,
    fila_hard_positivos,
    fila_retest,
)
from termometro.annotation_app.store import (  # noqa: E402
    ANOTACAO_LOG_NAME,
    ESTABILIDADE_ANNOTATIONS_NAME,
    GOLD_ANNOTATIONS_NAME,
    LABEL_DOMAIN,
    PASSADA_ESTABILIDADE,
    SILVER_AUDIT_HARDPOS_NAME,
    append_annotation,
    append_audit,
    log_duvida,
    resume_audit,
    resume_set,
)
from termometro.config import get_paths  # noqa: E402

# --- lógica PURA (nenhuma chamada st.* — testável sem streamlit) ---------------


def marcar_spans(texto: str, spans) -> str:
    """text_original com os spans destacados entre «» (D-25 — o anotador vê
    exatamente o trecho que gerou a menção). Aplica da DIREITA para a
    ESQUERDA para preservar os offsets dos spans anteriores."""
    out = str(texto or "")
    if spans is None:
        return out
    for start, end in sorted(spans, key=lambda s: int(s[0]), reverse=True):
        start, end = int(start), int(end)
        out = out[:start] + "«" + out[start:end] + "»" + out[end:]
    return out


def proxima_pendente(fila: list, anotados: set) -> dict | None:
    """Primeira menção da fila (já na ordem às cegas da passada) cujo
    mention_id NÃO está no conjunto anotado — None quando a passada completa.
    O conjunto vem do ARQUIVO (store.resume_set), nunca da sessão."""
    for row in fila:
        if row.get("mention_id") not in anotados:
            return row
    return None


def lote_de(ordem: int, tamanho: int = GOLD_LOTE_TAMANHO) -> int:
    """Lote (1-based) de uma posição 1-based — quebra a cada `tamanho` (§6:
    lotes de ~50 com pausa; fadiga vira ruído de rótulo)."""
    return (int(ordem) - 1) // int(tamanho) + 1


def _carregar_manifest(paths):
    caminho = Path(paths.data_gold) / GOLD_MANIFEST_NAME
    if not caminho.exists():
        raise FileNotFoundError(
            f"Manifest do gold não encontrado: {caminho} — rode "
            "`uv run termometro-gold build` antes de abrir o app"
        )
    return pd_reader(caminho)


def _carregar_gold_set(paths):
    """gold_set.parquet (artefato FINAL do 03-06 — o join manifest × passada 1)
    para o modo estabilidade. Ausente → FileNotFoundError nomeando o comando
    que o produz (mold _carregar_manifest). O nome vem da constante ÚNICA do
    cli.py — nunca lista paralela de nomes de artefato."""
    from termometro.cli import GOLD_SET_NAME

    caminho = Path(paths.data_gold) / GOLD_SET_NAME
    if not caminho.exists():
        raise FileNotFoundError(
            f"gold_set não encontrado: {caminho} — rode "
            "`uv run termometro-gold finalize` antes do modo estabilidade "
            "(a fila estratifica pelo rótulo julgado da passada 1, que só "
            "existe no gold_set)"
        )
    return pd_reader(caminho)


def pd_reader(caminho):
    """Leitura de Parquet localizada aqui para manter os testes do módulo sem
    pandas no caminho da lógica pura (import preguiçoso do pandas)."""
    import pandas as pd

    return pd.read_parquet(caminho)


def _spans_py(spans) -> list:
    """spans do Parquet chegam como ndarray no round-trip pandas/pyarrow — a
    lógica pura (`marcar_spans`) e a exibição precisam de lista nativa de pares
    int (mesma mina do tracer 03-01; T-03B-05)."""
    if spans is None:
        return []
    return [[int(s), int(e)] for s, e in spans]


def _fila_do_modo(modo: str, manifest):
    """(fila_records, passada, seed_ordem) por modo:
    - gold: manifest COMPLETO na ordem às cegas (ordem 1..N), passada 1;
    - 2a_passada: subconjunto RE-embaralhado com SEED_RETEST (D-30), passada 2.
    Nenhum dos caminhos expõe rótulo de passada anterior — o manifest não tem
    coluna de classe (impossível estruturalmente, não por disciplina)."""
    if modo == "2a_passada":
        fila = fila_retest(manifest)
        records = fila.to_dict("records")
        passada, seed = 2, SEED_RETEST
    else:
        records = manifest.sort_values("ordem", kind="stable").to_dict("records")
        passada, seed = 1, GOLD_SEED
    for row in records:
        row["spans"] = _spans_py(row.get("spans"))
    return records, passada, seed


def _fila_estabilidade(gold_set) -> list:
    """Fila do modo estabilidade (emenda de protocolo 2026-11-04) — PURA
    (sem st.*, testável). gold_set.parquet → fila_estabilidade (seed
    SEED_ESTABILIDADE do módulo; label dropada pela sampling — cegueira
    ESTRUTURAL, mold fila_retest). Records com spans normalizadas."""
    fila = fila_estabilidade(gold_set, seed=SEED_ESTABILIDADE)
    records = fila.to_dict("records")
    for row in records:
        row["spans"] = _spans_py(row.get("spans"))
    return records


def _sinais_do_repo(paths) -> tuple[tuple, dict]:
    """(slang_terms, resultados) para o over-sampling de sinal, com fallback
    HONESTO: config de apoio ausente/quebrada → sinal off (a auditoria nunca
    quebra por um yaml de apoio; o resumo registra o que conseguiu usar)."""
    from termometro.aliases import load_slang_lexicon
    from termometro.config import load_matches

    try:
        lex = load_slang_lexicon(Path(paths.configs) / "slang.yaml")
        slang_terms = tuple(lex.slang.keys())
    except Exception:
        slang_terms = ()
    try:
        matches = load_matches(Path(paths.configs) / "matches.yaml").matches
        resultados = {
            str(m.match_id): str(getattr(m, "result", "") or "") for m in matches
        }
    except Exception:
        resultados = {}
    return slang_terms, resultados


def _fila_auditoria(paths) -> tuple[list, dict]:
    """Fila do modo auditoria (RIGOR-05) — PURA (sem st.*, testável).

    A fila é a amostra determinística (build_audit_sample, seed gravada)
    sobre a fatia de TREINO do cache silver (match_id ∉ HELD_OUT_MATCH_IDS —
    o piloto do gold D-37 já foi gateado; a auditoria é do treino, nunca das
    fatias do piloto) cruzada com os mentions parquets dos pares de treino
    (descobertos por `pares_treino` — mesma exclusão estrutural do --all).
    Cada record carrega o conteúdo da tela: comentário + spans + o rótulo do
    LLM (label_silver, confidence, justificativa) + estratos (dificil/risco).
    Devolve (records, resumo do sampling) — o resumo alimenta o cabeçalho da
    tela (n por classe, proporções de risco, cotas não atingíveis).
    """
    from termometro.annotate.silver import pares_treino, silver_cache_path

    import pandas as pd  # lazy — o módulo não carrega pandas no topo (mold pd_reader)

    cache_path = silver_cache_path(paths)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Cache silver não encontrado: {cache_path} — rode "
            "`uv run termometro-silver --all` (treino em escala) antes do modo "
            "auditoria (RIGOR-05 audita o silver de treino)"
        )
    cache = pd_reader(cache_path)
    treino = cache[~cache["match_id"].astype(str).isin(HELD_OUT_MATCH_IDS)]
    if treino.empty:
        raise FileNotFoundError(
            "cache silver sem fatia de TREINO (só held-out do piloto) — rode "
            "`uv run termometro-silver --all` antes do modo auditoria "
            "(RIGOR-05 audita o treino, nunca o piloto do gold)"
        )
    pares = pares_treino(paths)
    if not pares:
        raise FileNotFoundError(
            f"nenhum mentions_*.parquet de treino em {paths.data_interim} — "
            "rode `uv run termometro-extract --all` antes do modo auditoria"
        )
    frames = []
    for match_id, source in pares:
        frames.append(
            pd_reader(Path(paths.data_interim) / f"mentions_{match_id}_{source}.parquet")
        )
    mentions = pd.concat(frames, ignore_index=True)
    slang_terms, resultados = _sinais_do_repo(paths)
    fila, resumo = build_audit_sample(
        treino, mentions, slang_terms=slang_terms, resultados=resultados
    )
    records = fila.to_dict("records")
    for row in records:
        row["spans"] = _spans_py(row.get("spans"))
    return records, resumo


def _fila_hardpos(paths) -> tuple[list, dict]:
    """Fila do modo auditoria_hardpos (emenda 2026-11-04) — PURA (sem st.*).

    Mold _fila_auditoria: o cache silver ÚNICO por corpora traz a fatia do
    piloto (held-out) junto — o caller filtra para TREINO (match_id ∉
    HELD_OUT_MATCH_IDS) antes de fila_hard_positivos, que RECUSA held-out
    loudly se algo escapar (defesa em profundidade, T-03E-01). O join com os
    mentions parquets de TREINO (pares_treino — descobertos no disco) dá o
    comment_id da regra misto-negativo e o conteúdo da tela. Devolve
    (records com spans normalizadas, resumo da regra medida)."""
    from termometro.annotate.silver import pares_treino, silver_cache_path

    import pandas as pd  # lazy — o módulo não carrega pandas no topo (mold pd_reader)

    cache_path = silver_cache_path(paths)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Cache silver não encontrado: {cache_path} — rode "
            "`uv run termometro-silver --all` (treino em escala) antes do modo "
            "auditoria_hardpos (a regra misto-negativo precisa dos rótulos v4 "
            "do treino)"
        )
    cache = pd_reader(cache_path)
    treino = cache[~cache["match_id"].astype(str).isin(HELD_OUT_MATCH_IDS)]
    if treino.empty:
        raise FileNotFoundError(
            "cache silver sem fatia de TREINO (só held-out do piloto) — rode "
            "`uv run termometro-silver --all` antes do modo auditoria_hardpos "
            "(a regra mede o treino, nunca o piloto do gold)"
        )
    pares = pares_treino(paths)
    if not pares:
        raise FileNotFoundError(
            f"nenhum mentions_*.parquet de treino em {paths.data_interim} — "
            "rode `uv run termometro-extract --all` antes do modo "
            "auditoria_hardpos"
        )
    frames = []
    for match_id, source in pares:
        frames.append(
            pd_reader(Path(paths.data_interim) / f"mentions_{match_id}_{source}.parquet")
        )
    mentions = pd.concat(frames, ignore_index=True)
    fila, resumo = fila_hard_positivos(treino, mentions)
    records = fila.to_dict("records")
    for row in records:
        row["spans"] = _spans_py(row.get("spans"))
    return records, resumo


# --- corpo do app (só roda sob `streamlit run`) ---------------------------------


def render_app() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="Termômetro da Massa — anotação gold", layout="centered"
    )
    paths = get_paths()

    modo = st.sidebar.radio(
        "Modo de anotação",
        ("gold", "2a_passada", "estabilidade", "auditoria", "gate_d35", "auditoria_hardpos"),
        index=0,
        help=(
            "gold: manifest completo na ordem às cegas (passada 1). "
            "2a_passada: subconjunto D-31 re-embaralhado com seed própria "
            "(passada 2 — D-30: ≥7 dias depois; o rótulo da 1ª NUNCA é exibido). "
            "estabilidade (emenda 2026-11-04): re-leitura ÀS CEGAS de ~170 "
            "menções do gold ~6 semanas depois (passada 3 — neutro integral + "
            "metades com ambíguas primeiro; o rótulo da passada 1 NUNCA é "
            "exibido; divergências adjudicadas depois → diretrizes v2 + gold v2). "
            "auditoria (RIGOR-05, 03-05): amostra estratificada do silver de "
            "TREINO com o rótulo do LLM visível — CONFIRMAR ou CORRIGIR. "
            "gate_d35 (2026-11-03): a MESMA tela de auditoria, mas a fila é "
            "só do pool NOVO (annotate.gate.D35_GATE_MATCH_IDS) e o store é "
            "separado (silver_audit_gate_d35.parquet) — fecha a reabertura "
            "D-35 (v5 role-aware vs v4 congelado) antes da rotulação das "
            "menções novas. "
            "auditoria_hardpos (emenda 2026-11-04): a MESMA tela de auditoria "
            "com a fila MEDIDA de hard positives (positivos da v4 em "
            "comentários misto-negativos — contágio de contexto negativo) e "
            "store próprio (silver_audit_hardpos.parquet)."
        ),
    )
    if modo == "auditoria":
        _render_auditoria(st, paths)
        return
    if modo == "gate_d35":
        _render_auditoria(st, paths, gate=True)
        return
    if modo == "auditoria_hardpos":
        _render_auditoria(st, paths, hardpos=True)
        return

    if modo == "estabilidade":
        st.title("Estabilidade do gold — 2ª leitura às cegas (passada 3)")
        st.caption(
            "Emenda de protocolo 2026-11-04: re-leitura ÀS CEGAS ~6 semanas "
            "depois da passada 1 (2026-09-21→23) — você vê SOMENTE o comentário "
            "com os spans destacados, e o rótulo que você deu na passada 1 "
            "NUNCA é exibido. Julgue como se fosse a primeira vez "
            "(diretrizes-v1.md); as divergências são adjudicadas DEPOIS na "
            "construção do gold v2."
        )
        try:
            gold_set = _carregar_gold_set(paths)
        except FileNotFoundError as e:
            st.error(str(e))
            st.stop()
        fila = _fila_estabilidade(gold_set)
        passada, seed_ordem = PASSADA_ESTABILIDADE, SEED_ESTABILIDADE
        parquet = Path(paths.data_gold) / ESTABILIDADE_ANNOTATIONS_NAME
    else:
        st.title("Anotação do gold set — RIGOR-02")
        st.caption(
            "Às cegas (protocolo-gold.md §6): você vê SOMENTE o comentário com os "
            "spans destacados. Sem autor, sem nota de jogo, sem rótulo de modelo."
        )
        try:
            manifest = _carregar_manifest(paths)
        except FileNotFoundError as e:
            st.error(str(e))
            st.stop()
        fila, passada, seed_ordem = _fila_do_modo(modo, manifest)
        parquet = Path(paths.data_gold) / GOLD_ANNOTATIONS_NAME

    log_path = Path(paths.data_gold) / ANOTACAO_LOG_NAME
    anotados = resume_set(passada, parquet)  # retomada lê do ARQUIVO
    total = len(fila)
    st.sidebar.metric(
        "Anotadas nesta passada", f"{min(len(anotados), total)}/{total}"
    )

    pendente = proxima_pendente(fila, anotados)
    if pendente is None:
        if modo == "estabilidade":
            st.success(
                f"Estabilidade completa — {total} menções re-lidas às cegas "
                f"({parquet.name}). A adjudicação das divergências (diretrizes "
                "v2 + gold v2) é feita depois pela dona."
            )
        else:
            st.success(
                f"Passada {passada} completa — {total} menções anotadas "
                f"({parquet.name}). Pode fechar a aba."
            )
        st.stop()

    # st.session_state guarda SOMENTE estado de tela, init por membership-check
    # (Pitfall 1: rótulos vivem no Parquet — a sessão nunca é fonte de verdade).
    lote_atual = lote_de(pendente["ordem"])
    if "lote_visto" not in st.session_state:
        st.session_state["lote_visto"] = lote_atual
    if st.session_state["lote_visto"] != lote_atual:
        st.info(
            f"Fim do lote {lote_atual - 1} — pausa de protocolo (§6): respire "
            f"antes de iniciar o lote {lote_atual} (blocos de ~{GOLD_LOTE_TAMANHO})."
        )
        if st.button(f"Continuar para o lote {lote_atual}"):
            st.session_state["lote_visto"] = lote_atual
            st.rerun()
        st.stop()

    st.subheader(
        f"Menção {pendente['ordem']}/{total} · lote {lote_atual} de {lote_de(total)}"
    )
    st.markdown(f"**Jogador da menção:** `{pendente['player_slug']}`")
    if pendente.get("ambiguous"):
        st.warning(
            "Apelido ambíguo (D-20) — julgue o CONTEXTO deste comentário; "
            "a flag alerta, não decide. Se o referente NÃO for o jogador "
            "exibido (ex.: \"o treinador\" é o do ADVERSÁRIO — D-36/B), "
            "registre sem_classe abaixo."
        )
    if pendente.get("nao_pontuavel"):
        st.warning(
            "Bloco nao_pontuável (D-21): a menção é REGISTRADA com sem_classe "
            "— julgue a citação, sem polaridade; nunca pontua."
        )
    st.markdown(
        "> "
        + marcar_spans(pendente.get("text_original") or "", pendente.get("spans"))
    )

    nota = st.text_input(
        "Dúvida? Descreva o caso em nota livre (alimenta o log de anotação e "
        "as diretrizes v2 — dúvida recorrente nunca vira regra escondida) e "
        "depois siga com a classe que parecer correta (diretrizes-v1.md).",
        key="nota_duvida",
    )
    if st.button("Registrar dúvida no log"):
        log_duvida(
            {"mention_id": pendente["mention_id"], "passada": passada, "nota": nota},
            log_path,
        )
        st.success("Dúvida registrada em anotacao-log.jsonl — agora escolha a classe.")

    if pendente.get("nao_pontuavel"):
        if st.button("Marcar sem_classe (nao_pontuável — D-21)", type="primary"):
            _gravar_rotulo(st, pendente, passada, "sem_classe", nota, seed_ordem, parquet)
    else:
        colunas = st.columns(3)
        for coluna, classe in zip(colunas, ("positivo", "neutro", "negativo")):
            if coluna.button(classe, type="primary"):
                _gravar_rotulo(st, pendente, passada, classe, nota, seed_ordem, parquet)
        # D-36/B: linha ambígua cujo contexto revela referente ALHEIO (ex.:
        # "o treinador" é o do adversário) — sem_classe como escape honesto.
        if pendente.get("ambiguous"):
            if st.button("Marcar sem_classe (referente não é este perfil — D-20/D-36)"):
                _gravar_rotulo(st, pendente, passada, "sem_classe", nota, seed_ordem, parquet)


def _render_auditoria(st, paths, gate: bool = False, hardpos: bool = False) -> None:
    """Modo auditoria (RIGOR-05, 03-05) e variantes gate_d35 (2026-11-03) e
    auditoria_hardpos (emenda 2026-11-04): a tela mostra o rótulo do LLM
    (label + confidence + justificativa — a ancoragem NUNCA é cega: o auditor
    tem os elementos para discordar) e grava CONFIRMAR/CORRIGIR no clique
    (store.append_audit — primeiro vence, atômico). Retomada por arquivo;
    pausa por lote (§6). Nenhum caminho toca o piloto do gold (fila só de
    treino — HELD_OUT_MATCH_IDS).

    gate=True: a MESMA mecânica com fila só do pool novo
    (annotate.gate.gate_fila — D35_GATE_MATCH_IDS) e store próprio
    (silver_audit_gate_d35.parquet) — a auditoria RIGOR-05 fechada nunca é
    tocada. A âncora continua o rótulo corrente (v4): viés conservador para
    a comparação v4-vs-v5 (a v5 só vence o gate se ganhar de verdade).

    hardpos=True: a MESMA mecânica com a fila MEDIDA de hard positives
    (fila_hard_positivos — positivos da v4 em comentários misto-negativos:
    mitigação do contágio de contexto negativo no fine-tune) e store próprio
    (silver_audit_hardpos.parquet)."""
    if gate:
        from termometro.annotate.gate import gate_audit_path, gate_fila

        st.title("Gate D-35 — auditoria do pool novo")
        st.caption(
            "Amostra estratificada SÓ das partidas da janela 19/09→01/11 "
            "(>=150 rótulos, seed gravada), ancorada no rótulo da v4 "
            "corrente. Para cada menção: CONFIRME o rótulo da v4 ou CORRIJA "
            "para a classe correta (diretrizes-v1.md). Depois o script "
            "d35_gate_kappa julga as MESMAS menções com v4 e v5 (role-aware) "
            "e o κ decide quem rotula as ~4.173 menções novas."
        )
        try:
            fila, resumo = gate_fila(paths)
        except FileNotFoundError as e:
            st.error(str(e))
            st.stop()
        parquet = gate_audit_path(paths)
        parquet.parent.mkdir(parents=True, exist_ok=True)
    elif hardpos:
        st.title("Hard positives — auditoria do treino (contágio de contexto)")
        st.caption(
            "Fila MEDIDA (emenda de protocolo 2026-11-04): os rótulos "
            "POSITIVOS da v4 que caem em comentários MISTO-NEGATIVOS (≥2 "
            "classes no comentário e ≥1 negativo) — o irmão negativo é o "
            "contexto que mais contamina o fine-tune. A diretriz v1 manda "
            "julgar cada menção INDEPENDENTEMENTE: para cada menção, CONFIRME "
            "o rótulo da v4 ou CORRIJA (diretrizes-v1.md §Comentário misto). "
            "Os confirmados ancoram o treino; as correções alimentam o gold v2."
        )
        try:
            fila, resumo = _fila_hardpos(paths)
        except FileNotFoundError as e:
            st.error(str(e))
            st.stop()
        parquet = Path(paths.data_gold) / SILVER_AUDIT_HARDPOS_NAME
        parquet.parent.mkdir(parents=True, exist_ok=True)
    else:
        st.title("Auditoria do silver — RIGOR-05")
        st.caption(
            "Amostra estratificada do silver de TREINO (>=150 rótulos, seed "
            "gravada). Para cada menção: leia o comentário e a justificativa "
            "do LLM e CONFIRME o rótulo dele ou CORRIJA para a classe correta "
            "(diretrizes-v1.md). O κ humano-vs-silver desta auditoria fecha o "
            "gate antes do fine-tune (Fase 4)."
        )
        try:
            fila, resumo = _fila_auditoria(paths)
        except FileNotFoundError as e:
            st.error(str(e))
            st.stop()

        from termometro.annotate.silver import silver_audit_path

        parquet = silver_audit_path(paths)
    log_path = Path(paths.data_gold) / ANOTACAO_LOG_NAME
    anotados = resume_audit(parquet)  # retomada lê do ARQUIVO
    total = len(fila)
    st.sidebar.metric("Auditadas", f"{min(len(anotados), total)}/{total}")
    if hardpos:
        st.caption(
            f"Fila medida: {resumo['total']} positivos da v4 em "
            f"{resumo['n_comentarios_fila']} comentários misto-negativos "
            f"({resumo['n_misto_negativos']} misto-negativos de "
            f"{resumo['n_comentarios_mistos']} comentários mistos) · seed de "
            f"ordem {resumo['seed']} · sem_classe fora da regra: "
            f"{resumo['fora_da_fila_sem_classe']}"
        )
    else:
        por_classe = ", ".join(f"{c}={n}" for c, n in resumo["n_por_classe"].items())
        st.caption(
            f"Amostra: {resumo['total']} rótulos ({por_classe}) · seed "
            f"{resumo['seed']} · sinal de risco {resumo['prop_risco_amostra']:.0%} "
            f"na amostra vs {resumo['prop_risco_corpus']:.0%} no corpus"
            + (
                " · cota não atingível (classe inteira incluída): "
                + ", ".join(resumo["cotas_nao_atingidas"])
                if resumo["cotas_nao_atingidas"]
                else ""
            )
        )

    pendente = proxima_pendente(fila, anotados)
    if pendente is None:
        if gate:
            st.success(
                f"Gate D-35 completo — {total} julgamentos em "
                f"{parquet.name}. Feche com "
                "`python scripts/d35_gate_kappa.py` (κ v4 vs v5 sobre as "
                "MESMAS menções — o vencedor rotula o pool novo)."
            )
        elif hardpos:
            st.success(
                f"Auditoria de hard positives completa — {total} julgamentos "
                f"em {parquet.name}. Os CONFIRMADOS são o sinal de que a v4 "
                "sustenta positivo sob contexto negativo (priorize no treino); "
                "as CORREÇÕES alimentam o gold v2."
            )
        else:
            st.success(
                f"Auditoria completa — {total} julgamentos em "
                f"{parquet.name}. "
                "Feche o gate com `uv run termometro-kappa auditoria` "
                "(κ humano-vs-silver por classe)."
            )
        st.stop()

    # pausa por lote (§6 — mesma mecânica do gold; estado de TELA apenas)
    lote_atual = int(pendente["lote"])
    if "lote_visto" not in st.session_state:
        st.session_state["lote_visto"] = lote_atual
    if st.session_state["lote_visto"] != lote_atual:
        st.info(
            f"Fim do lote {lote_atual - 1} — pausa de protocolo (§6): respire "
            f"antes de iniciar o lote {lote_atual} (blocos de ~{GOLD_LOTE_TAMANHO})."
        )
        if st.button(f"Continuar para o lote {lote_atual}"):
            st.session_state["lote_visto"] = lote_atual
            st.rerun()
        st.stop()

    st.subheader(f"Auditoria {pendente['ordem']}/{total} · lote {lote_atual}")
    st.markdown(f"**Jogador da menção:** `{pendente['player_slug']}`")
    if pendente.get("ambiguous"):
        st.warning(
            "Apelido ambíguo (D-20) — julgue o CONTEXTO deste comentário; a "
            "flag alerta, não decide."
        )
    st.markdown(
        "> "
        + marcar_spans(pendente.get("text_original") or "", pendente.get("spans"))
    )

    # o rótulo do LLM com TODOS os elementos para discordar (ancoragem não é cega)
    conf = pendente.get("confidence")
    conf_txt = f"{float(conf):.2f}" if conf is not None and conf == conf else "—"
    st.info(
        f"**Rótulo do LLM:** `{pendente['label_silver']}` · confidence "
        f"{conf_txt}\n\n**Justificativa do LLM:** "
        f"{pendente.get('justificativa') or '—'}"
    )

    nota = st.text_input(
        "Dúvida? Nota livre sobre o caso (alimenta o log de anotação e as "
        "diretrizes v2).",
        key="nota_auditoria",
    )
    if st.button("Registrar dúvida no log"):
        log_duvida(
            {
                "mention_id": pendente["mention_id"],
                "passada": "auditoria",
                "nota": nota,
            },
            log_path,
        )
        st.success("Dúvida registrada em anotacao-log.jsonl — agora julgue.")

    st.markdown("**Seu julgamento:**")
    opcoes = list(LABEL_DOMAIN)
    indice = (
        opcoes.index(pendente["label_silver"])
        if pendente["label_silver"] in opcoes
        else 0
    )
    meu_rotulo = st.radio(
        "Rótulo para esta menção",
        opcoes,
        index=indice,
        horizontal=True,
        label_visibility="collapsed",
    )

    col1, col2 = st.columns(2)
    if col1.button("Confirmar rótulo do LLM", type="primary"):
        if meu_rotulo != pendente["label_silver"]:
            st.warning(
                "Seu rótulo DIVERGE do LLM — use **Registrar correção** "
                "(a identidade acao×rótulos é validada no store)."
            )
        else:
            append_audit(
                {
                    "mention_id": pendente["mention_id"],
                    "label_silver": pendente["label_silver"],
                    "label_humano": meu_rotulo,
                    "acao": "confirmar",
                    "nota_duvida": nota or None,
                },
                parquet,
            )
            st.rerun()
    if col2.button("Registrar correção"):
        if meu_rotulo == pendente["label_silver"]:
            st.warning(
                "Seu rótulo é IGUAL ao do LLM — use **Confirmar rótulo do LLM**."
            )
        else:
            append_audit(
                {
                    "mention_id": pendente["mention_id"],
                    "label_silver": pendente["label_silver"],
                    "label_humano": meu_rotulo,
                    "acao": "corrigir",
                    "nota_duvida": nota or None,
                },
                parquet,
            )
            st.rerun()


def _gravar_rotulo(st, pendente, passada, label, nota, seed_ordem, parquet) -> None:
    """Grava NO CLIQUE (store.append_annotation — Parquet atômico) e re-render:
    o próximo render já pula para o pendente seguinte, lido do arquivo."""
    append_annotation(
        {
            "mention_id": pendente["mention_id"],
            "passada": passada,
            "label": label,
            "nota_duvida": nota or None,
            "seed_ordem": seed_ordem,
        },
        parquet,
    )
    st.rerun()


def main() -> None:
    """Entry point `[project.scripts]` termometro-annotate-app (padrão do repo:
    sem Makefile — `uv run termometro-annotate-app`). Delega ao runtime do
    Streamlit apontando para ESTE arquivo; o corpo do app roda em render_app()
    via guard __main__. Nenhum caminho do app chama LLM — anotação HUMANA."""
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", str(Path(__file__).resolve())]
    sys.exit(stcli.main())


# Executado SOMENTE pelo runtime `streamlit run` — o import do módulo em testes
# NÃO sobe servidor nem chama st.* (o corpo é render_app, não main()).
if __name__ == "__main__":
    render_app()
