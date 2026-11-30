# -*- coding: utf-8 -*-
"""DASHBOARD FASE 5 — Termômetro da Massa (DASH-01..06, AGREG-01..05).

Streamlit lendo agregados congelados (scores-v4.parquet) + matches.yaml +
menções sanitizadas para verbatims. Filtros por partida/jogador, rankings,
linha temporal com V/E/D, percentil "sou só eu que acho?", export CSV.

Execução: uv run --with streamlit python -m streamlit run \
            scripts/dashboard_fase5.py --server.port 8502
"""

import os

os.environ.setdefault("PYTHONUTF8", "1")

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from termometro.config import get_paths  # noqa: E402

paths = get_paths()
SCORES = paths.data_processed / "scores-v4.parquet"
PREDS = paths.data_predictions / "v4-todas-mencoes.parquet"
THRESHOLD_N = 10
MODELO = "bertimbau-base-ft-silver-v1 · CV 5-fold 0,555±0,02 (v4: rewrite + silver GLM + fator pos×2)"


@st.cache_data
def _carregar():
    scores = pd.read_parquet(SCORES)
    preds = pd.read_parquet(PREDS)
    matches = yaml.safe_load((RAIZ / "configs" / "matches.yaml").read_text(encoding="utf-8"))["matches"]
    metas = pd.DataFrame([
        {"match_id": m["match_id"], "data": m["date"], "opponent": m["opponent"],
         "venue": m["venue"], "result": m["result"], "placar": m.get("score", ""),
         "competicao": m.get("competition", "")}
        for m in matches
    ])
    # verbatims: texto sanitizado das menções
    import glob

    men = pd.concat(
        [pd.read_parquet(f, columns=["mention_id", "text_original"])
         for f in glob.glob(str(paths.data_interim / "mentions_*.parquet"))]
    ).drop_duplicates("mention_id")
    preds = preds.merge(men, on="mention_id", how="left")
    return scores, preds, metas


scores, preds, metas = _carregar()

metas["rotulo"] = metas.apply(
    lambda r: f"{r.opponent} ({r.venue}) — {r.result} {r.placar} · {r.competicao}", axis=1)
rotulo_map = dict(zip(metas.match_id, metas.rotulo))
meta_map = metas.set_index("match_id")

scores["rotulo"] = scores.match_id.map(rotulo_map)
scores["data"] = scores.match_id.map(dict(zip(metas.match_id, metas.data)))
scores = scores.sort_values("data")

st.set_page_config(page_title="Termômetro da Massa", page_icon="🐓", layout="wide")

st.title("🐓 Termômetro da Massa")
st.caption(f"Percepção da torcida por jogador, comentário a comentário · modelo: {MODELO}")

aba = st.sidebar.radio(
    "Navegação",
    ["Visão geral do elenco", "Ranking da partida", "Linha temporal do jogador",
     "Cascata professor↔aluno", "Sou só eu que acho?", "Verbatims"],
)

# ------------------------------------------------------- visão geral ----
if aba == "Visão geral do elenco":
    st.header("Visão geral do elenco")
    resumo = (
        scores.groupby("player_slug")
        .agg(jogos=("match_id", "nunique"), mencoes=("n", "sum"),
             score_medio=("score", "mean"),
             pos=("n_pos", "sum"), neu=("n_neu", "sum"), neg=("n_neg", "sum"))
        .reset_index()
    )
    resumo["score_medio"] = resumo.score_medio.round(2)
    resumo = resumo.sort_values("score_medio", ascending=False)
    resumo.columns = ["Jogador", "Jogos", "Menções", "Score médio", "Pos", "Neu", "Neg"]
    st.dataframe(resumo, use_container_width=True, hide_index=True)

    st.subheader("Score médio por jogador (com ≥10 menções no total)")
    com_volume = resumo[resumo["Menções"] >= THRESHOLD_N]
    st.bar_chart(com_volume.set_index("Jogador")["Score médio"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Jogadores cobertos", len(resumo))
    c2.metric("Menções pontuadas", int(resumo["Menções"].sum()))
    c3.metric("Partidas", scores.match_id.nunique())

# ------------------------------------------------- ranking da partida ----
elif aba == "Ranking da partida":
    st.header("Ranking da partida")
    match_id = st.selectbox("Partida", scores.match_id.unique(),
                            format_func=lambda m: rotulo_map.get(m, m))
    partida = scores[scores.match_id == match_id].sort_values("score", ascending=False)
    r = meta_map.loc[match_id]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Resultado", f"{r.result} {r.placar}")
    c2.metric("Adversário", r.opponent)
    c3.metric("Local", r.venue)
    c4.metric("Menções", int(partida.n.sum()))

    st.subheader(f"Campeões da partida (≥{THRESHOLD_N} menções)")
    com_volume = partida[partida.n >= THRESHOLD_N]
    if com_volume.empty:
        st.info(f"Nenhum jogador com ≥{THRESHOLD_N} menções nesta partida.")
    else:
        st.dataframe(
            com_volume[["player_slug", "score", "n", "pct_pos", "pct_neu", "pct_neg"]],
            use_container_width=True, hide_index=True,
            column_config={
                "player_slug": st.column_config.TextColumn("Jogador"),
                "score": st.column_config.NumberColumn("Score", format="%.2f"),
                "n": st.column_config.NumberColumn("Menções"),
                "pct_pos": st.column_config.NumberColumn("% Pos", format="%.1f%%"),
                "pct_neu": st.column_config.NumberColumn("% Neu", format="%.1f%%"),
                "pct_neg": st.column_config.NumberColumn("% Neg", format="%.1f%%"),
            })

    st.download_button(
        "📥 Exportar CSV da partida",
        com_volume.to_csv(index=False).encode("utf-8"),
        f"ranking_{match_id}.csv", "text/csv")

# ---------------------------------------------- linha temporal ----
elif aba == "Linha temporal do jogador":
    st.header("Linha temporal do jogador")
    jogador = st.selectbox("Jogador", sorted(scores.player_slug.unique()))
    serie = scores[scores.player_slug == jogador].merge(
        metas[["match_id", "opponent", "result"]], on="match_id", how="left")
    # rótulo legível DD/MM; a ORDEM do eixo é forçada pela data ISO logo abaixo
    # (o eixo categórico é alfabético e DD/MM ordena pelo dia, não pela data)
    serie["rotulo_data"] = serie.apply(
        lambda r: f"{r.data[8:10]}/{r.data[5:7]} · {r.opponent} ({r.result})", axis=1)
    serie = serie.sort_values("data")
    st.subheader(f"{jogador} — score por partida (V/E/D)")
    import altair as alt
    ordem = serie.rotulo_data.tolist()  # serie já está ordenada por data ISO
    dados = serie[["rotulo_data", "score"]].rename(columns={"rotulo_data": "partida"})
    grafico = alt.Chart(dados).mark_bar().encode(
        x=alt.X("partida:O", sort=ordem, title=None,
                axis=alt.Axis(labelAngle=-30)),
        y=alt.Y("score:Q", title="score (−5 a +5)",
                scale=alt.Scale(domain=[-5, 5])),
    )
    st.altair_chart(grafico, use_container_width=True)

    for rr in serie.itertuples(index=False):
        info = meta_map.loc[rr.match_id]
        cor = {"V": "🟢", "E": "🟡", "D": "🔴"}.get(info.result, "⚪")
        st.markdown(
            f"{cor} **{info.data}** — {info.opponent} ({info.venue}) {info.result} "
            f"{info.placar} · **score {rr.score:+.2f}** com {rr.n} menções "
            f"({rr.pct_pos:.0f}% pos / {rr.pct_neu:.0f}% neu / {rr.pct_neg:.0f}% neg)")

    st.download_button(
        "📥 Exportar CSV do jogador",
        serie.to_csv(index=False).encode("utf-8"),
        f"temporal_{jogador}.csv", "text/csv")

# ------------------------------------------ cascata professor↔aluno ----
elif aba == "Cascata professor↔aluno":
    st.header("Cascata professor↔aluno")
    st.caption(
        "As 20% menções de MENOR confiança do modelo local escalam para o "
        "professor (LLM) — +0,043 de macro-F1 medido no juiz cego. Score "
        "final = julgamento híbrido: barato e instantâneo na maioria, "
        "professor nas dúvidas.")
    casc_path = paths.data_processed / "scores-v4-cascata.parquet"
    resumo_path = paths.root / "logs" / "audit" / "cascata-resumo.json"
    if not casc_path.exists():
        st.info("scores-v4-cascata.parquet ainda não existe — rode scripts/fase5_scores_cascata.py")
    else:
        casc = pd.read_parquet(casc_path)
        resumo = json.loads(resumo_path.read_text(encoding="utf-8")) if resumo_path.exists() else {}
        c1, c2, c3, c4 = st.columns(4)
        _taxa = resumo.get("taxa_escalada", 0.2)
        c1.metric("Menções escaladas", resumo.get("escaladas", "—"),
                  f"de {resumo.get('n_mencoes', '—')} ({_taxa:.0%})")
        c2.metric("Mudaram de classe", resumo.get("mudaram_de_classe", "—"))
        c3.metric("Δ médio do score", resumo.get("delta_medio", "—"))
        c4.metric("|Δ| médio", resumo.get("delta_abs_medio", "—"))

        comp = scores.merge(casc, on=["match_id", "player_slug"], suffixes=("_aluno", "_casc"))
        comp["delta"] = (comp.score_casc - comp.score_aluno).round(2)
        comp = comp.sort_values("delta", key=lambda s: s.abs(), ascending=False)
        comp_vis = comp[["match_id", "player_slug", "n_aluno", "score_aluno", "score_casc", "delta"]].copy()
        comp_vis.columns = ["Partida", "Jogador", "Menções", "Score aluno", "Score cascata", "Δ"]
        comp_vis["Partida"] = comp_vis["Partida"].map(lambda m: rotulo_map.get(m, m))
        st.dataframe(comp_vis, use_container_width=True, hide_index=True, height=420)
        st.download_button(
            "📥 Exportar CSV da cascata",
            comp_vis.to_csv(index=False).encode("utf-8"),
            "cascata_scores.csv", "text/csv")

# --------------------------------------------- sou só eu que acho ----
elif aba == "Sou só eu que acho?":
    st.header('Percentil "sou só eu que acho?"')
    st.caption("A sua nota sobre um jogador numa partida, comparada à nota da torcida inteira.")
    c1, c2 = st.columns(2)
    jogador = c1.selectbox("Jogador", sorted(scores.player_slug.unique()))
    match_id = c2.selectbox("Partida", scores.match_id.unique(),
                            format_func=lambda m: rotulo_map.get(m, m))
    linha = scores[(scores.player_slug == jogador) & (scores.match_id == match_id)]
    if linha.empty:
        st.warning("Jogador sem menções nesta partida.")
    else:
        linha = linha.iloc[0]
        elenco = scores[scores.match_id == match_id]
        percentil = (elenco.score < linha.score).mean() * 100
        st.metric(
            f"Score de {jogador} nesta partida",
            f"{linha.score:+.2f}",
            f"percentil {percentil:.0f}% do elenco na partida",
        )
        st.caption(f"Base: {int(linha.n)} menções · {linha.pct_pos}% pos / "
                   f"{linha.pct_neu}% neu / {linha.pct_neg}% neg")
        st.progress(linha.pct_pos / 100, text=f"% positivo")

# ------------------------------------------------------------ verbatims ----
else:
    st.header("Verbatims representativos (anonimizados)")
    c1, c2 = st.columns(2)
    jogador = c1.selectbox("Jogador", sorted(preds.player_slug.unique()))
    match_id = c2.selectbox("Partida", sorted(preds.match_id.unique()),
                            format_func=lambda m: rotulo_map.get(m, m))
    sel = preds[(preds.player_slug == jogador) & (preds.match_id == match_id)]
    for rot, grupo in (("POSITIVO 🟢", "positivo"), ("NEUTRO 🟡", "neutro"), ("NEGATIVO 🔴", "negativo")):
        with st.expander(f"{rot} ({int((sel.pred == grupo).sum())} menções)"):
            amostra = sel[sel.pred == grupo].nlargest(
                min(5, max(1, int((sel.pred == grupo).sum()))), "prob_" + grupo)
            for rr in amostra.itertuples(index=False):
                texto = (str(rr.text_original) or "—")[:280]
                st.markdown(f"> {texto} · **{rr.pred}** "
                            f"(P {rr.prob_positivo:.2f}/{rr.prob_neutro:.2f}/{rr.prob_negativo:.2f})")

st.sidebar.divider()
st.sidebar.download_button(
    "📥 Exportar CSV de todos os scores",
    scores.to_csv(index=False).encode("utf-8"),
    "scores_todos.csv", "text/csv")
st.sidebar.caption(f"Score = (pos − neg) / n × 5 · threshold {THRESHOLD_N} menções · "
                   f"dados: scores-v4.parquet")
