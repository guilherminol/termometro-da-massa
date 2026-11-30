"""Amostra de auditoria RIGOR-05 (03-05): build_audit_sample + κ auditoria.

Zero rede — fixtures sintéticas espelham o mundo real (fatia de TREINO do
cache silver × mentions parquets dos pares de treino). Contratos pinados aqui:

- build_audit_sample devolve (fila, resumo): >= 150 rótulos (piso RIGOR-05
  ESTRUTURAL — corpus menor que o alvo é recusa, nunca amostra curta),
  estratificada por rótulo silver (n mínimo por classe), determinística
  (seed gravada na amostra e no resumo), com over-sampling de sinal de risco
  (confidence < 0.7, ambiguous, fatia kkk/🤡/dificil, partidas com resultado D)
  AFIRMADO por comparação de proporções amostra × corpus;
- classe com n menor que a cota: TODAS as menções da classe entram e o resumo
  registra a cota não atingível com o n real (nunca inflar artificialmente);
- SOMENTE pontuáveis com classe entram na fila (sem_classe D-21 não tem
  rótulo de LLM para confirmar/corrigir); fatia held-out é RECUSADA
  (T-03E-01 — a auditoria é do silver de TREINO, nunca do piloto);
- `termometro-kappa auditoria`: κ humano-vs-silver por classe sobre a amostra
  julgada -> logs/audit/kappa-auditoria-<model_id>@<prompt_version>.json.
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): padrão do repo.
os.environ.setdefault("PYTHONUTF8", "1")

import hashlib  # noqa: E402  (após o setdefault de PYTHONUTF8)
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from termometro.annotation_app.sampling import (  # noqa: E402
    AUDIT_ALVO,
    AUDIT_SEED,
    build_audit_sample,
)
from termometro.annotation_app.store import AUDIT_COLUMNS  # noqa: E402
from termometro.cli import kappa  # noqa: E402

MT = "2026-09-12-brasileirao-fluminense-casa"  # treino (V)
MT2 = "2026-09-05-brasileirao-saopaulo-fora"  # treino (D — sinal de derrota)
M_HO = "2026-09-09-sulamericana-santos-fora"  # held-out ida (D-27)
MODEL_ID = "google/gemini-2.5-flash-lite"
MODEL_VERSION = "google/gemini-2.5-flash-lite"
PROMPT_VERSION = "v4"

RESULTADOS = {MT: "V", MT2: "D"}


def _mid(i: int, match_id: str, source: str = "x") -> str:
    """mention_id sintético determinístico (mold D-24: hash por conteúdo)."""
    payload = f"c{i}:{match_id}:{source}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# Composição do mundo sintético: 335 pontuáveis com classe (positivo 200 /
# neutro 100 / negativo 35 — classe escassa) + 15 sem_classe = 350 no cache.
N_POS, N_NEU, N_NEG, N_SEM = 200, 100, 35, 15
N_TOTAL_COM_CLASSE = N_POS + N_NEU + N_NEG


def _classe_de(i: int) -> str:
    if i < N_POS:
        return "positivo"
    if i < N_POS + N_NEU:
        return "neutro"
    return "negativo"


def _silver_df() -> pd.DataFrame:
    """Fatia de TREINO do cache silver no schema do 03-03 (11 colunas)."""
    rows = []
    for i in range(N_TOTAL_COM_CLASSE):
        match = MT if i % 2 == 0 else MT2
        rows.append(
            {
                "mention_id": _mid(i, match),
                "match_id": match,
                "source": "x",
                "model_id": MODEL_ID,
                "prompt_version": PROMPT_VERSION,
                "label": _classe_de(i),
                # ~12% com confidence baixa (sinal de risco)
                "confidence": 0.55 if i % 8 == 0 else 0.9,
                "justificativa": f"justificativa sintetica {i}",
                "custo_usd": 0.000015,
                "ts": "2026-09-29T12:00:00Z",
                "truncado": False,
            }
        )
    for s in range(N_SEM):
        rows.append(
            {
                "mention_id": _mid(10000 + s, MT),
                "match_id": MT,
                "source": "x",
                "model_id": MODEL_ID,
                "prompt_version": PROMPT_VERSION,
                "label": "sem_classe",
                "confidence": None,
                "justificativa": "",
                "custo_usd": 0.0,
                "ts": "2026-09-29T12:00:00Z",
                "truncado": False,
            }
        )
    return pd.DataFrame.from_records(rows)


def _mentions_df(silver: pd.DataFrame) -> pd.DataFrame:
    """Mentions parquet (13 colunas) para os mention_ids do cache — ~10% com
    kkk no text_norm (fatia ironia §7) e ~8% ambiguous."""
    rows = []
    vistos = silver.drop_duplicates("mention_id")
    for k, (_, r) in enumerate(vistos.iterrows()):
        i = k
        texto = "comentario normal sobre o jogador"
        if i % 10 == 0:
            texto = "que penalty maravilhoso kkk que goleiro bagre"
        rows.append(
            {
                "mention_id": r["mention_id"],
                "comment_id": f"c{i}",
                "match_id": r["match_id"],
                "source": r["source"],
                "player_slug": f"jogador-{i % 7}",
                "ambiguous": bool(i % 12 == 0),
                "nao_pontuavel": bool(r["label"] == "sem_classe"),
                "spans": [[26, 33]],
                "matched_aliases": ["Jogador"],
                "text_original": texto,
                "text_norm": texto.lower(),
                "author_hash": f"{i:016x}",
                "lang": "pt",
            }
        )
    return pd.DataFrame.from_records(rows)


@pytest.fixture
def mundo():
    silver = _silver_df()
    return silver, _mentions_df(silver)


# --- schema e contrato ----------------------------------------------------------------


def test_schema_de_auditoria_pinado():
    """AUDIT_COLUMNS na ordem do contrato (verify do plano: as 3 primeiras)."""
    assert AUDIT_COLUMNS == (
        "mention_id",
        "label_silver",
        "label_humano",
        "acao",
        "nota_duvida",
        "annotated_at",
    )


def test_fatia_held_out_e_recusada(mundo):
    """A auditoria é do silver de TREINO — caller entregando linha da held-out
    (piloto do gold) é recusa em código (T-03E-01), nunca auditoria do piloto."""
    silver, mentions = mundo
    contaminada = pd.concat(
        [
            silver,
            pd.DataFrame.from_records(
                [
                    {
                        "mention_id": _mid(99999, M_HO),
                        "match_id": M_HO,
                        "source": "x",
                        "model_id": MODEL_ID,
                        "prompt_version": PROMPT_VERSION,
                        "label": "positivo",
                        "confidence": 0.9,
                        "justificativa": "",
                        "custo_usd": 0.0,
                        "ts": "2026-09-29T12:00:00Z",
                        "truncado": False,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="HELD_OUT"):
        build_audit_sample(contaminada, mentions, resultados=RESULTADOS)


# --- piso, estratificação e determinismo -----------------------------------------------


def test_amostra_atinge_o_piso_150_com_seed_e_ordem(mundo):
    """Piso RIGOR-05 ESTRUTURAL: 150 rótulos, seed gravada na amostra, ordem
    às cegas 1..N e lote de ~50 (mold do gold)."""
    silver, mentions = mundo

    fila, resumo = build_audit_sample(silver, mentions, resultados=RESULTADOS)

    assert len(fila) == AUDIT_ALVO == 150
    assert resumo["total"] == 150 and resumo["alvo"] == 150
    assert set(fila["seed"]) == {AUDIT_SEED}
    assert resumo["seed"] == AUDIT_SEED
    assert sorted(fila["ordem"]) == list(range(1, 151))
    assert (fila["lote"] == (fila["ordem"] - 1) // 50 + 1).all()
    # colunas da fila: o conteúdo da tela da auditoria
    for col in (
        "mention_id",
        "match_id",
        "source",
        "player_slug",
        "spans",
        "text_original",
        "label_silver",
        "confidence",
        "justificativa",
        "dificil",
        "risco",
        "ordem",
        "lote",
        "seed",
    ):
        assert col in fila.columns, f"coluna {col} ausente da fila de auditoria"


def test_deterministica_mesma_seed_mesma_amostra(mundo):
    silver, mentions = mundo
    fila1, resumo1 = build_audit_sample(silver, mentions, resultados=RESULTADOS)
    fila2, resumo2 = build_audit_sample(silver, mentions, resultados=RESULTADOS)
    pd.testing.assert_frame_equal(fila1, fila2)
    assert resumo1 == resumo2


def test_n_por_classe_reportado_e_classe_escassa_incluida_inteira(mundo):
    """Classe com n menor que a cota (negativo 35 < 50): TODAS entram e o
    resumo registra a cota não atingível com o n real — nunca inflar (borda
    documentada nos must_haves do plano)."""
    silver, mentions = mundo

    fila, resumo = build_audit_sample(silver, mentions, resultados=RESULTADOS)

    n_por_classe = resumo["n_por_classe"]
    assert set(n_por_classe) == {"positivo", "neutro", "negativo"}
    assert n_por_classe["negativo"] == N_NEG  # a classe INTEIRA na amostra
    negativos_fila = set(fila[fila["label_silver"] == "negativo"]["mention_id"])
    negativos_cache = set(silver[silver["label"] == "negativo"]["mention_id"])
    assert negativos_fila == negativos_cache
    cota_neg = resumo["cotas"]["negativo"]
    assert cota_neg["atingida"] is False
    assert cota_neg["real"] == N_NEG and cota_neg["cota"] == AUDIT_ALVO // 3
    assert "negativo" in resumo["cotas_nao_atingidas"]
    # o piso 150 permanece: o top-up vem das classes com excedente
    assert n_por_classe["positivo"] + n_por_classe["neutro"] + n_por_classe["negativo"] == 150


def test_somente_pontuaveis_com_classe_na_fila(mundo):
    """sem_classe (D-21 — zero chamadas, sem rótulo de LLM) NUNCA entra na
    fila: não há o que confirmar/corrigir."""
    silver, mentions = mundo

    fila, resumo = build_audit_sample(silver, mentions, resultados=RESULTADOS)

    assert set(fila["label_silver"]) <= {"positivo", "neutro", "negativo"}
    assert resumo["fora_da_fila_sem_classe"] == N_SEM
    ids_sem = set(silver[silver["label"] == "sem_classe"]["mention_id"])
    assert not (set(fila["mention_id"]) & ids_sem)


def test_piso_abaixo_do_corpus_e_recusa(mundo):
    """Corpus com menos pontuáveis com classe que o alvo → recusa (a amostra
    nunca nasce abaixo do piso 150 — RIGOR-05)."""
    silver, mentions = mundo
    curto = silver[silver["label"] != "sem_classe"].head(100)

    with pytest.raises(ValueError, match="piso"):
        build_audit_sample(curto, mentions, alvo=150, resultados=RESULTADOS)


# --- over-sampling de sinal de risco (AI-SPEC §6/§7) -----------------------------------


def test_oversampling_de_sinal_de_risco_afirmado_por_proporcoes(mundo):
    """Proporção de sinal de risco na amostra > proporção no corpus (o
    over-sampling é AFIRMADO por comparação, não declarado)."""
    silver, mentions = mundo

    fila, resumo = build_audit_sample(silver, mentions, resultados=RESULTADOS)

    corpus = silver[silver["label"].isin(["positivo", "neutro", "negativo"])]
    merged = corpus.merge(
        mentions[["mention_id", "ambiguous", "text_norm"]], on="mention_id"
    )
    risco_corpus = (
        (merged["confidence"].fillna(1.0).astype(float) < 0.7)
        | merged["ambiguous"].fillna(False).astype(bool)
        | merged["text_norm"].fillna("").str.contains("kkk", regex=False)
        | merged["match_id"].map(lambda m: RESULTADOS.get(m, "") == "D")
    )
    prop_corpus = float(risco_corpus.mean())
    assert resumo["prop_risco_corpus"] == pytest.approx(prop_corpus)
    # proporção da amostra recomputada a partir da fila (flag risco)
    prop_amostra = float(fila["risco"].astype(bool).mean())
    assert resumo["prop_risco_amostra"] == pytest.approx(prop_amostra)
    assert resumo["prop_risco_amostra"] > resumo["prop_risco_corpus"], (
        "over-sampling de sinal de risco não visível: amostra == corpus"
    )


def test_resultado_d_entra_no_sinal_de_risco(mundo):
    """Derrota (partida com result D em matches.yaml) é sinal de risco por si
    (contágio de humor — AI-SPEC §7d), mesmo com confidence alta."""
    silver, mentions = mundo
    # uma menção do MT2 (derrota) com confidence alta e sem outras flags
    linha = silver[(silver["match_id"] == MT2) & (silver["confidence"] >= 0.9)]
    ids = set(linha.head(20)["mention_id"])

    fila, _ = build_audit_sample(silver, mentions, resultados=RESULTADOS)

    amostrados = fila[fila["mention_id"].isin(ids)]
    assert len(amostrados) > 0
    assert amostrados["risco"].astype(bool).all(), (
        "menção de derrota com confidence alta não marcou risco"
    )


# --- κ auditoria (subcomando termometro-kappa auditoria) -------------------------------


def _cache_rows_auditada(tupla=(MODEL_ID, PROMPT_VERSION)):
    """Cache de treino mínimo: 9 pontuáveis com classe + 1 sem_classe, num
    match de treino (a fatia held-out NUNCA entra no κ da auditoria)."""
    rotulos = ["positivo", "neutro", "negativo", "positivo", "positivo",
               "neutro", "negativo", "positivo", "neutro"]
    rows = []
    for i, l in enumerate(rotulos):
        rows.append(
            {
                "mention_id": f"t{i:03d}",
                "match_id": MT,
                "source": "x",
                "model_id": tupla[0],
                "prompt_version": tupla[1],
                "label": l,
                "confidence": 0.9,
                "justificativa": "",
                "custo_usd": 0.000015,
                "ts": "2026-09-29T12:00:00Z",
                "truncado": False,
            }
        )
    rows.append(
        {
            "mention_id": "tSC0",
            "match_id": MT,
            "source": "x",
            "model_id": tupla[0],
            "prompt_version": tupla[1],
            "label": "sem_classe",
            "confidence": None,
            "justificativa": "",
            "custo_usd": 0.0,
            "ts": "2026-09-29T12:00:00Z",
            "truncado": False,
        }
    )
    return rows


def _monta_mundo_auditoria(paths, discordar=("t004",)):
    """Cache silver de treino + silver_audit.parquet com julgamentos do dono
    (confirmar na maioria; UMA correção em `discordar`... invertida: o dono
    CONFIRMA a maioria e CORRIGE os ids em `discordar` para outra classe)."""
    from termometro.annotate.silver import silver_audit_path, silver_cache_path

    rows = _cache_rows_auditada()
    cache_dir = silver_cache_path(paths).parent
    cache_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(rows).to_parquet(silver_cache_path(paths))

    inversao = {"positivo": "negativo", "negativo": "positivo", "neutro": "positivo"}
    audit = []
    for r in rows:
        if r["label"] == "sem_classe":
            continue  # o dono nunca audita sem_classe (não entra na fila)
        diverge = r["mention_id"] in set(discordar or ())
        audit.append(
            {
                "mention_id": r["mention_id"],
                "label_silver": r["label"],
                "label_humano": inversao[r["label"]] if diverge else r["label"],
                "acao": "corrigir" if diverge else "confirmar",
                "nota_duvida": "caso ambiguo" if diverge else None,
                "annotated_at": "2026-09-29T15:00:00Z",
            }
        )
    pd.DataFrame.from_records(audit, columns=list(AUDIT_COLUMNS)).to_parquet(
        silver_audit_path(paths)
    )
    return len(audit)


class _Paths:
    """Paths stub no mold dos testes do kappa CLI (root/logs_cost/data_gold/
    data_interim/configs)."""

    def __init__(self, tmp_path):
        self.root = tmp_path
        self.logs_cost = tmp_path / "logs" / "cost"
        self.data_gold = tmp_path / "data" / "gold"
        self.data_interim = tmp_path / "data" / "interim"
        self.configs = tmp_path / "configs"


def test_kappa_auditoria_computa_e_grava_relatorio(tmp_path, capsys):
    """κ humano-vs-silver por classe sobre a amostra julgada → relatório
    kappa-auditoria-<model_id>@<prompt_version>.json com κ global, κ por
    classe, n por classe e alinhamento (confirmar/corrigir contados)."""
    from termometro.annotate.schema import AnnotatorConfig

    paths = _Paths(tmp_path)
    n_audit = _monta_mundo_auditoria(paths)
    cfg = AnnotatorConfig(
        model_id=MODEL_ID,
        model_version=MODEL_VERSION,
        transport="chat",
        fallback_model_id="google/gemini-2.5-flash",
        prompt_version=PROMPT_VERSION,
        cost_cap_usd=0.5,
    )

    rc = kappa(["auditoria"], paths=paths, cfg=cfg)

    assert rc == 0
    saida = capsys.readouterr().out
    assert "κ" in saida and "auditoria" in saida
    reports = sorted((paths.logs_cost.parent / "audit").glob("kappa-auditoria-*.json"))
    assert reports, "relatório kappa-auditoria ausente"
    rep = json.loads(reports[-1].read_text(encoding="utf-8"))
    assert "kappa_por_classe" in rep and "n_por_classe" in rep
    assert "kappa_global" in rep and "n_pares" in rep
    assert rep["n_pares"] == n_audit
    # o par corrigido aparece no alinhamento como discordância
    assert rep["alinhamento"]["corrigir"] == 1
    assert rep["alinhamento"]["confirmar"] == n_audit - 1
    # a correção derruba o κ de positivo abaixo de 1 — o κ não é 0 (9 pares)
    assert rep["kappa_por_classe"]["positivo"] < 1.0
    # escopo: fatia de TREINO declarada no relatório
    assert "HELD_OUT" in rep["alinhamento"]["escopo"]


def test_kappa_auditoria_sem_arquivo_exit_2(tmp_path, capsys):
    from termometro.annotate.schema import AnnotatorConfig

    paths = _Paths(tmp_path)
    cfg = AnnotatorConfig(
        model_id=MODEL_ID,
        model_version=MODEL_VERSION,
        transport="chat",
        fallback_model_id="google/gemini-2.5-flash",
        prompt_version=PROMPT_VERSION,
        cost_cap_usd=0.5,
    )

    rc = kappa(["auditoria"], paths=paths, cfg=cfg)

    assert rc == 2
    assert "silver_audit" in capsys.readouterr().err
