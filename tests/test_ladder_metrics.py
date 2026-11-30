"""Contrato de métricas do ladder (04-01, RIGOR-06/07).

Zero rede, zero parquet REAL — vetores sintéticos de métrica conhecida e
mundo sintético em tmp_path (mold test_kappa.py:61-78; nenhum teste toca
data/gold/ do repo). Contratos pinados aqui:

- LABELS == kappa.CLASSES == ("positivo", "neutro", "negativo") — UMA ordem
  canônica no projeto; permutação silenciosa de matriz é o Pitfall 2
  (RESEARCH/PATTERNS);
- avaliar(): macro-F1 CONHECIDO calculado à mão (6 acertos/2 erros), matriz
  3×3 na ordem LABELS com diagonal = acertos, predição sem_classe sobre linha
  com classe é ERRO CONTADO (n_pred_sem_classe, a linha NÃO sai do escopo),
  classe ausente num lado → 0.0 consciente com support 0 ao lado;
- predicoes_llm_zeroshot(): join gold×silver restrito às partidas held-out
  (HELD_OUT_MATCH_IDS — nunca lista paralela), identidade AFIRMADA antes de
  devolver: mention_id duplicado → ValueError, join que não fecha →
  ValueError, tupla única (D-35), escopo pinado (687 no gold real);
- relatorio_degrau(): JSON legível com gerado_em/n/macro_f1/fatia_dificil,
  fatia SEMPRE junto (T-04A-03), anti-clobber por tupla (mold kappa);
- entry point `termometro-ladder` registrado no pyproject.toml.
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): padrão do repo.
os.environ.setdefault("PYTHONUTF8", "1")

import json  # noqa: E402  (após o setdefault de PYTHONUTF8)
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from termometro.annotate.kappa import CLASSES  # noqa: E402
from termometro.annotation_app.sampling import HELD_OUT_MATCH_IDS  # noqa: E402
from termometro.cli import ladder as ladder_cli  # noqa: E402
from termometro.train.ladder import (  # noqa: E402
    ESCOPO_GOLD_COM_CLASSE,
    LABELS,
    avaliar,
    n_por_classe,
    predicoes_llm_zeroshot,
    relatorio_degrau,
)

PROJ_ROOT = Path(__file__).parents[1]

# Tupla SINTÉTICA — nunca a tupla real do repo (o teste não depende da
# versão corrente do annotator.yaml; mold test_kappa.py MODEL_ID).
MODEL_ID = "fake/model-x"
PROMPT_VERSION = "v4"
HELD = sorted(HELD_OUT_MATCH_IDS)[0]

# Rotulos sintéticos FORA do held-out — prova que a restrição Santos é real
FORA_HELD = "2026-06-14-brasileirao-fantasma-casa"


# --- (a) pin de contrato --------------------------------------------------------------


def test_labels_pina_ordem_canonica_identica_ao_kappa():
    """UMA ordem de classes no projeto: LABELS == kappa.CLASSES == fixa."""
    assert LABELS == ("positivo", "neutro", "negativo")
    assert LABELS == CLASSES


def test_escopo_gold_com_classe_pinado_em_687():
    """O escopo do degrau é o gold congelado: 687 linhas COM classe (707 − 20
    sem_classe D-20/D-21) — divergência é emenda registrada, nunca silêncio."""
    assert ESCOPO_GOLD_COM_CLASSE == 687


# --- (b/c) vetores sintéticos de métrica conhecida -------------------------------------

# 6 acertos / 2 erros — macro_f1 = (2/3 + 6/7 + 2/3) / 3 = 46/63
_Y_TRUE = ["positivo", "positivo", "positivo",
           "neutro", "neutro", "neutro",
           "negativo", "negativo"]
_Y_PRED = ["positivo", "positivo", "neutro",
           "neutro", "neutro", "neutro",
           "negativo", "positivo"]


def test_macro_f1_e_por_classe_batem_com_o_valor_calculado_a_mao():
    """6 acertos/2 erros → macro-F1 46/63; P/R/F1 por classe à mão."""
    r = avaliar(_Y_TRUE, _Y_PRED)
    assert r["n"] == 8
    assert r["macro_f1"] == pytest.approx(46 / 63)
    assert list(r["por_classe"].keys()) == ["positivo", "neutro", "negativo"]
    assert r["por_classe"]["positivo"] == {
        "precision": pytest.approx(2 / 3),
        "recall": pytest.approx(2 / 3),
        "f1": pytest.approx(2 / 3),
        "support": 3,
    }
    assert r["por_classe"]["neutro"]["precision"] == pytest.approx(3 / 4)
    assert r["por_classe"]["neutro"]["recall"] == pytest.approx(1.0)
    assert r["por_classe"]["neutro"]["f1"] == pytest.approx(6 / 7)
    assert r["por_classe"]["negativo"]["precision"] == pytest.approx(1.0)
    assert r["por_classe"]["negativo"]["recall"] == pytest.approx(0.5)
    assert r["por_classe"]["negativo"]["f1"] == pytest.approx(2 / 3)


def test_matriz_3x3_na_ordem_labels_com_diagonal_igual_acertos():
    """Matriz 3×3 na ordem LABELS (permutação é detectável): diagonal = 6."""
    r = avaliar(_Y_TRUE, _Y_PRED)
    assert len(r["matriz"]) == 3 and all(len(l) == 3 for l in r["matriz"])
    assert r["matriz"] == [[2, 1, 0], [0, 3, 0], [1, 0, 1]]
    assert sum(r["matriz"][i][i] for i in range(3)) == 6


# --- (d/e) regras de borda do escopo ----------------------------------------------------


def test_predicao_sem_classe_sobre_linha_com_classe_e_erro_contado():
    """sem_classe-predito NUNCA sai do escopo silenciosamente (decisão 5):
    n_pred_sem_classe == 1, n == 4 e a matriz fecha com n − fora."""
    y_true = ["positivo", "neutro", "negativo", "positivo"]
    y_pred = ["positivo", "neutro", "negativo", "sem_classe"]
    r = avaliar(y_true, y_pred)
    assert r["n"] == 4
    assert r["n_pred_sem_classe"] == 1
    assert r["predicoes_fora_das_classes"] == {"sem_classe": 1}
    assert sum(sum(l) for l in r["matriz"]) == r["n"] - r["n_pred_sem_classe"]


def test_classe_ausente_num_lado_vira_zero_consciente_com_support_0():
    """Degrau que nunca prediz/exerce uma classe → 0.0 COM support 0 ao lado
    (zero_division consciente — mold test_kappa.py:111-120 para o NaN)."""
    y_true = ["positivo"] * 4
    y_pred = ["positivo", "neutro", "negativo", "positivo"]
    r = avaliar(y_true, y_pred)
    pc = r["por_classe"]
    assert list(pc.keys()) == ["positivo", "neutro", "negativo"]
    assert pc["neutro"]["support"] == 0
    assert pc["neutro"]["precision"] == 0.0
    assert pc["neutro"]["recall"] == 0.0
    assert pc["neutro"]["f1"] == 0.0
    assert pc["negativo"]["support"] == 0
    assert n_por_classe(y_true) == {"positivo": 4, "neutro": 0, "negativo": 0}


def test_vetores_desalinhados_sao_recusados():
    """Métrica de vetores desalinhados fabrica número (T-03D-03) — recusa."""
    with pytest.raises(ValueError, match="tamanhos divergentes"):
        avaliar(["positivo", "neutro"], ["positivo"])


# --- (f) predicoes_llm_zeroshot: join com identidade afirmada ---------------------------


def _monta_mundo_ladder(paths, duplicar=False, perder_par=False, fora_held=False):
    """Mundo sintético mínimo: gold (3 com classe + 1 sem_classe) + cache
    silver na fatia held-out. Nenhum parquet real é tocado."""
    gold = [
        {"mention_id": "g1", "match_id": HELD, "label": "positivo", "dificil": True},
        {"mention_id": "g2", "match_id": HELD, "label": "neutro", "dificil": False},
        {"mention_id": "g3", "match_id": HELD, "label": "negativo", "dificil": True},
        {"mention_id": "g4", "match_id": HELD, "label": "sem_classe", "dificil": False},
    ]
    silver = [
        {"mention_id": "g1", "match_id": HELD, "model_id": MODEL_ID,
         "prompt_version": PROMPT_VERSION, "label": "positivo"},
        {"mention_id": "g2", "match_id": HELD, "model_id": MODEL_ID,
         "prompt_version": PROMPT_VERSION, "label": "neutro"},
        {"mention_id": "g3", "match_id": HELD, "model_id": MODEL_ID,
         "prompt_version": PROMPT_VERSION, "label": "sem_classe"},
        {"mention_id": "g4", "match_id": HELD, "model_id": MODEL_ID,
         "prompt_version": PROMPT_VERSION, "label": "sem_classe"},
    ]
    if fora_held:
        # predição v4 FORA do held-out NUNCA entra no join (restrição Santos)
        silver.append({"mention_id": "g1", "match_id": FORA_HELD,
                       "model_id": MODEL_ID, "prompt_version": PROMPT_VERSION,
                       "label": "negativo"})
    if duplicar:
        silver.append(dict(silver[0]))  # mention_id duplicado na fatia held-out
    if perder_par:
        silver = [r for r in silver if r["mention_id"] != "g3"]
    paths.data_gold.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(gold).to_parquet(paths.data_gold / "gold_set.parquet")
    silver_dir = paths.data_gold / "silver"
    silver_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(silver).to_parquet(silver_dir / "silver_labels.parquet")


def test_predicoes_llm_zeroshot_join_fecha_e_devolve_alinhado(paths):
    """Caminho feliz sintético: join fecha (3/3), tupla ÚNICA, vetores
    alinhados por mention_id e flags dificil do gold no meta."""
    _monta_mundo_ladder(paths)
    y_true, y_pred, meta = predicoes_llm_zeroshot(paths, escopo_esperado=3)
    assert y_true == ["positivo", "neutro", "negativo"]  # ordem estável por mention_id
    assert y_pred == ["positivo", "neutro", "sem_classe"]
    assert meta["tupla"] == {"model_id": MODEL_ID, "prompt_version": PROMPT_VERSION}
    assert meta["n_pares"] == 3
    assert meta["flags_dificil"] == [True, False, True]


def test_predicoes_llm_zeroshot_recusa_mention_id_duplicado(paths):
    """Join com mention_id duplicado → ValueError citando o id; NENHUM
    número sai de um join desalinhado (T-03D-03)."""
    _monta_mundo_ladder(paths, duplicar=True)
    with pytest.raises(ValueError, match="duplicad"):
        predicoes_llm_zeroshot(paths, escopo_esperado=3)


def test_predicoes_llm_zeroshot_recusa_join_que_nao_fecha(paths):
    """Menção do gold com classe sem predição no cache → ValueError (T-02C-01)."""
    _monta_mundo_ladder(paths, perder_par=True)
    with pytest.raises(ValueError, match="join não fecha"):
        predicoes_llm_zeroshot(paths, escopo_esperado=3)


def test_predicoes_llm_zeroshot_restringe_ao_held_out(paths):
    """Linha do silver FORA do held-out não entra no join (constante ÚNICA
    HELD_OUT_MATCH_IDS — nunca lista paralela de partidas Santos)."""
    _monta_mundo_ladder(paths, fora_held=True)
    y_true, y_pred, meta = predicoes_llm_zeroshot(paths, escopo_esperado=3)
    assert meta["n_silver_held_out"] == 4  # a linha fantasma ficou fora
    assert y_pred == ["positivo", "neutro", "sem_classe"]


def test_predicoes_llm_zeroshot_sem_gold_exit_file_not_found(paths):
    """Gold ausente → FileNotFoundError (o CLI converte em exit 2)."""
    with pytest.raises(FileNotFoundError):
        predicoes_llm_zeroshot(paths)


# --- (g/h) relatorio_degrau: fatia dificil sempre junto + anti-clobber ------------------


def test_fatia_dificil_calculada_so_sobre_as_linhas_com_flag(paths):
    """Fatia dificil do relatório: n = linhas com flag (2), n_com_classe = as
    avaliáveis dentro dela (1 — sem_classe nunca pontua), métricas SÓ sobre
    as avaliáveis (macro_f1 = 1/3: um único par, positivo→positivo)."""
    y_true = ["positivo", "neutro", "sem_classe", "negativo"]
    y_pred = ["positivo", "positivo", "negativo", "negativo"]
    rep = relatorio_degrau(
        "degrau-teste", y_true, y_pred, paths,
        gold_flags=[True, False, True, False],
    )
    fatia = rep["fatia_dificil"]
    assert fatia["n"] == 2
    assert fatia["n_com_classe"] == 1
    assert fatia["macro_f1"] == pytest.approx(1 / 3)
    # o escopo COMPLETO segue nas 3 linhas com classe (sem_classe fora, D-21)
    assert rep["n"] == 3
    assert rep["n_pred_sem_classe"] == 0


def test_relatorio_degrau_sem_gold_flags_e_recusado(paths):
    """Relatório sem fatia não fecha o contrato do schema (T-04A-03)."""
    with pytest.raises(ValueError, match="gold_flags"):
        relatorio_degrau(
            "degrau-teste", ["positivo"], ["positivo"], paths, gold_flags=None
        )


def test_fatia_n_carrega_o_gold_inteiro_quando_informado(paths):
    """`n_dificil_gold` (contagem no gold INTEIRO — 257 reais, incluindo as
    sem_classe) vai para fatia.n; `n_com_classe` fica com as avaliáveis (1);
    contagem menor que a fatia alinhada é RECUSADA (tabelas diferentes)."""
    y_true = ["positivo", "neutro", "sem_classe", "negativo"]
    y_pred = ["positivo", "positivo", "negativo", "negativo"]
    rep = relatorio_degrau(
        "degrau-teste", y_true, y_pred, paths,
        gold_flags=[True, False, True, False],
        n_dificil_gold=3,
    )
    assert rep["fatia_dificil"]["n"] == 3
    assert rep["fatia_dificil"]["n_com_classe"] == 1
    assert rep["fatia_dificil"]["macro_f1"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="tabelas diferentes"):
        relatorio_degrau(
            "degrau-teste", y_true, y_pred, paths,
            gold_flags=[True, True, True, True],
            n_dificil_gold=2,
        )


def test_relatorio_degrau_grava_json_legivel_com_contrato(paths):
    """JSON legível com gerado_em/n/macro_f1/por_classe/matriz/fatia_dificil
    e n ao lado de cada classe (mold kappa_report)."""
    y_true = ["positivo", "neutro", "negativo", "positivo"]
    y_pred = ["positivo", "neutro", "negativo", "sem_classe"]
    rep = relatorio_degrau(
        "llm-zeroshot", y_true, y_pred, paths,
        tupla={"model_id": MODEL_ID, "prompt_version": PROMPT_VERSION},
        gold_flags=[True, False, False, True],
    )
    caminho = (
        paths.logs_cost.parent / "audit"
        / f"ladder-llm-zeroshot-{MODEL_ID.replace('/', '-')}@{PROMPT_VERSION}.json"
    )
    assert caminho.exists()
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    assert dados["gerado_em"] and dados["gerado_em"].endswith("Z")
    assert dados["n"] == 4
    # sem_classe-predito sobre a 4ª linha (positivo) = FN da classe:
    # macro_f1 = (2/3 + 1.0 + 1.0) / 3 = 8/9
    assert dados["macro_f1"] == pytest.approx(8 / 9)
    assert len(dados["matriz"]) == 3
    assert dados["n_por_classe"]["positivo"] == 2
    assert dados["distribuicao_pred"] == {
        "positivo": 1, "neutro": 1, "negativo": 1, "sem_classe": 1,
    }
    assert dados["n_pred_sem_classe"] == 1
    assert dados["fatia_dificil"]["n"] == 2
    assert dados["tupla"] == {"model_id": MODEL_ID, "prompt_version": PROMPT_VERSION}
    # o caminho relativo vai no dict DEVOLvido (mold kappa.py:236-241 — o
    # JSON do disco é a verdade de métricas; o caminho é para o stdout)
    assert "relatorio" in rep


def test_relatorio_degrau_anti_clobber_por_tupla(paths):
    """Mesmo nome + mesma tupla → mesmo caminho (degrau idêntico sobrescreve);
    tupla divergente → nome DISTINTO (mold kappa.py:224-233, T-03D-02)."""
    y_true = ["positivo", "neutro", "negativo"]
    y_pred = ["positivo", "neutro", "negativo"]
    flags = [True, True, True]
    r1 = relatorio_degrau(
        "llm-zeroshot", y_true, y_pred, paths,
        tupla={"model_id": MODEL_ID, "prompt_version": PROMPT_VERSION},
        gold_flags=flags,
    )
    r2 = relatorio_degrau(
        "llm-zeroshot", y_true, y_pred, paths,
        tupla={"model_id": MODEL_ID, "prompt_version": PROMPT_VERSION},
        gold_flags=flags,
    )
    r3 = relatorio_degrau(
        "llm-zeroshot", y_true, y_pred, paths,
        tupla={"model_id": "outro/model", "prompt_version": "v5"},
        gold_flags=flags,
    )
    assert Path(r1["relatorio"]) == Path(r2["relatorio"])
    assert Path(r1["relatorio"]) != Path(r3["relatorio"])
    arquivos = sorted((paths.logs_cost.parent / "audit").glob("ladder-*.json"))
    assert len(arquivos) == 2


# --- entry point -------------------------------------------------------------------------


def test_entry_point_termometro_ladder_registrado_no_pyproject():
    """Entry point [project.scripts] termometro-ladder registrado (mold kappa)."""
    texto = (PROJ_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "termometro-ladder" in texto
