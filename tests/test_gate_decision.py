"""Gerador do pacote de decisão D-35 (03-04): docs/evidence/fase3-gate-kappa.md.

Contratos pinados aqui (mold generate_heldout_decision.py — T-02E-01):

- o markdown é GERADO POR SCRIPT: todas as células vêm dos JSONs de auditoria
  (kappa-piloto-*.json, silver-run-*.json) e dos parquets do gold — nenhuma
  célula digitada à mão;
- NENHUM acesso de rede: o script não importa clientes HTTP — os preços da
  tabela de candidatos são ESTÁTICOS com fonte e data citadas;
- discordâncias reais (join gold×silver por mention_id) ordenadas por
  confidence CRESCENTE do LLM (menos confiável = aparentemente mais difícil
  primeiro), máximo 20;
- identidade estrutural: o join recalculado TEM que fechar com o n_pares do
  κ report (contagens CITADAS, nunca recomputadas de forma divergente) e as
  discordâncias somam <= total de pares — violação → ValueError e NENHUM
  arquivo gravado (T-02C-01);
- idempotente: mesmos insumos → mesmo documento (decided=None);
- seção de decisão com marcador AGUARDANDO DECISÃO DO DONO até o registro
  (--decide preenche DECIDIDO com data + justificativa verbatim);
- trilha sha12 de cada insumo.
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): padrão do repo.
os.environ.setdefault("PYTHONUTF8", "1")

import importlib.util  # noqa: E402  (após o setdefault de PYTHONUTF8)
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from termometro.annotation_app.sampling import HELD_OUT_MATCH_IDS  # noqa: E402

PROJ_ROOT = Path(__file__).parents[1]
SCRIPT = PROJ_ROOT / "scripts" / "generate_gate_decision.py"


def _carrega_modulo():
    """Importa o script por caminho (scripts/ não é pacote — mold nenhum;
    FileNotFoundError/AUSÊNCIA do arquivo é o RED esperado deste teste)."""
    spec = importlib.util.spec_from_file_location("generate_gate_decision", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MODEL_ID = "fake/model"
MODEL_VERSION = "fake-model-1"
PV = "v2"
MIDA = sorted(HELD_OUT_MATCH_IDS)[0]
MVOLTA = sorted(HELD_OUT_MATCH_IDS)[1]


def _kappa_report(n_pares=6, kc=None):
    return {
        "nome": "piloto",
        "gerado_em": "2026-09-24T03:00:00Z",
        "tupla": {"model_id": MODEL_ID, "model_version": MODEL_VERSION,
                  "prompt_version": PV},
        "template_sha256": "a" * 64,
        "n_pares": n_pares,
        "kappa_global": 0.5,
        "kappa_por_classe": kc or {
            "positivo": 0.4, "neutro": 0.7, "negativo": 0.4,
        },
        "n_por_classe": {
            "positivo": {"lado_a": 2, "lado_b": 2},
            "neutro": {"lado_a": 2, "lado_b": 2},
            "negativo": {"lado_a": 2, "lado_b": 2},
        },
        "limiar": 0.75,
        "passou": False,
        "alinhamento": {"held_out_match_ids": sorted(HELD_OUT_MATCH_IDS)},
    }


def _silver_row(mention_id, match_id, label, confidence=0.9):
    return {
        "mention_id": mention_id, "match_id": match_id, "source": "x",
        "model_id": MODEL_ID, "prompt_version": PV, "label": label,
        "confidence": confidence, "justificativa": "", "custo_usd": 0.000015,
        "ts": "2026-09-24T03:00:00Z", "truncado": False,
    }


def _monta_insumos(tmp_path, n_pares=6, discordar=("m001", "m004"),
                   confidences=None):
    """Insumos mínimos: κ report + runs + cache silver + gold + manifest —
    o join gold×silver fecha com n_pares; `discordar` diverge o gold."""
    audit = tmp_path / "logs" / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    gold_dir = tmp_path / "data" / "gold"
    gold_dir.mkdir(parents=True, exist_ok=True)

    rep = _kappa_report(n_pares=n_pares)
    kappa_path = audit / f"kappa-piloto-{MODEL_ID.replace('/', '-')}@{PV}.json"
    kappa_path.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")

    runs = [
        {"run_id": f"run{j}", "match_id": m, "source": s,
         "tupla": {"model_id": MODEL_ID, "model_version": MODEL_VERSION,
                   "prompt_version": PV, "transport": "decisions"},
         "stages": {"total": 4 if j == 0 else 2, "rotuladas": 4 if j == 0 else 2,
                    "pendentes": 0, "sem_classe": 0},
         "chamadas": {"miss": 4 if j == 0 else 2, "hit": 0,
                      "custo_total_usd": 0.00006}}
        for j, (m, s) in enumerate([(MIDA, "x"), (MVOLTA, "instagram")])
    ]
    for r in runs:
        (audit / f"silver-run-{r['run_id']}.json").write_text(
            json.dumps(r, ensure_ascii=False), encoding="utf-8"
        )

    rotulos_ciclo = ["positivo", "neutro", "negativo"]
    match_ciclo = [MIDA] * 4 + [MVOLTA] * 2
    invercao = {"positivo": "negativo", "negativo": "positivo",
                "neutro": "positivo"}
    silver, gold, man = [], [], []
    for i in range(n_pares):
        mid = f"m{i:03d}"
        conf = (confidences or {}).get(mid, 0.5 + i * 0.05)
        rotulo = rotulos_ciclo[i % len(rotulos_ciclo)]
        match_id = match_ciclo[i % len(match_ciclo)]
        silver.append(_silver_row(mid, match_id, rotulo, conf))
        gl = invercao[rotulo] if mid in discordar else rotulo
        gold.append({"mention_id": mid, "passada": 1, "label": gl,
                     "nota_duvida": None,
                     "annotated_at": "2026-09-20T12:00:00Z", "seed_ordem": i})
        texto = f"comentario sobre o jogador numero {i}"
        start = texto.index("jogador")
        man.append({
            "mention_id": mid, "match_id": match_id, "source": "x",
            "player_slug": "jogador-teste", "text_original": texto,
            "spans": [[start, start + len("jogador")]],
        })
    # escapes que NÃO entram no κ mas existem no cache/gold reais (D-21 e
    # escape D-20): o join do gerador tem que filtrar sem_classe dos DOIS
    # lados — senão o join recalculado diverge do n_pares do κ report
    silver.append(_silver_row("mSC0", MIDA, "sem_classe"))
    silver.append(_silver_row("mSC1", MVOLTA, "positivo"))
    gold.append({"mention_id": "mSC0", "passada": 1, "label": "sem_classe",
                 "nota_duvida": None,
                 "annotated_at": "2026-09-20T12:00:00Z", "seed_ordem": 900})
    gold.append({"mention_id": "mSC1", "passada": 1, "label": "sem_classe",
                 "nota_duvida": None,
                 "annotated_at": "2026-09-20T12:00:00Z", "seed_ordem": 901})
    for extra_mid, extra_match in (("mSC0", MIDA), ("mSC1", MVOLTA)):
        man.append({
            "mention_id": extra_mid, "match_id": extra_match, "source": "x",
            "player_slug": "jogador-teste",
            "text_original": "comentario sobre o jogador extra",
            "spans": [[20, 27]],
        })
    (gold_dir / "silver").mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(silver).to_parquet(
        gold_dir / "silver" / "silver_labels.parquet"
    )
    pd.DataFrame.from_records(gold).to_parquet(
        gold_dir / "gold_annotations.parquet"
    )
    pd.DataFrame.from_records(man).to_parquet(
        gold_dir / "gold_manifest.parquet"
    )
    return kappa_path


def test_gera_pacote_com_todas_as_secoes(tmp_path):
    """Pacote completo: κ por classe com n e limiar, discordâncias reais,
    candidatos com preço+fonte+data, trilha sha12 e marcador AGUARDANDO."""
    mod = _carrega_modulo()
    kappa_path = _monta_insumos(tmp_path)
    out = mod.gerar(root=tmp_path, kappa_path=kappa_path)
    texto = out.read_text(encoding="utf-8")
    assert out.name == "fase3-gate-kappa.md"
    assert "0.75" in texto  # limiar citado
    assert "kappa_por_classe" not in texto  # células CITADAS em tabela, não chave crua
    assert "m001" in texto and "m004" in texto  # discordâncias reais listadas
    assert "m000" not in texto.split("## 3")[1].split("## 4")[0]  # concordantes fora
    assert "google/gemini-2.5-flash-lite" in texto
    assert "US$0.10" in texto and "US$0.40" in texto  # preço estático do fallback
    assert "US$0.30" in texto and "US$2.50" in texto  # preço do upgrade
    assert "2026-09-18" in texto  # fonte+data da consulta de preços
    assert "AGUARDANDO DECISÃO DO DONO" in texto
    assert "sha256 (12)" in texto  # trilha de insumos


def test_discordancias_ordenadas_por_confidence_crescente(tmp_path):
    """Menor confidence do LLM primeiro (dificuldade aparente)."""
    mod = _carrega_modulo()
    kappa_path = _monta_insumos(
        tmp_path,
        discordar=("m000", "m001", "m002"),
        confidences={"m000": 0.9, "m001": 0.1, "m002": 0.5},
    )
    out = mod.gerar(root=tmp_path, kappa_path=kappa_path)
    sec = out.read_text(encoding="utf-8").split("## 3")[1].split("## 4")[0]
    assert sec.index("m001") < sec.index("m002") < sec.index("m000")


def test_maximo_20_discordancias(tmp_path):
    """25 discordâncias → o pacote lista 20 e DIZ o total (nada escondido)."""
    mod = _carrega_modulo()
    n = 25
    todos = tuple(f"m{i:03d}" for i in range(n))
    kappa_path = _monta_insumos(tmp_path, n_pares=n, discordar=todos)
    out = mod.gerar(root=tmp_path, kappa_path=kappa_path)
    texto = out.read_text(encoding="utf-8")
    assert "20" in texto and f"{n}" in texto  # "20 de 25 discordâncias"


def test_identidade_violada_valueerror_sem_arquivo(tmp_path):
    """n_pares do κ report divergente do join recalculado → ValueError e
    NENHUM arquivo gravado (contagens CITADAS, nunca divergentes)."""
    mod = _carrega_modulo()
    kappa_path = _monta_insumos(tmp_path, n_pares=6)
    rep = json.loads(kappa_path.read_text(encoding="utf-8"))
    rep["n_pares"] = 7  # diverge do join real (6)
    kappa_path.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    out_esp = tmp_path / "docs" / "evidence" / "fase3-gate-kappa.md"
    with pytest.raises(ValueError, match="n_pares"):
        mod.gerar(root=tmp_path, kappa_path=kappa_path)
    assert not out_esp.exists()


def test_idempotencia_mesmos_insumos_mesmo_documento(tmp_path):
    """Regenerar com os mesmos insumos produz o MESMO documento."""
    mod = _carrega_modulo()
    kappa_path = _monta_insumos(tmp_path)
    t1 = mod.gerar(root=tmp_path, kappa_path=kappa_path).read_text(encoding="utf-8")
    t2 = mod.gerar(root=tmp_path, kappa_path=kappa_path).read_text(encoding="utf-8")
    assert t1 == t2


def test_decide_registra_decidido_com_data_e_justificativa(tmp_path):
    """--decide → marcador DECIDIDO com data e justificativa verbatim do dono;
    a tupla que segue no corpus é NOMEADA no DECIDIDO (a tupla gateada do κ
    report — nenhuma célula digitada à mão); sem AGUARDANDO remanescente na
    seção de decisão."""
    mod = _carrega_modulo()
    kappa_path = _monta_insumos(tmp_path)
    out = mod.gerar(
        root=tmp_path,
        kappa_path=kappa_path,
        decided={
            "opcao": "novo-prompt-version",
            "justificativa": "κ negativo abaixo do limiar; revisar few-shots",
            "data": "2026-09-25",
        },
    )
    texto = out.read_text(encoding="utf-8")
    assert "DECIDIDO" in texto
    assert "novo-prompt-version" in texto
    assert "κ negativo abaixo do limiar; revisar few-shots" in texto
    assert "2026-09-25" in texto
    # O DECIDIDO nomeia a tupla que segue (model_id @ prompt_version do report)
    assert "Tupla que segue no corpus" in texto
    assert f"`{MODEL_ID}` @ `{PV}`" in texto


def test_sem_kappa_report_valueerror(tmp_path):
    """Sem kappa-piloto-*.json e sem --kappa-report → ValueError legível."""
    mod = _carrega_modulo()
    (tmp_path / "logs" / "audit").mkdir(parents=True)
    with pytest.raises(ValueError, match="kappa-piloto"):
        mod.gerar(root=tmp_path)


def test_script_offline_sem_clientes_http():
    """O gerador NUNCA chama rede: sem requests/httpx no texto do script e os
    preços dos candidatos são constantes estáticas com fonte+data."""
    texto = SCRIPT.read_text(encoding="utf-8")
    assert "requests" not in texto and "httpx" not in texto
    assert "urllib" not in texto
