"""Gerador do relatório final da Fase 3 (03-06): fase3-rotulagem.md +
silver-distribuicao.json + emenda dupla D-28 preenchida.

Contratos pinados aqui (mold test_gate_decision.py — T-02E-01/T-03F-01):

- o markdown é GERADO POR SCRIPT: todas as células vêm dos artefatos
  (kappa-intra.json, kappa-piloto-*.json, kappa-auditoria-*.json,
  gold_set.parquet, gold_annotations.parquet, silver_labels.parquet,
  annotator-runs.jsonl) — nenhuma célula digitada à mão;
- NENHUM acesso de rede: o script não importa cliente HTTP;
- identidade afirmada antes de gravar (T-02C-01): fatia de treino
  total == com_classe + sem_classe; contabilidade global do cache
  total_cache == gold_pilotado + treino; fatia piloto do cache == gold_set
  (join 1:1 com o manifest); violação → ValueError e NENHUM arquivo escrito;
- warning do neutro (Pitfall 10): limiar 70% + veredito embutidos no JSON
  (mold pilot_yield) — com os números REAIS o warning NÃO dispara e a
  dominância medida (negativo ~58%) é a que o relatório cita;
- emenda dupla D-28: os marcadores <!-- D-28-NUM:<campo> --> de
  REQUIREMENTS.md (RIGOR-02) e protocolo-gold.md (§5/§7) são preenchidos
  pelo MESMO script a partir dos MESMOS artefatos (T-03F-02) — o teste
  afirma que NENHUM marcador sobra e que os DOIS documentos dizem a MESMA
  identidade (nunca divergem); preenchimento idempotente;
- κ da fatia difícil (D-29): recomputado de artefato (gold p1 × silver
  piloto nas linhas dificil do gold_set) com as MESMAS funções do módulo
  kappa — nenhuma implementação paralela de métrica;
- idempotente: mesmos insumos → mesmos bytes (nenhum relógio de parede no
  documento — as datas citadas são as dos próprios artefatos).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): padrão do repo.
os.environ.setdefault("PYTHONUTF8", "1")

import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

PROJ_ROOT = Path(__file__).parents[1]
SCRIPT = PROJ_ROOT / "scripts" / "generate_fase3_rotulagem.py"

MODEL_ID = "fake/model"
MODEL_VERSION = "fake-model-1"
PV = "v2"
MIDA = "2026-09-09-sulamericana-santos-fora"
MVOLTA = "2026-09-16-sulamericana-santos-casa"
MTREINO = "2026-09-12-brasileirao-fluminense-casa"
CLASSES = ("positivo", "neutro", "negativo")

# Treino da fixture ESPELHA a identidade real do plano: 389 = 374 + 15 —
# as asserções batem os números do verify verbatim do 03-06.
TREINO_TOTAL, TREINO_COM, TREINO_SEM = 389, 374, 15

TEXTO_REQ = """# Requisitos

- [x] **RIGOR-02**: Gold set manual de 300–500 comentários de partidas held-out, anotado às cegas
  > **Emenda D-28 (registro 03-06):** o alvo "300–500" conta MENÇÕES julgadas desde a D-28. Gold materializado (união D-37): <!-- D-28-NUM:gold_total --> menções julgadas = <!-- D-28-NUM:gold_com_classe --> com classe + <!-- D-28-NUM:gold_sem_classe --> sem_classe (<!-- D-28-NUM:sem_classe_flag --> D-21 + <!-- D-28-NUM:sem_classe_ambiguous --> D-36/B) — ida: <!-- D-28-NUM:ida_total --> = <!-- D-28-NUM:ida_pont --> + <!-- D-28-NUM:ida_sem -->; volta: <!-- D-28-NUM:volta_total --> = <!-- D-28-NUM:volta_pont --> + <!-- D-28-NUM:volta_sem -->. Fatia difícil: <!-- D-28-NUM:dificil_total --> = <!-- D-28-NUM:dificil_pct -->%.
"""

TEXTO_PROTOCOLO = """# Protocolo do Gold Set

## 5. Decisão

### Emenda D-28 (registro 03-06)

Gold materializado: **<!-- D-28-NUM:gold_total --> menções julgadas = <!-- D-28-NUM:gold_com_classe --> com classe + <!-- D-28-NUM:gold_sem_classe --> sem_classe**. Ida Santos-fora: <!-- D-28-NUM:ida_total --> = <!-- D-28-NUM:ida_pont --> + <!-- D-28-NUM:ida_sem -->; volta Santos-casa: <!-- D-28-NUM:volta_total --> = <!-- D-28-NUM:volta_pont --> + <!-- D-28-NUM:volta_sem -->. Fatia difícil: <!-- D-28-NUM:dificil_total --> = <!-- D-28-NUM:dificil_pct -->%.

## 7. Casos difíceis

**Nota D-29 (registro 03-06):** proporção real de artefato: <!-- D-28-NUM:dificil_total --> menções difíceis em <!-- D-28-NUM:gold_total --> (<!-- D-28-NUM:dificil_pct -->%).
"""


def _carrega_modulo():
    """Importa o script por caminho (scripts/ não é pacote)."""
    spec = importlib.util.spec_from_file_location("generate_fase3_rotulagem", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gold_set_row(mid, match_id, source, label, *, ambiguous=False,
                  nao_pontuavel=False, dificil=False):
    return {
        "mention_id": mid,
        "comment_id": f"c-{mid}",
        "match_id": match_id,
        "source": source,
        "player_slug": "jogador-teste",
        "label": label,
        "ambiguous": ambiguous,
        "nao_pontuavel": nao_pontuavel,
        "dificil": dificil,
        "spans": [[0, 5]],
        "text_original": "texto do comentário",
    }


def _silver_row(mention_id, match_id, label, confidence=0.9):
    return {
        "mention_id": mention_id,
        "match_id": match_id,
        "source": "x",
        "model_id": MODEL_ID,
        "prompt_version": PV,
        "label": label,
        "confidence": confidence,
        "justificativa": "",
        "custo_usd": 0.000015,
        "ts": "2026-09-24T03:00:00Z",
        "truncado": False,
    }


def _monta_insumos(tmp_path, labels_treino=None):
    """Mundo mínimo do gerador: gold_set (12 = 8 com classe + 4 sem_classe:
    3 nao_pontuáveis D-21 + 1 escape ambiguous D-36/B), annotations das duas
    passadas, cache silver (piloto 12 + treino 389 = 374 + 15), os três κ
    JSONs, o ledger de custo e os DOIS documentos da emenda com marcadores."""
    audit = tmp_path / "logs" / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    (tmp_path / "logs" / "cost").mkdir(parents=True, exist_ok=True)
    gold_dir = tmp_path / "data" / "gold"
    gold_dir.mkdir(parents=True, exist_ok=True)
    (gold_dir / "silver").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".planning").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs" / "anotacao").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs" / "evidence").mkdir(parents=True, exist_ok=True)

    # --- gold_set: ida 8 (6 pont + 2 nao_pont) + volta 4 (3 pont + 1 nao_pont)
    # pontuáveis: 7 com classe + 1 escape ambiguous (sem_classe, D-36/B)
    rotulos = iter(CLASSES * 3)
    gold, ann, silver, esc = [], [], [], {"amb": None}
    n_com = 0
    for i in range(8):  # ida
        mid = f"ida{i:03d}"
        if i in (6, 7):
            label, np_, amb = "sem_classe", True, False  # D-21
        else:
            label, np_, amb = next(rotulos), False, False
            n_com += 1
        gold.append(_gold_set_row(mid, MIDA, "x", label, ambiguous=amb,
                                  nao_pontuavel=np_, dificil=i % 2 == 0))
        ann.append({"mention_id": mid, "passada": 1, "label": label,
                    "nota_duvida": None,
                    "annotated_at": "2026-09-21T21:00:00Z", "seed_ordem": i})
        silver.append(_silver_row(mid, MIDA, label))
    for i in range(4):  # volta
        mid = f"vol{i:03d}"
        if i == 3:
            label, np_, amb = "sem_classe", True, False  # D-21
        elif i == 2:
            label, np_, amb = "sem_classe", False, True  # escape D-36/B
            esc["amb"] = mid
        else:
            label, np_, amb = next(rotulos), False, False
            n_com += 1
        gold.append(_gold_set_row(mid, MVOLTA, "instagram", label, ambiguous=amb,
                                  nao_pontuavel=np_, dificil=i % 2 == 0))
        ann.append({"mention_id": mid, "passada": 1, "label": label,
                    "nota_duvida": None,
                    "annotated_at": "2026-09-23T22:00:00Z", "seed_ordem": 10 + i})
        silver.append(_silver_row(mid, MVOLTA, label))
    # 2ª passada (subconjunto): 2 menções re-anotadas 10 dias depois
    for j, mid in enumerate(("ida000", "vol000")):
        ann.append({"mention_id": mid, "passada": 2, "label": "positivo",
                    "nota_duvida": None,
                    "annotated_at": "2026-10-01T12:00:00Z", "seed_ordem": 50 + j})
    gs = pd.DataFrame.from_records(gold)
    gs.to_parquet(gold_dir / "gold_set.parquet")
    pd.DataFrame.from_records(ann).to_parquet(gold_dir / "gold_annotations.parquet")

    # --- cache silver: piloto (12 = gold_set inteiro) + treino 389 = 374 + 15
    base = [l for l in (CLASSES * 200)][:TREINO_COM]  # ciclo balanceado
    if labels_treino is not None:
        base = labels_treino
    assert len(base) == TREINO_COM
    for i, label in enumerate(base):
        silver.append(_silver_row(f"tre{i:04d}", MTREINO, label))
    for i in range(TREINO_SEM):
        silver.append(_silver_row(f"treSC{i:03d}", MTREINO, "sem_classe"))
    pd.DataFrame.from_records(silver).to_parquet(
        gold_dir / "silver" / "silver_labels.parquet"
    )

    # --- κ intra (03-06): intervalo no topo + limitação + avisos
    (audit / "kappa-intra.json").write_text(json.dumps({
        "nome": "intra", "gerado_em": "2026-09-29T21:00:00Z", "tupla": None,
        "template_sha256": "b" * 64, "n_pares": 2, "kappa_global": 0.75,
        "kappa_por_classe": {"positivo": 1.0, "neutro": 0.0, "negativo": 1.0},
        "n_por_classe": {c: {"lado_a": 1, "lado_b": 1} for c in CLASSES},
        "limiar": 0.75, "passou": True,
        "alinhamento": {"passada2": 2, "intervalo_dias": {"min": 10.0, "max": 10.0}},
        "intervalo_dias": 10.0,
        "limitacao": "projeto individual; κ intra-anotador (test-retest) — McHugh 2012",
        "avisos": [],
    }, ensure_ascii=False), encoding="utf-8")

    # --- κ piloto + κ auditoria (tupla congelada da fixture)
    piloto = {
        "nome": "piloto", "gerado_em": "2026-09-24T13:00:00Z",
        "tupla": {"model_id": MODEL_ID, "model_version": MODEL_VERSION,
                  "prompt_version": PV},
        "template_sha256": "a" * 64, "n_pares": 8, "kappa_global": 0.5414,
        "kappa_por_classe": {"positivo": 0.56, "neutro": 0.37, "negativo": 0.62},
        "n_por_classe": {c: {"lado_a": 3, "lado_b": 3} for c in CLASSES},
        "limiar": 0.75, "passou": False,
    }
    (audit / f"kappa-piloto-{MODEL_ID.replace('/', '-')}@{PV}.json").write_text(
        json.dumps(piloto, ensure_ascii=False), encoding="utf-8")
    auditoria = dict(piloto, nome="auditoria", gerado_em="2026-09-29T19:48:05Z",
                     n_pares=150, kappa_global=0.75,
                     kappa_por_classe={"positivo": 0.7429, "neutro": 0.6809,
                                       "negativo": 0.8218},
                     alinhamento={"confirmar": 125, "corrigir": 25})
    (audit / f"kappa-auditoria-{MODEL_ID.replace('/', '-')}@{PV}.json").write_text(
        json.dumps(auditoria, ensure_ascii=False), encoding="utf-8")

    # --- ledger de custo (soma por run_id)
    with (tmp_path / "logs" / "cost" / "annotator-runs.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for rid, custo in (("run_aaa", 0.004), ("run_bbb", 0.001), ("run_aaa", 0.0005)):
            f.write(json.dumps({"run_id": rid, "cost_usd": custo,
                                "mention_id": "x", "model_id": MODEL_ID,
                                "prompt_version": PV, "ts": "2026-09-24T03:00:00Z"},
                               ensure_ascii=False) + "\n")

    (tmp_path / ".planning" / "REQUIREMENTS.md").write_text(
        TEXTO_REQ, encoding="utf-8")
    (tmp_path / "docs" / "anotacao" / "protocolo-gold.md").write_text(
        TEXTO_PROTOCOLO, encoding="utf-8")
    return esc


IDENTIDADE = re.compile(
    r"(\d+) menções julgadas = (\d+) com classe \+ (\d+) sem_classe"
)


# --- distribuição do silver (fatia de treino) ---------------------------------------


def test_distribuicao_identidade_da_fatia_de_treino(tmp_path):
    """389 == 374 + 15 na fatia de TREINO (match_id ∉ HELD_OUT) — a identidade
    do verify verbatim do plano, afirmada no JSON antes de qualquer uso."""
    mod = _carrega_modulo()
    _monta_insumos(tmp_path)
    mod.gerar(root=tmp_path)
    d = json.loads(
        (tmp_path / "logs" / "audit" / "silver-distribuicao.json").read_text(
            encoding="utf-8")
    )
    assert d["total"] == TREINO_TOTAL
    assert d["com_classe"] == TREINO_COM
    assert d["sem_classe"] == TREINO_SEM
    assert d["total"] == d["com_classe"] + d["sem_classe"]
    assert sum(d["n_por_classe"].values()) == TREINO_COM
    assert 0.0 <= d["share_neutro"] <= 1.0
    assert d["escopo"].startswith("fatia de TREINO")


def test_contabilidade_global_do_cache(tmp_path):
    """total_cache == gold_pilotado + treino (1096 == 707 + 389 na escala
    real; 401 == 12 + 389 na fixture) e a fatia piloto do cache é EXATAMENTE
    o gold_set (join 1:1 com o manifest julgado)."""
    mod = _carrega_modulo()
    _monta_insumos(tmp_path)
    mod.gerar(root=tmp_path)
    d = json.loads(
        (tmp_path / "logs" / "audit" / "silver-distribuicao.json").read_text(
            encoding="utf-8")
    )
    assert d["gold_pilotado"] == 12
    assert d["total_cache"] == 401 == d["gold_pilotado"] + d["total"]


def test_warning_neutro_nao_dispara_no_ciclo_balanceado(tmp_path):
    """Mold pilot_yield: o JSON carrega limiar + veredito; com o ciclo
    balanceado (~33% neutro) o warning NÃO dispara."""
    mod = _carrega_modulo()
    _monta_insumos(tmp_path)
    mod.gerar(root=tmp_path)
    d = json.loads(
        (tmp_path / "logs" / "audit" / "silver-distribuicao.json").read_text(
            encoding="utf-8")
    )
    assert d["warning_neutro"]["limiar"] == 0.70
    assert d["warning_neutro"]["disparado"] is False


def test_warning_neutro_acima_de_70_dispara(tmp_path):
    """Distribuição dominada pelo neutro (Pitfall 10) → warning disparado
    com o share medido."""
    mod = _carrega_modulo()
    dominado = ["neutro"] * 300 + ["positivo"] * 40 + ["negativo"] * 34
    _monta_insumos(tmp_path, labels_treino=dominado)
    mod.gerar(root=tmp_path)
    d = json.loads(
        (tmp_path / "logs" / "audit" / "silver-distribuicao.json").read_text(
            encoding="utf-8")
    )
    assert d["share_neutro"] > 0.70
    assert d["warning_neutro"]["disparado"] is True
    assert "neutro" in d["warning_neutro"]["veredito"]


def test_dominante_e_citado_quando_nao_e_o_neutro(tmp_path):
    """Com os números reais a dominância é o NEGATIVO — o JSON registra a
    classe dominante medida (o relatório cita, nunca declara)."""
    mod = _carrega_modulo()
    _monta_insumos(tmp_path)
    mod.gerar(root=tmp_path)
    d = json.loads(
        (tmp_path / "logs" / "audit" / "silver-distribuicao.json").read_text(
            encoding="utf-8")
    )
    assert d["dominante"] == max(
        d["share_por_classe"], key=d["share_por_classe"].get
    )


# --- markdown gerado por script ------------------------------------------------------


def test_markdown_gerado_com_todas_as_secoes(tmp_path):
    """O relatório final carrega o marcador de geração e TODAS as seções do
    behavior: gold, κ intra, κ piloto, κ auditoria, custos, distribuição,
    fatia difícil D-29, rebalanceamento (Fase 4) e limitações."""
    mod = _carrega_modulo()
    _monta_insumos(tmp_path)
    out = mod.gerar(root=tmp_path)
    assert out.name == "fase3-rotulagem.md"
    texto = out.read_text(encoding="utf-8")
    assert "GERADO POR SCRIPT" in texto
    assert "D-28-NUM" not in texto  # nenhum marcador vaza para o relatório
    for trecho in (
        "κ intra-rater", "κ piloto", "κ auditoria", "custos", "distribuição",
        "fatia difícil", "rebalanceamento", "Limitações",
        "class-weighted", "Fase 4",
        "projeto individual", "McHugh",
    ):
        assert trecho in texto, f"seção/contéudo ausente: {trecho}"
    # números do gold de artefato (identidade + união D-37 com partidas nomeadas)
    assert "12 menções julgadas" in texto
    assert "8 com classe" in texto and "4 sem_classe" in texto
    assert MIDA in texto and MVOLTA in texto
    # κ da fatia difícil presente com n
    sec_d29 = texto.split("fatia difícil")[1]
    assert "n=" in sec_d29


def test_markdown_deterministico_sem_relogio_de_parede(tmp_path):
    """Mesmos insumos → MESMOS bytes (as datas citadas são as dos artefatos;
    nenhum relógio de parede no documento — idempotência testável)."""
    mod = _carrega_modulo()
    _monta_insumos(tmp_path)
    t1 = mod.gerar(root=tmp_path).read_text(encoding="utf-8")
    t2 = mod.gerar(root=tmp_path).read_text(encoding="utf-8")
    assert t1 == t2


# --- emenda dupla D-28 ---------------------------------------------------------------


def test_emenda_preenchida_sem_marcadores_e_sem_divergencia(tmp_path):
    """Os marcadores D-28-NUM de AMBOS os documentos são preenchidos pelo
    mesmo script; nenhum sobra; os dois dizem a MESMA identidade (T-03F-02)."""
    mod = _carrega_modulo()
    _monta_insumos(tmp_path)
    mod.gerar(root=tmp_path)
    req = (tmp_path / ".planning" / "REQUIREMENTS.md").read_text(encoding="utf-8")
    pro = (tmp_path / "docs" / "anotacao" / "protocolo-gold.md").read_text(
        encoding="utf-8")
    assert "D-28" in req and "D-28" in pro
    for texto in (req, pro):
        assert "D-28-NUM" not in texto
    m_req, m_pro = IDENTIDADE.search(req), IDENTIDADE.search(pro)
    assert m_req and m_pro, "identidade do gold ausente de um dos documentos"
    assert m_req.groups() == m_pro.groups() == ("12", "8", "4")
    # §7 (nota D-29) também recebe número preenchido
    assert "6 menções difíceis em 12" in pro


def test_preenchimento_idempotente_nao_muda_documento_ja_preenchido(tmp_path):
    """Re-executar o gerador sobre documentos JÁ preenchidos é no-op — os
    bytes dos documentos não mudam (o script só preenche marcadores)."""
    mod = _carrega_modulo()
    _monta_insumos(tmp_path)
    mod.gerar(root=tmp_path)
    req1 = (tmp_path / ".planning" / "REQUIREMENTS.md").read_bytes()
    pro1 = (tmp_path / "docs" / "anotacao" / "protocolo-gold.md").read_bytes()
    mod.gerar(root=tmp_path)
    assert (tmp_path / ".planning" / "REQUIREMENTS.md").read_bytes() == req1
    assert (tmp_path / "docs" / "anotacao" / "protocolo-gold.md").read_bytes() == pro1


def test_marcador_desconhecido_valueerror(tmp_path):
    """<!-- D-28-NUM:campo_inexistente --> → ValueError (o script nunca
    inventa número: campo fora do dicionário de artefato é erro, não 0)."""
    mod = _carrega_modulo()
    _monta_insumos(tmp_path)
    req = tmp_path / ".planning" / "REQUIREMENTS.md"
    req.write_text(
        TEXTO_REQ + "\nextra: <!-- D-28-NUM:campo_inexistente -->\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="campo_inexistente"):
        mod.gerar(root=tmp_path)


# --- recusas (identidade violada → ValueError, nada gravado) -------------------------


def test_identidade_violada_valueerror_sem_arquivo(tmp_path):
    """Cache com fatia piloto DIVERGENTE do gold_set → ValueError e NENHUM
    arquivo gravado (JSON, md e documentos intocados — T-02C-01)."""
    mod = _carrega_modulo()
    _monta_insumos(tmp_path)
    cache = tmp_path / "data" / "gold" / "silver" / "silver_labels.parquet"
    df = pd.read_parquet(cache)
    extra = dict(df.iloc[0].to_dict(), mention_id="fantasma01")
    pd.concat([df, pd.DataFrame([extra])], ignore_index=True).to_parquet(cache)
    req_antes = (tmp_path / ".planning" / "REQUIREMENTS.md").read_bytes()
    with pytest.raises(ValueError):
        mod.gerar(root=tmp_path)
    assert not (tmp_path / "logs" / "audit" / "silver-distribuicao.json").exists()
    assert not (tmp_path / "docs" / "evidence" / "fase3-rotulagem.md").exists()
    assert (tmp_path / ".planning" / "REQUIREMENTS.md").read_bytes() == req_antes


def test_identidade_da_fatia_de_treino_violada_valueerror(tmp_path):
    """Label fora do domínio na fatia de treino → ValueError (a defesa do
    domínio dispara ANTES da identidade — a soma com/sem classe nunca fecha
    com um rótulo inválido); nada gravado."""
    mod = _carrega_modulo()
    _monta_insumos(tmp_path)
    cache = tmp_path / "data" / "gold" / "silver" / "silver_labels.parquet"
    df = pd.read_parquet(cache)
    df.loc[df.index[-1], "label"] = "talvez"  # fora do domínio
    df.to_parquet(cache)
    with pytest.raises(ValueError, match="fora do domínio"):
        mod.gerar(root=tmp_path)
    assert not (tmp_path / "logs" / "audit" / "silver-distribuicao.json").exists()


def test_auditoria_inconsistente_valueerror(tmp_path):
    """κ auditoria com confirmar+corrigir != n_pares → ValueError (o
    relatório cita identidades, nunca as contradiz)."""
    mod = _carrega_modulo()
    _monta_insumos(tmp_path)
    audit = tmp_path / "logs" / "audit" / (
        f"kappa-auditoria-{MODEL_ID.replace('/', '-')}@{PV}.json")
    rep = json.loads(audit.read_text(encoding="utf-8"))
    rep["alinhamento"]["corrigir"] = 30  # 125 + 30 != 150
    audit.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="confirmar"):
        mod.gerar(root=tmp_path)


# --- higiene -------------------------------------------------------------------------


def test_script_nao_importa_rede():
    """Zero rede por construção (behavior do plano): o gerador não importa
    cliente HTTP de espécie nenhuma."""
    fonte = SCRIPT.read_text(encoding="utf-8")
    for proibido in (
        "import requests", "import urllib", "import httpx", "import openai",
        "import socket", "apify", "http.client", "urllib.request",
    ):
        assert proibido not in fonte, f"rede proibida no gerador: {proibido}"


def test_kappa_da_fatia_dificil_usa_as_funcoes_do_modulo_kappa():
    """D-29: nenhuma implementação paralela de κ — o gerador importa as
    MESMAS funções do módulo annotate.kappa (mesma métrica da banca)."""
    fonte = SCRIPT.read_text(encoding="utf-8")
    assert "from termometro.annotate.kappa import" in fonte
    assert "cohen_kappa_score" not in fonte  # nenhum sklearn direto no script
