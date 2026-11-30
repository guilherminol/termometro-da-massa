"""Métricas de concordância κ + gate do anotador (03-04, RIGOR-04).

Zero rede — vetores sintéticos de κ conhecido e fixtures tmp_path. Contratos
pinados aqui:

- κ global = cohen_kappa_score unweighted (classes nominais, não ordinais):
  concordância perfeita → 1.0; matriz 2×2 com κ calculado À MÃO → 0.5;
- kappa_por_classe: binarização EXPLÍCITA one-vs-rest na ordem FIXA
  (positivo, neutro, negativo) — inequívoca e testável (RESEARCH Pattern 3);
- NaN é FALHA: classe ausente num lado → nan e o gate REPROVA — o veredito é
  escrito `not (kappa >= GATE_KAPPA)` (NUNCA `kappa < 0.75`, que com nan é
  False e passaria silenciosamente — RESEARCH Pitfall 3 / AI-SPEC §3 Pitfall 5);
- kappa_report: alinha pares por mention_id, AFIRMA n(lado A) == n(lado B) ==
  n pares (violação → ValueError SEM gravar arquivo), grava JSON anti-clobber
  kappa-<nome>-<model_id>@<prompt_version>.json com κ global, κ por classe,
  n por classe ao lado de cada valor, limiar e veredito;
- CLI piloto: join por mention_id entre o cache silver (tupla corrente,
  match_id ∈ HELD_OUT_MATCH_IDS — ambas as partidas da união D-37) e o gold
  (passada 1, pontuáveis); run com pendentes > 0 → exit 1 "run incompleto"
  SEM κ (T-02C-01); gate reprovado → exit 1 e chama o gerador do pacote D-35;
- CLI intra: 1ª vs 2ª passada do subconjunto D-31 com intervalo real entre
  passadas (D-30 — usado no 03-06);
- entry point `termometro-kappa` registrado no pyproject.toml.
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): padrão do repo.
os.environ.setdefault("PYTHONUTF8", "1")

import json  # noqa: E402  (após o setdefault de PYTHONUTF8)
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from termometro.annotate.kappa import (  # noqa: E402
    CLASSES,
    GATE_KAPPA,
    gate_aprovado,
    kappa_global,
    kappa_por_classe,
    kappa_report,
    n_por_classe,
)
from termometro.annotate.silver import SILVER_LABEL_COLUMNS  # noqa: E402
from termometro.annotation_app.sampling import (  # noqa: E402
    GOLD_MANIFEST_COLUMNS,
    GOLD_POOLS_DEFAULT,
)
from termometro.cli import kappa as kappa_cli  # noqa: E402

PROJ_ROOT = Path(__file__).parents[1]

MIDA = GOLD_POOLS_DEFAULT[0][0]  # ida (Santos fora)
SIDA = GOLD_POOLS_DEFAULT[0][1]
MVOLTA = GOLD_POOLS_DEFAULT[1][0]  # volta (Santos casa)
SVOLTA = GOLD_POOLS_DEFAULT[1][1]

# Tupla SINTÉTICA da cfg injetada — nunca a do repo (o teste não depende da
# versão corrente do annotator.yaml).
MODEL_ID = "fake/model-x"
MODEL_VERSION = "fake-model-x-1"
PROMPT_VERSION = "v9"


def _cfg():
    from termometro.annotate.schema import AnnotatorConfig

    return AnnotatorConfig(
        model_id=MODEL_ID,
        model_version=MODEL_VERSION,
        transport="decisions",
        fallback_model_id="",
        prompt_version=PROMPT_VERSION,
        cost_cap_usd=0.5,
    )


# --- vetores sintéticos de κ conhecido -----------------------------------------------


def test_gate_kappa_e_075_e_ordem_de_classes_fixa():
    """A constante do gate é 0.75 e a ordem das classes é a fixa congelada."""
    assert GATE_KAPPA == 0.75
    assert CLASSES == ("positivo", "neutro", "negativo")


def test_concordancia_perfeita_kappa_1_e_gate_aprovado():
    """Concordância perfeita → κ 1.0 global e por classe; gate aprovado."""
    y = ["positivo", "neutro", "negativo", "positivo", "neutro", "negativo"]
    assert kappa_global(y, y) == 1.0
    pc = kappa_por_classe(y, y)
    assert list(pc.keys()) == ["positivo", "neutro", "negativo"]
    assert all(v == 1.0 for v in pc.values())
    assert gate_aprovado(pc) is True


def test_kappa_conhecido_calculado_a_mao_matriz_2x2():
    """Matriz 2×2 com κ calculado à mão: Po=6/8, Pe=0.5 → κ=(0.75-0.5)/0.5=0.5."""
    y1 = ["positivo"] * 4 + ["neutro"] * 4
    y2 = ["positivo", "positivo", "positivo", "neutro",
          "positivo", "neutro", "neutro", "neutro"]
    # concordância observada: 6/8 = 0.75; esperada pelo acaso: 0.5
    assert kappa_global(y1, y2) == pytest.approx(0.5)
    # a binarização explícita de 'positivo' reproduce a mesma aritmética 2×2
    assert kappa_por_classe(y1, y2)["positivo"] == pytest.approx(0.5)


def test_classe_ausente_num_lado_da_nan_e_gate_reprova():
    """κ NaN (classe ausente num lado) é FALHA — o teste que pina o gate
    NaN-safe: `not (nan >= 0.75)` reprova; `nan < 0.75` seria False."""
    y1 = ["positivo"] * 6  # LLM que nunca diz "neutro" (caso real do Pitfall 5)
    y2 = ["positivo", "neutro", "negativo", "positivo", "neutro", "negativo"]
    pc = kappa_por_classe(y1, y2)
    assert math.isnan(pc["neutro"])
    assert gate_aprovado(pc) is False
    # o padrão PROIBIDO passaria silenciosamente — o módulo não o usa
    assert not (pc["neutro"] >= GATE_KAPPA)


def test_n_por_classe_conta_os_dois_lados():
    """n por classe devolve o suporte de cada classe em CADA lado."""
    y1 = ["positivo", "positivo", "neutro", "negativo"]
    y2 = ["positivo", "neutro", "neutro", "negativo"]
    npc = n_por_classe(y1, y2)
    assert list(npc.keys()) == ["positivo", "neutro", "negativo"]
    assert npc["positivo"] == {"lado_a": 2, "lado_b": 1}
    assert npc["neutro"] == {"lado_a": 1, "lado_b": 2}
    assert npc["negativo"] == {"lado_a": 1, "lado_b": 1}


# --- kappa_report: alinhamento, identidade e anti-clobber ----------------------------


def _pares(n: int = 4) -> list[dict]:
    rotulos = ["positivo", "neutro", "negativo", "positivo"]
    return [
        {"mention_id": f"m{i:03d}", "lado_a": rotulos[i % 4], "lado_b": rotulos[i % 4]}
        for i in range(n)
    ]


def test_kappa_report_grava_json_com_n_por_classe_e_tupla(tmp_path):
    """Relatório κ com κ global, κ por classe, n por classe ao lado, limiar,
    veredito, tupla e hash do template — no caminho anti-clobber qualificado."""
    from termometro.annotate.prompt import instructions_hash

    class P:  # paths injetável (mold conftest.paths)
        root = tmp_path
        logs_cost = tmp_path / "logs" / "cost"

    rep = kappa_report(
        "piloto", _pares(), {"model_id": MODEL_ID, "prompt_version": PROMPT_VERSION},
        instructions_hash(), P,
    )
    caminho = tmp_path / "logs" / "audit" / f"kappa-piloto-{MODEL_ID.replace('/', '-')}@{PROMPT_VERSION}.json"
    assert caminho.exists()
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    assert dados["n_pares"] == 4
    assert dados["kappa_global"] == 1.0
    assert list(dados["kappa_por_classe"].keys()) == ["positivo", "neutro", "negativo"]
    assert all(v == 1.0 for v in dados["kappa_por_classe"].values())
    assert dados["n_por_classe"]["positivo"] == {"lado_a": 2, "lado_b": 2}
    assert dados["limiar"] == 0.75
    assert dados["passou"] is True
    assert dados["tupla"] == {"model_id": MODEL_ID, "prompt_version": PROMPT_VERSION}
    assert dados["template_sha256"] == instructions_hash()


def test_kappa_report_anti_clobber_tuplas_diferentes_nao_se_sobrescrevem(tmp_path):
    """Tentativas de re-piloto (tuplas diferentes) gravam arquivos DIFERENTES —
    histórico de runs sem pacote correspondente é warning sign (T-03D-02)."""

    class P:
        root = tmp_path
        logs_cost = tmp_path / "logs" / "cost"

    kappa_report("piloto", _pares(), {"model_id": "a/m1", "prompt_version": "v1"}, "h", P)
    kappa_report("piloto", _pares(), {"model_id": "a/m1", "prompt_version": "v2"}, "h", P)
    arquivos = sorted((tmp_path / "logs" / "audit").glob("kappa-piloto-*.json"))
    assert len(arquivos) == 2
    assert "@v1" in arquivos[0].name and "@v2" in arquivos[1].name


def test_kappa_report_mention_id_duplicado_valueerror_sem_arquivo(tmp_path):
    """Join desalinhado (mention_id duplicado) → ValueError e NENHUM arquivo
    gravado — fabricar concordância é a ameaça T-03D-03."""
    pares = _pares(3)
    pares.append({"mention_id": "m000", "lado_a": "positivo", "lado_b": "negativo"})

    class P:
        root = tmp_path
        logs_cost = tmp_path / "logs" / "cost"

    with pytest.raises(ValueError, match="duplicad"):
        kappa_report("piloto", pares, None, "h", P)
    assert not (tmp_path / "logs" / "audit").exists()


def test_kappa_report_lado_sem_rotulo_valueerror_sem_arquivo(tmp_path):
    """Par com um lado sem rótulo (n y1 != n y2) → ValueError e NENHUM arquivo
    gravado (identidade do alinhamento afirmada antes de computar)."""
    pares = _pares(3)
    pares.append({"mention_id": "m099", "lado_a": "positivo", "lado_b": None})

    class P:
        root = tmp_path
        logs_cost = tmp_path / "logs" / "cost"

    with pytest.raises(ValueError, match="incompleto"):
        kappa_report("piloto", pares, None, "h", P)
    assert not (tmp_path / "logs" / "audit").exists()


def test_kappa_report_pares_vazios_valueerror(tmp_path):
    """Nenhum par avaliável → ValueError (nunca κ de vetor vazio)."""

    class P:
        root = tmp_path
        logs_cost = tmp_path / "logs" / "cost"

    with pytest.raises(ValueError, match="nenhum par"):
        kappa_report("piloto", [], None, "h", P)


# --- fixtures do CLI piloto/intra ----------------------------------------------------


def _cache_row(mention_id, match_id, source, label, confidence=0.9):
    return {
        "mention_id": mention_id,
        "match_id": match_id,
        "source": source,
        "model_id": MODEL_ID,
        "prompt_version": PROMPT_VERSION,
        "label": label,
        "confidence": confidence,
        "justificativa": "",
        "custo_usd": 0.000015,
        "ts": "2026-09-24T03:00:00Z",
        "truncado": False,
    }


def _invertida(rotulo: str) -> str:
    """Rótulo invertido (discordância sintética): positivo↔negativo↔neutro."""
    return {"positivo": "negativo", "negativo": "positivo",
            "neutro": "positivo", "sem_classe": "sem_classe"}[rotulo]


def _monta_mundo(paths, pendentes_por_pool=None, tupla_cache=None,
                 discordar=("ida000",)):
    """Mundo mínimo do piloto: cache silver (OS TRÊS pools da união D-37),
    gold annotations, gold manifest e relatórios silver-run por pool
    (pendentes configuráveis; `discordar` = mention_ids onde o gold diverge
    do silver — default ida000, UMA discordância no mundo base)."""
    pendentes_por_pool = pendentes_por_pool or {}
    model_id, pv = tupla_cache or (MODEL_ID, PROMPT_VERSION)

    # cache silver: ida 4 pontuáveis + 1 sem_classe; volta/x 3; volta/ig 2
    rotulos_ida = ["positivo", "neutro", "negativo", "positivo"]
    rotulos_volta = ["negativo", "neutro", "positivo"]
    rotulos_ig = ["positivo", "negativo"]
    registros = [_cache_row(f"ida{i:03d}", MIDA, SIDA, l, 0.9 - i * 0.1)
                 for i, l in enumerate(rotulos_ida)]
    registros.append(_cache_row("idaSC0", MIDA, SIDA, "sem_classe"))
    registros += [_cache_row(f"vol{i:03d}", MVOLTA, SVOLTA, l)
                  for i, l in enumerate(rotulos_volta)]
    registros += [_cache_row(f"vog{i:03d}", MVOLTA, "instagram", l)
                  for i, l in enumerate(rotulos_ig)]
    for r in registros:
        r["model_id"], r["prompt_version"] = model_id, pv
    cache_dir = paths.data_gold / "silver"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(registros, columns=list(SILVER_LABEL_COLUMNS)).to_parquet(
        cache_dir / "silver_labels.parquet"
    )

    # gold annotations (passada 1): mesmos mention_ids; `discordar` inverte o
    # rótulo do gold nos mention_ids dados (testes de gate reprovado)
    divergentes = set(discordar or ())
    gold = []
    for i, l in enumerate(rotulos_ida):
        mid = f"ida{i:03d}"
        gold.append({"mention_id": mid, "passada": 1,
                     "label": _invertida(l) if mid in divergentes else l,
                     "nota_duvida": None,
                     "annotated_at": "2026-09-20T12:00:00Z", "seed_ordem": i})
    for i, l in enumerate(rotulos_volta):
        mid = f"vol{i:03d}"
        gold.append({"mention_id": mid, "passada": 1,
                     "label": _invertida(l) if mid in divergentes else l,
                     "nota_duvida": None,
                     "annotated_at": "2026-09-20T12:00:00Z", "seed_ordem": 10 + i})
    for i, l in enumerate(rotulos_ig):
        mid = f"vog{i:03d}"
        gold.append({"mention_id": mid, "passada": 1,
                     "label": _invertida(l) if mid in divergentes else l,
                     "nota_duvida": None,
                     "annotated_at": "2026-09-20T12:00:00Z", "seed_ordem": 20 + i})
    # gold sem classe em pontuável (escape D-20 — fora do κ, contado)
    gold.append({"mention_id": "volSC9", "passada": 1, "label": "sem_classe",
                 "nota_duvida": None, "annotated_at": "2026-09-20T12:00:00Z",
                 "seed_ordem": 99})
    pd.DataFrame.from_records(gold).to_parquet(
        paths.data_gold / "gold_annotations.parquet"
    )

    # gold manifest: TODOS os mention_ids do held-out (com as 18 colunas pinadas)
    man = []
    for mid in [f"ida{i:03d}" for i in range(4)] + ["idaSC0"]:
        man.append({"mention_id": mid, "match_id": MIDA, "source": SIDA})
    for mid in [f"vol{i:03d}" for i in range(3)]:
        man.append({"mention_id": mid, "match_id": MVOLTA, "source": SVOLTA})
    for mid in [f"vog{i:03d}" for i in range(2)] + ["volSC9"]:
        man.append({"mention_id": mid, "match_id": MVOLTA, "source": "instagram"})
    colunas = [c for c in GOLD_MANIFEST_COLUMNS if c not in
               ("comment_id", "player_slug", "ambiguous", "nao_pontuavel", "spans",
                "matched_aliases", "text_original", "text_norm", "author_hash",
                "lang", "dificil", "segunda_passada", "lote", "ordem", "seed")]
    df = pd.DataFrame.from_records(man)
    for c in colunas:
        if c not in df.columns:
            df[c] = None
    df.to_parquet(paths.data_gold / "gold_manifest.parquet")

    # relatórios silver-run por pool (um por pool da união D-37 — TRÊS pools)
    audit = paths.logs_cost.parent / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    spec = [
        (MIDA, SIDA, 5, 1, pendentes_por_pool.get((MIDA, SIDA), 0)),
        (MVOLTA, SVOLTA, 3, 0, pendentes_por_pool.get((MVOLTA, SVOLTA), 0)),
        (MVOLTA, "instagram", 2, 0,
         pendentes_por_pool.get((MVOLTA, "instagram"), 0)),
    ]
    for j, (m, s, total, sc, pend) in enumerate(spec):
        rot = total - sc - pend  # rotuladas = resto (identidade fecha sempre)
        rel = {
            "run_id": f"run{j:012d}",
            "match_id": m,
            "source": s,
            "tupla": {"model_id": model_id, "model_version": MODEL_VERSION,
                      "prompt_version": pv, "transport": "decisions"},
            "stages": {"total": total, "rotuladas": rot, "pendentes": pend,
                       "sem_classe": sc},
            "chamadas": {"miss": rot, "hit": 0, "custo_total_usd": 0.0},
        }
        assert rot + pend + sc == total
        (audit / f"silver-run-{rel['run_id']}.json").write_text(
            json.dumps(rel, ensure_ascii=False), encoding="utf-8"
        )


def test_piloto_computa_kappa_e_grava_relatorio(tmp_path, capsys):
    """Piloto: join por mention_id (687-análogo sintético), κ reportado com n
    por classe e veredito — exit 0, relatório kappa-piloto-*.json no disco."""
    class P:
        root = tmp_path
        data_gold = tmp_path / "data" / "gold"
        logs_cost = tmp_path / "logs" / "cost"
        configs = tmp_path / "configs"

    paths = P()
    _monta_mundo(paths)
    rc = kappa_cli(["piloto"], paths=paths, cfg=_cfg())
    assert rc == 0
    saida = capsys.readouterr().out
    arquivos = sorted((tmp_path / "logs" / "audit").glob("kappa-piloto-*.json"))
    assert len(arquivos) == 1
    rep = json.loads(arquivos[-1].read_text(encoding="utf-8"))
    assert rep["n_pares"] == 9  # 9 pares com classe nos dois lados (3 pools)
    assert rep["kappa_global"] < 1.0  # há 1 discordância (ida000)
    assert "kappa_por_classe" in rep and "n_por_classe" in rep
    assert rep["alinhamento"]["sem_par_no_gold"] == 0
    assert rep["alinhamento"]["sem_par_no_silver"] == 0
    # escape D-20: gold deu sem_classe a 1 pontuável → fora do κ, CONTADO
    assert rep["alinhamento"]["gold_sem_classe_excluidos"] == 1
    assert "κ" in saida and "n_pares" in saida


def test_piloto_recusa_run_incompleto_sem_kappa(tmp_path, capsys):
    """Run do piloto com pendentes > 0 → exit 1 'run incompleto' SEM κ
    (relatório que não fecha não é computado — mold T-02C-01)."""
    class P:
        root = tmp_path
        data_gold = tmp_path / "data" / "gold"
        logs_cost = tmp_path / "logs" / "cost"
        configs = tmp_path / "configs"

    paths = P()
    _monta_mundo(paths, pendentes_por_pool={(MVOLTA, SVOLTA): 1})
    rc = kappa_cli(["piloto", "--gate"], paths=paths, cfg=_cfg())
    assert rc == 1
    err = capsys.readouterr().err
    assert "run incompleto" in err
    assert not list((tmp_path / "logs" / "audit").glob("kappa-piloto-*.json"))


def test_piloto_recusa_run_incompleto_pool_sem_relatorio(tmp_path, capsys):
    """Pool da união D-37 SEM relatório silver-run da tupla corrente → exit 1
    'run incompleto' (defensivo: o κ pilota sobre o held-out INTEIRO)."""
    class P:
        root = tmp_path
        data_gold = tmp_path / "data" / "gold"
        logs_cost = tmp_path / "logs" / "cost"
        configs = tmp_path / "configs"

    paths = P()
    _monta_mundo(paths)
    (paths.logs_cost.parent / "audit" / "silver-run-run000000000000.json").unlink()
    rc = kappa_cli(["piloto", "--gate"], paths=paths, cfg=_cfg())
    assert rc == 1
    assert "run incompleto" in capsys.readouterr().err


def test_piloto_usa_o_run_mais_recente_por_mtime_nao_por_nome(tmp_path, capsys):
    """Regressão do piloto v4 REAL: run_id é uuid — a ordem ALFABÉTICA do
    nome NÃO é cronológica. Um run antigo com pendentes=1 (re-run antes do
    fix do cap de justificativa) sombreava o re-run limpo MAIS RECENTE só
    porque 'f861…' > '7f13…' alfabeticamente → gate dizia 'run incompleto'
    com o cache já fechado. O run corrente do pool é o ÚLTIMO POR mtime."""
    import os

    class P:
        root = tmp_path
        data_gold = tmp_path / "data" / "gold"
        logs_cost = tmp_path / "logs" / "cost"
        configs = tmp_path / "configs"

    paths = P()
    _monta_mundo(paths)
    audit = paths.logs_cost.parent / "audit"
    # run limpo antigo (nome 'run000000000001', mtime NO PASSADO) + run
    # quebrado com pendentes (nome 'runzzzzzzzzzzzz' — ordena POR ÚLTIMO
    # alfabeticamente — mas mtime AINDA MAIS ANTIGO que o limpo).
    limpo = json.loads(
        (audit / "silver-run-run000000000001.json").read_text(encoding="utf-8")
    )
    (audit / "silver-run-runzzzzzzzzzzzz.json").write_text(
        json.dumps({**limpo, "run_id": "runzzzzzzzzzzzz",
                    "stages": {**limpo["stages"], "rotuladas": 2, "pendentes": 1}},
                   ensure_ascii=False),
        encoding="utf-8",
    )
    os.utime(audit / "silver-run-run000000000001.json", (1_000_000_000, 1_000_000_000))
    os.utime(audit / "silver-run-runzzzzzzzzzzzz.json", (900_000_000, 900_000_000))
    rc = kappa_cli(["piloto"], paths=paths, cfg=_cfg())
    assert rc == 0, "o run MAIS RECENTE (mtime) é limpo — o gate não pode ler o antigo"
    assert "run incompleto" not in capsys.readouterr().out + capsys.readouterr().err


def test_piloto_recusa_cache_com_outra_tupla(tmp_path, capsys):
    """Cache silver com tupla != config → exit 1 (nunca misturar anotador —
    regra STATE; o κ mede o anotador de produção, T-03D-02)."""
    class P:
        root = tmp_path
        data_gold = tmp_path / "data" / "gold"
        logs_cost = tmp_path / "logs" / "cost"
        configs = tmp_path / "configs"

    paths = P()
    _monta_mundo(paths, tupla_cache=("outro/model", "v1"))
    rc = kappa_cli(["piloto", "--gate"], paths=paths, cfg=_cfg())
    assert rc == 1
    assert "tupla" in capsys.readouterr().err.lower()


def test_piloto_gate_reprovado_exit_1_e_chama_gerador_d35(tmp_path, capsys, monkeypatch):
    """Gate reprovado (κ < limiar nas fixtures) → exit 1 E o gerador do pacote
    D-35 é chamado (o pipeline PARA com informação, não com achismo)."""
    chamou = {}

    def _falso_gerador(paths):
        chamou["ok"] = True

    from termometro import cli as cli_mod

    monkeypatch.setattr(cli_mod, "_gerar_pacote", _falso_gerador)

    class P:
        root = tmp_path
        data_gold = tmp_path / "data" / "gold"
        logs_cost = tmp_path / "logs" / "cost"
        configs = tmp_path / "configs"

    paths = P()
    _monta_mundo(paths, discordar={"ida000", "ida001", "vol000"})  # κ cai << 0.75
    rc = kappa_cli(["piloto", "--gate"], paths=paths, cfg=_cfg())
    assert rc == 1
    assert chamou.get("ok") is True
    # κ antigo permanece no disco como comparação (anti-clobber, T-03D-02)
    assert len(list((tmp_path / "logs" / "audit").glob("kappa-piloto-*.json"))) == 1


def test_piloto_sem_gold_exit_2(tmp_path, capsys):
    """Gold annotations ausente → exit 2 (entrada ausente — mold audit_yield)."""
    class P:
        root = tmp_path
        data_gold = tmp_path / "data" / "gold"
        logs_cost = tmp_path / "logs" / "cost"
        configs = tmp_path / "configs"

    paths = P()
    paths.data_gold.mkdir(parents=True, exist_ok=True)
    rc = kappa_cli(["piloto", "--gate"], paths=paths, cfg=_cfg())
    assert rc == 2


def test_intra_computa_kappa_entre_passadas_com_intervalo(tmp_path, capsys):
    """Intra (D-30): 1ª vs 2ª passada do subconjunto — κ global + por classe +
    n + INTERVALO REAL entre passadas; par só na 1ª passada fica fora do κ e é
    contado; κ = 1.0 nos vetores idênticos da fixture."""
    class P:
        root = tmp_path
        data_gold = tmp_path / "data" / "gold"
        logs_cost = tmp_path / "logs" / "cost"
        configs = tmp_path / "configs"

    paths = P()
    paths.data_gold.mkdir(parents=True, exist_ok=True)
    # rótulos COM variedade — vetores constantes idênticos são κ indefinido
    # do sklearn (nan) e não provam concordância perfeita
    rotulos = ["positivo", "neutro", "negativo"]
    gold = []
    for i, l in enumerate(rotulos):
        gold.append({"mention_id": f"s{i:03d}", "passada": 1, "label": l,
                     "nota_duvida": None, "annotated_at": "2026-09-10T12:00:00Z",
                     "seed_ordem": i})
        gold.append({"mention_id": f"s{i:03d}", "passada": 2, "label": l,
                     "nota_duvida": None, "annotated_at": "2026-09-20T12:00:00Z",
                     "seed_ordem": 50 + i})
    # par sem classe na 2ª passada → fora do κ, contado
    gold.append({"mention_id": "sx0", "passada": 1, "label": "neutro",
                 "nota_duvida": None, "annotated_at": "2026-09-10T12:00:00Z",
                 "seed_ordem": 9})
    gold.append({"mention_id": "sx0", "passada": 2, "label": "sem_classe",
                 "nota_duvida": None, "annotated_at": "2026-09-20T12:00:00Z",
                 "seed_ordem": 59})
    pd.DataFrame.from_records(gold).to_parquet(
        paths.data_gold / "gold_annotations.parquet"
    )
    rc = kappa_cli(["intra"], paths=paths, cfg=_cfg())
    assert rc == 0
    rep_path = tmp_path / "logs" / "audit" / "kappa-intra.json"
    assert rep_path.exists()
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["n_pares"] == 3
    assert rep["kappa_global"] == 1.0
    assert rep["alinhamento"]["intervalo_dias"]["min"] == pytest.approx(10.0)
    assert rep["alinhamento"]["fora_do_kappa_sem_classe"] == 1
    # 03-06 (RIGOR-03): o relatório intra carrega o intervalo REAL no TOPO,
    # a limitação D-30 declarada e o warning de κ 1.0 exato (Pitfall 6)
    assert rep["intervalo_dias"] == pytest.approx(10.0)
    assert rep["intervalo_dias"] >= 7
    assert "intra-anotador" in rep["limitacao"]
    assert "McHugh" in rep["limitacao"]
    assert any("1.0" in a or "memória" in a for a in rep["avisos"])
    # n por classe AO LADO de cada valor (ambos os lados = as duas passadas)
    assert rep["n_por_classe"]["positivo"]["lado_a"] == 1
    assert rep["n_por_classe"]["positivo"]["lado_b"] == 1


def test_intra_sem_segunda_passada_exit_2(tmp_path, capsys):
    """Sem 2ª passada (estado atual do repo antes do 03-06) → exit 2 com
    mensagem legível — o subcomando existe correto, o dado vem depois."""
    class P:
        root = tmp_path
        data_gold = tmp_path / "data" / "gold"
        logs_cost = tmp_path / "logs" / "cost"
        configs = tmp_path / "configs"

    paths = P()
    paths.data_gold.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records([{
        "mention_id": "s000", "passada": 1, "label": "positivo",
        "nota_duvida": None, "annotated_at": "2026-09-10T12:00:00Z",
        "seed_ordem": 1,
    }]).to_parquet(paths.data_gold / "gold_annotations.parquet")
    rc = kappa_cli(["intra"], paths=paths, cfg=_cfg())
    assert rc == 2
    assert "2ª passada" in capsys.readouterr().err


def _duas_passadas(paths, dias: float):
    """Fixture intra de intervalo CONFIGURÁVEL — p2 anotado `dias` depois
    da p1 (mesma menção, rótulos com variedade para κ definido)."""
    rotulos = ["positivo", "neutro", "negativo"]
    from datetime import datetime, timedelta, timezone

    t1 = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone.utc)
    t2 = t1 + timedelta(days=dias)
    gold = []
    for i, l in enumerate(rotulos):
        gold.append({"mention_id": f"s{i:03d}", "passada": 1, "label": l,
                     "nota_duvida": None, "annotated_at": t1.isoformat(),
                     "seed_ordem": i})
        gold.append({"mention_id": f"s{i:03d}", "passada": 2, "label": l,
                     "nota_duvida": None, "annotated_at": t2.isoformat(),
                     "seed_ordem": 50 + i})
    paths.data_gold.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(gold).to_parquet(
        paths.data_gold / "gold_annotations.parquet"
    )


def test_intra_recusa_intervalo_menor_que_7_sem_relatorio(tmp_path, capsys):
    """Defesa em profundidade (D-30/T-03F-03): intervalo < 7 dias NUNCA gera
    relatório — mesmo que a Task 1 do 03-06 já tenha bloqueado, o subcomando
    RECUSA (exit 1, nenhum kappa-intra.json no disco)."""
    class P:
        root = tmp_path
        data_gold = tmp_path / "data" / "gold"
        logs_cost = tmp_path / "logs" / "cost"
        configs = tmp_path / "configs"

    paths = P()
    _duas_passadas(paths, dias=3.0)
    rc = kappa_cli(["intra"], paths=paths, cfg=_cfg())
    assert rc == 1
    err = capsys.readouterr().err
    assert "7 dias" in err
    assert not (tmp_path / "logs" / "audit" / "kappa-intra.json").exists()


def test_entry_point_termometro_kappa_registrado_no_pyproject():
    """Entry point [project.scripts] termometro-kappa registrado (mold silver)."""
    texto = (PROJ_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "termometro-kappa" in texto
