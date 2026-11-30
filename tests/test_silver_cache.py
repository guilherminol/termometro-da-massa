"""Runner silver: cache pela tupla completa + ledger por chamada (03-03, PIPE-04).

Zero rede — o FakeOpenRouterClient expõe a MESMA interface dos transportes
reais (`.decisions(body)` → dict, mold FakeDecisionsClient de test_annotate.py;
`.chat.completions.create(**kwargs)` → envelope §3 do AI-SPEC), contando
chamadas e capturando corpos — o judge_one roteia pelo transport da cfg
(decisions nos testes de run_silver; a config REAL do repo nos testes de CLI,
hoje chat). Contratos pinados aqui:

- (a) run 1: UMA chamada por menção pontuável pendente, persistência NA HORA
      (cache parquet) e UMA linha de ledger por chamada;
- (b) re-execução com cache quente incrementa ZERO chamadas no mock (critério 3
      do ROADMAP — provado por CONTAGEM, não por inspeção) e ZERO linhas novas
      de ledger;
- (c) trocar prompt_version da cfg com --relabel_all zera o cache e re-rotula
      do zero (MISS integral);
- (d) segunda tupla sobre o mesmo output SEM --relabel_all é RECUSADA (regra
      STATE: nunca misturar anotador no meio do corpus);
- (e) ValidationError do judge → nada persistido para aquela menção e ela vira
      pendente no relatório (nada não validado é gravado);
- schema do cache: SILVER_LABEL_COLUMNS pinadas na ordem, com identidade +
      tupla nas 5 primeiras colunas;
- CLI: exit 0 ok / 2 insumo ausente-uso inválido (mold extract), entry point
      `termometro-silver` registrado no pyproject.toml.

03-05 (modo treino): a fixture primária é partida de TREINO — o runner silver
RECUSA partida held-out (D-27/D-37, T-03E-01) e o modo `--all` itera SOMENTE
os pares de treino derivados dos mentions_*.parquet existentes, com relatório
agregado que AFIRMA a disjunção com HELD_OUT_MATCH_IDS antes de gravar
(soma das fatias == total do arquivo); --relabel-all faz backup .bak do cache
único antes de zerar (convenção 03-04 — nunca apagar histórico).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): padrão do repo.
os.environ.setdefault("PYTHONUTF8", "1")

import hashlib  # noqa: E402  (após o setdefault de PYTHONUTF8)
import json  # noqa: E402  (após o setdefault de PYTHONUTF8)
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from termometro.annotate.client import RETRY_HINT  # noqa: E402
from termometro.annotate.silver import (  # noqa: E402
    HELD_OUT_MATCH_IDS,
    CostCapExceeded,
    FailureRateExceeded,
    SILVER_LABEL_COLUMNS,
    cache_key,
    pares_treino,
    run_silver,
    run_silver_all,
    silver_cache_path,
)
from termometro.annotate.prompt import instructions_hash  # noqa: E402
from termometro.annotate.schema import AnnotatorConfig  # noqa: E402
from termometro.cli import MENTION_COLUMNS, silver  # noqa: E402

# Fixtures 03-05: o corpus de TREINO é a fixture primária — desde o 03-05 o
# runner silver RECUSA partida held-out (D-27/D-37), então os testes de
# mecânica de cache usam partidas de treino e as held-out ida/volta entram
# SOMENTE nos testes de recusa/exclusão estrutural (T-03E-01).
MT = "2026-09-12-brasileirao-fluminense-casa"  # treino (x + instagram)
MT2 = "2026-09-05-brasileirao-saopaulo-fora"  # treino (derrota — sinal D)
M_HO = "2026-09-09-sulamericana-santos-fora"  # held-out ida (D-27)
M_HO2 = "2026-09-16-sulamericana-santos-casa"  # held-out volta (D-37)
MODEL_ID = "typesafe/jev-1.13"
MODEL_VERSION = "typesafe/jev-1.13-20260917"
CUSTO_SINTETICO = 0.000015162
PROJ_ROOT = Path(__file__).parents[1]


def _cfg(**overrides) -> AnnotatorConfig:
    """Config decisions com o contrato do annotator.yaml real (03-01)."""
    base = dict(
        model_id=MODEL_ID,
        model_version=MODEL_VERSION,
        transport="decisions",
        fallback_model_id="google/gemini-2.5-flash-lite",
        prompt_version="v1",
        cost_cap_usd=0.5,
    )
    base.update(overrides)
    return AnnotatorConfig(**base)


@pytest.fixture
def cfg():
    return _cfg()


def _row(i: int, **overrides) -> dict:
    """Row sintética de menção com as 13 colunas de MENTION_COLUMNS.

    mention_id derivado APÓS os overrides (mesmo princípio D-24: hash de
    comment_id + slug + match/source) — rows de matches/fontes diferentes
    NUNCA colidem no cache compartilhado do treino."""
    text = f"comentario de teste numero {i} sobre o jogador"
    start = text.index("jogador")
    row = {
        "mention_id": None,
        "comment_id": f"c{i}",
        "match_id": MT,
        "source": "x",
        "player_slug": "jogador-teste",
        "ambiguous": False,
        "nao_pontuavel": False,
        "spans": [[start, start + len("jogador")]],
        "matched_aliases": ["Jogador"],
        "text_original": text,
        "text_norm": text.lower(),
        "author_hash": f"{i:016x}",
        "lang": "pt",
    }
    row.update(overrides)
    payload = (
        f"{row['comment_id']}:{row['player_slug']}:"
        f"{row['match_id']}:{row['source']}"
    )
    row["mention_id"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return row


def _rows(n: int, **overrides) -> list[dict]:
    return [_row(i, **overrides) for i in range(n)]


def _escreve_mentions(paths, rows: list[dict], match_id: str = MT, source: str = "x"):
    """Grava o mentions parquet do extrator no tmp_path (insumo do runner)."""
    df = pd.DataFrame.from_records(rows, columns=list(MENTION_COLUMNS))
    out = Path(paths.data_interim) / f"mentions_{match_id}_{source}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return out


def _ledger(paths) -> list[dict]:
    p = Path(paths.logs_cost) / "annotator-runs.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _resposta(choice: str, confidence: float = 0.9, custo: float = CUSTO_SINTETICO) -> dict:
    """Resposta tipada no formato observado no probe vivo (03-01)."""
    return {
        "model": MODEL_VERSION,
        "usage": {"input_tokens": 640, "output_tokens": 8, "cost": custo},
        "answers": {
            "sentimento": {"type": "choice", "choice": choice, "confidence": confidence}
        },
    }


class FakeOpenRouterClient:
    """Mesma interface do transporte real: `.decisions(body)` → dict E
    `.chat.completions.create(**kwargs)` → objeto com model/choices/usage
    (transporte chat do fallback D-35 — envelope AI-SPEC §3). Os testes de
    run_silver injetam cfg decisions; os de CLI carregam a config REAL do repo
    (transport corrente), então o falso expõe AMBAS as interfaces e o
    judge_one roteia. A resposta chat carrega o pin model_version LIDO do
    annotator.yaml (drift falha ALTO — o falso não pode divergir do
    contrato). Conta chamadas, captura corpos, custo sintético por chamada.
    `fila` devolve payloads em sequência (None = resposta válida default);
    `falhar_substring` devolve payload INVÁLIDO (ValidationError no judge)
    quando o state contém a substring. Zero rede."""

    def __init__(self, custo=CUSTO_SINTETICO, falhar_substring=None, fila=None):
        self.call_count = 0
        self.bodies: list[dict] = []
        self.custo = custo
        self.falhar_substring = falhar_substring
        self._fila = list(fila) if fila is not None else None

    def decisions(self, body: dict) -> dict:
        self.call_count += 1
        self.bodies.append(body)
        if self._fila:
            payload = self._fila.pop(0)
            if payload is not None:
                return payload
        if (
            self.falhar_substring is not None
            and self.falhar_substring in body.get("state", "")
        ):
            return {
                "model": MODEL_VERSION,
                "usage": {"input_tokens": 1, "output_tokens": 1, "cost": self.custo},
            }
        choice = ("positivo", "neutro", "negativo")[self.call_count % 3]
        return _resposta(choice, custo=self.custo)

    @property
    def chat(self):
        """Namespace chat.completions do SDK openai (mesma interface do real).
        Content JSON válido para o MentionJudgment; falha forçada devolve
        texto não-JSON (ValidationError no judge — mesmo efeito do payload sem
        answers no transporte decisions)."""
        client = self

        class _Completions:
            def create(self, **kwargs):
                client.call_count += 1
                state = kwargs["messages"][1]["content"]
                client.bodies.append({"state": state})
                if (
                    client.falhar_substring is not None
                    and client.falhar_substring in state
                ):
                    content = "texto livre sem json de proposito"
                else:
                    choice = ("positivo", "neutro", "negativo")[
                        client.call_count % 3
                    ]
                    content = (
                        '{"label": "' + choice + '", "confidence": 0.9, '
                        '"justificativa": "rotulo sintetico do fake chat"}'
                    )
                from types import SimpleNamespace as _NS

                from termometro.annotate.schema import load_annotator_config

                return _NS(
                    model=load_annotator_config().model_version,
                    choices=[_NS(message=_NS(content=content))],
                    usage=_NS(
                        prompt_tokens=640, completion_tokens=12, cost=client.custo
                    ),
                )

        from types import SimpleNamespace as _NS

        return _NS(completions=_Completions())


# --- schema do cache -----------------------------------------------------------------


def test_cache_key_formato_legivel():
    """cache_key = mention_id:model_id@prompt_version — legível no audit (D-24)."""
    assert cache_key("abc", "typesafe/jev-1.13", "v1") == "abc:typesafe/jev-1.13@v1"


def test_gravar_cache_retenta_quando_destino_travado_no_windows(tmp_path, monkeypatch):
    """PermissionError transitório do os.replace (WinError 5 — destino aberto
    por leitura de monitor/antivírus/indexador) NÃO derruba o run: retry
    curto com backoff grava na 3ª tentativa (Rule 1 — crash REAL do piloto
    do 03-04 com o cache na linha 184; run de centenas de chamadas pagas
    não pode morrer por lock de milissegundos)."""
    import os as _os

    import termometro.annotate.silver as silver_mod

    chamadas = {"n": 0}
    replace_real = _os.replace

    def _trava_nas_duas_primeiras(src, dst):
        chamadas["n"] += 1
        if chamadas["n"] <= 2:
            raise PermissionError(5, "Acesso negado")
        return replace_real(src, dst)

    monkeypatch.setattr(silver_mod.os, "replace", _trava_nas_duas_primeiras)
    monkeypatch.setattr(silver_mod.time, "sleep", lambda _s: None)
    registro = {
        "mention_id": "winlock001",
        "match_id": MT,
        "source": "x",
        "model_id": MODEL_ID,
        "prompt_version": "v1",
        "label": "positivo",
        "confidence": 0.9,
        "justificativa": "",
        "custo_usd": 0.000015,
        "ts": "2026-09-24T03:00:00Z",
        "truncado": False,
    }
    destino = tmp_path / "silver_labels.parquet"
    out = silver_mod._gravar_cache([registro], destino)
    assert out.exists()
    assert chamadas["n"] == 3
    # conteúdo íntegro após o retry
    df = pd.read_parquet(destino)
    assert len(df) == 1 and df.iloc[0]["mention_id"] == "winlock001"


def test_colunas_pinadas_comecam_com_identidade_e_tupla():
    """As 5 primeiras colunas do cache são identidade + tupla (scope/audit)."""
    assert SILVER_LABEL_COLUMNS[:5] == (
        "mention_id",
        "match_id",
        "source",
        "model_id",
        "prompt_version",
    )


# --- (a) run 1: uma chamada por pontuável + persistência na hora ---------------------


def test_run_1_uma_chamada_por_pontuavel_e_persistencia(paths, cfg):
    rows = _rows(3)
    _escreve_mentions(paths, rows)
    fake = FakeOpenRouterClient()

    resumo = run_silver(MT, "x", cfg, fake, paths)

    assert fake.call_count == 3
    cache = pd.read_parquet(silver_cache_path(paths))
    assert len(cache) == 3
    assert list(cache.columns) == list(SILVER_LABEL_COLUMNS)
    assert set(cache["label"]).issubset({"positivo", "neutro", "negativo"})
    assert (cache["model_id"] == MODEL_ID).all()
    assert (cache["prompt_version"] == "v1").all()
    assert {r["mention_id"] for r in rows} == set(cache["mention_id"])

    # ledger por chamada (mold cost_ledger): custo e tupla em toda linha
    ledger = _ledger(paths)
    assert len(ledger) == 3
    assert all(l["cost_usd"] == CUSTO_SINTETICO for l in ledger)
    assert all(l["model_id"] == MODEL_ID and l["prompt_version"] == "v1" for l in ledger)
    assert {l["mention_id"] for l in ledger} == {r["mention_id"] for r in rows}
    for chave in ("ts", "run_id", "match_id", "source", "prompt_tokens",
                  "completion_tokens", "cache", "truncado", "notes"):
        assert all(chave in l for l in ledger), f"chave {chave} ausente do ledger"

    # relatório com identidade afirmada, tupla, hash do template e falhas
    rep = json.loads(Path(resumo["relatorio"]).read_text(encoding="utf-8"))
    s = rep["stages"]
    assert s["total"] == 3
    assert s["rotuladas"] + s["pendentes"] + s["sem_classe"] == s["total"]
    assert (s["rotuladas"], s["pendentes"], s["sem_classe"]) == (3, 0, 0)
    assert rep["tupla"]["model_id"] == MODEL_ID
    assert rep["tupla"]["prompt_version"] == "v1"
    assert rep["template_sha256"] == instructions_hash()
    assert rep["falhas"]["n_retries"] == 0
    assert rep["falhas"]["n_pendentes"] == 0
    assert rep["chamadas"]["miss"] == 3
    assert rep["chamadas"]["hit"] == 0
    assert resumo["custo_total_usd"] == pytest.approx(3 * CUSTO_SINTETICO)


# --- (b) run 2 com cache quente: ZERO chamadas novas (critério 3 do ROADMAP) --------


def test_run_2_cache_quente_zero_chamadas(paths, cfg):
    rows = _rows(3)
    _escreve_mentions(paths, rows)
    fake = FakeOpenRouterClient()

    run_silver(MT, "x", cfg, fake, paths)
    assert fake.call_count == 3

    resumo2 = run_silver(MT, "x", cfg, fake, paths)

    # a prova é a CONTAGEM do mock: re-execução não incrementa NENHUMA chamada
    assert fake.call_count == 3
    assert resumo2["chamadas"] == 0
    assert resumo2["hits"] == 3
    # e o ledger NÃO ganha linha (hit não é chamada — zero gasto)
    assert len(_ledger(paths)) == 3
    rep2 = json.loads(Path(resumo2["relatorio"]).read_text(encoding="utf-8"))
    assert rep2["stages"]["rotuladas"] == 3
    assert rep2["stages"]["pendentes"] == 0
    assert rep2["chamadas"]["hit"] == 3


# --- (c) trocar prompt_version com relabel_all: MISS integral ------------------------


def test_trocar_prompt_version_com_relabel_all_miss_integral(paths, cfg):
    rows = _rows(3)
    _escreve_mentions(paths, rows)
    fake = FakeOpenRouterClient()
    run_silver(MT, "x", cfg, fake, paths)
    assert fake.call_count == 3

    cfg_v2 = _cfg(prompt_version="v2")
    resumo = run_silver(MT, "x", cfg_v2, fake, paths, relabel_all=True)

    assert fake.call_count == 6  # TODAS rechamadas — MISS integral
    assert resumo["chamadas"] == 3
    cache = pd.read_parquet(silver_cache_path(paths))
    assert len(cache) == 3
    assert (cache["prompt_version"] == "v2").all()  # cache zerado e re-rotulado


# --- (d) segunda tupla sem relabel_all: RECUSADA (regra STATE) ------------------------


def test_segunda_tupla_sem_relabel_all_e_recusada(paths, cfg):
    rows = _rows(3)
    _escreve_mentions(paths, rows)
    fake = FakeOpenRouterClient()
    run_silver(MT, "x", cfg, fake, paths)
    antes = fake.call_count

    with pytest.raises(ValueError, match="relabel-all"):
        run_silver(MT, "x", _cfg(prompt_version="v2"), fake, paths)

    assert fake.call_count == antes  # recusa ANTES de qualquer chamada
    cache = pd.read_parquet(silver_cache_path(paths))
    assert (cache["prompt_version"] == "v1").all()  # cache intacto


def test_segunda_tupla_troca_model_id_tambem_e_recusada(paths, cfg):
    rows = _rows(2)
    _escreve_mentions(paths, rows)
    fake = FakeOpenRouterClient()
    run_silver(MT, "x", cfg, fake, paths)
    antes = fake.call_count

    with pytest.raises(ValueError, match="relabel-all"):
        run_silver(MT, "x", _cfg(model_id="google/gemini-2.5-flash-lite"), fake, paths)

    assert fake.call_count == antes


# --- (e) ValidationError: 1 retry com hint; 2ª falha vira pendente -------------------


def test_retry_com_hint_segunda_tentativa_contem_a_dica(paths, cfg):
    """1ª falha de parse → 1 retry de aplicação com hint corretivo no user
    message (AI-SPEC §4b); 2ª tentativa válida → rótulo persistido com
    n_retries contado."""
    rows = _rows(1)
    _escreve_mentions(paths, rows)
    invalida = {  # resposta 200 SEM answers → ValidationError no judge_one
        "model": MODEL_VERSION,
        "usage": {"input_tokens": 1, "output_tokens": 1, "cost": CUSTO_SINTETICO},
    }
    fake = FakeOpenRouterClient(fila=[invalida, None])  # 2ª chamada: válida default

    resumo = run_silver(MT, "x", cfg, fake, paths)

    assert fake.call_count == 2
    assert RETRY_HINT in fake.bodies[1]["state"]  # hint corretivo na 2ª tentativa
    assert RETRY_HINT not in fake.bodies[0]["state"]
    assert resumo["n_retries"] == 1
    assert resumo["rotuladas"] == 1
    cache = pd.read_parquet(silver_cache_path(paths))
    assert len(cache) == 1  # rótulo válido da 2ª tentativa persistido
    ledger = _ledger(paths)
    assert len(ledger) == 2  # as DUAS chamadas estão no ledger (despesa real)
    assert ledger[0]["cost_usd"] is None  # falha: usage não vem de judge_one
    assert "parse_invalido" in ledger[0]["notes"]
    assert ledger[1]["cost_usd"] == CUSTO_SINTETICO


def test_duas_falhas_na_mesma_mencao_vira_pendente_e_nada_e_persistido(paths, cfg):
    """2 falhas na mesma menção → pendente (cache MISS; nada não validado é
    gravado) e contadores de falha no relatório do run. 50 menções com UMA
    falha = 2% — no limiar estrito (> 2% aborta): o run completa e o relatório
    sai com a pendente."""
    n = 50
    marcador = "MENCAO_MALFORMADA_XYZ"
    rows = _rows(n)
    rows[7]["text_original"] = f"comentario {marcador} de proposito"
    rows[7]["spans"] = [[0, 9]]  # span válido qualquer — o texto que falha
    _escreve_mentions(paths, rows)
    fake = FakeOpenRouterClient(falhar_substring=marcador)

    resumo = run_silver(MT, "x", cfg, fake, paths)

    assert fake.call_count == n + 1  # 49 rótulos de 1 tentativa + 2 da falha
    assert resumo["rotuladas"] == 49
    assert resumo["pendentes"] == 1
    cache = pd.read_parquet(silver_cache_path(paths))
    assert len(cache) == 49  # a menção invalidada NÃO foi persistida
    assert rows[7]["mention_id"] not in set(cache["mention_id"])
    rep = json.loads(Path(resumo["relatorio"]).read_text(encoding="utf-8"))
    assert rep["falhas"]["n_retries"] == 1
    assert rep["falhas"]["n_pendentes"] == 1
    assert rep["falhas"]["taxa_falha"] == 0.02
    assert rep["pendentes_ids"] == [rows[7]["mention_id"]]
    # as DUAS chamadas falhas da menção estão no ledger (despesa real)
    ledger = _ledger(paths)
    falhas = [l for l in ledger if l["mention_id"] == rows[7]["mention_id"]]
    assert len(falhas) == 2
    assert all(l["cost_usd"] is None for l in falhas)


# --- guardrails Task 2: D-21 no cache, ambiguous, cap, truncation, taxa -------------


def test_nao_pontuavel_zero_chamadas_sem_classe_no_cache_e_relatorio(paths, cfg):
    """D-21: input 100% nao_pontuável → ZERO chamadas; cache com label
    sem_classe (custo zero) e relatório com sem_classe == total."""
    rows = _rows(4, nao_pontuavel=True)
    _escreve_mentions(paths, rows)
    fake = FakeOpenRouterClient()

    resumo = run_silver(MT, "x", cfg, fake, paths)

    assert fake.call_count == 0  # ZERO chamadas — nunca pontua (D-21)
    cache = pd.read_parquet(silver_cache_path(paths))
    assert len(cache) == 4
    assert (cache["label"] == "sem_classe").all()
    assert (cache["custo_usd"] == 0.0).all()
    assert (cache["confidence"].isna()).all()
    rep = json.loads(Path(resumo["relatorio"]).read_text(encoding="utf-8"))
    s = rep["stages"]
    assert (s["rotuladas"], s["pendentes"], s["sem_classe"], s["total"]) == (0, 0, 4, 4)
    assert s["rotuladas"] + s["pendentes"] + s["sem_classe"] == s["total"]


def test_probe_com_limit_nao_escreve_sem_classe_no_cache(paths, cfg):
    """Probe (--limit) toca SÓ pontuáveis: cache fica com o rótulo real; o
    relatório continua contando TODAS as nao_pontuáveis do parquet (D-21)."""
    rows = [_row(0), _row(1, nao_pontuavel=True), _row(2, nao_pontuavel=True)]
    _escreve_mentions(paths, rows)
    fake = FakeOpenRouterClient()

    resumo = run_silver(MT, "x", cfg, fake, paths, limit=1)

    assert fake.call_count == 1
    cache = pd.read_parquet(silver_cache_path(paths))
    assert len(cache) == 1  # só o rótulo real — probe não registra sem_classe
    assert cache.iloc[0]["label"] in ("positivo", "neutro", "negativo")
    rep = json.loads(Path(resumo["relatorio"]).read_text(encoding="utf-8"))
    assert rep["stages"]["sem_classe"] == 2  # contagem vem do parquet
    assert rep["stages"]["rotuladas"] + rep["stages"]["pendentes"] + \
        rep["stages"]["sem_classe"] == rep["stages"]["total"] == 3


def test_re_executar_o_mesmo_comando_com_limit_faz_zero_chamadas(paths, cfg):
    """Semântica do --limit no smoke: a janela são as primeiras N pontuáveis do
    parquet e HITs na janela contam para o limite — re-executar o MESMO
    comando com cache quente faz ZERO chamadas novas (a prova do Task 3 em
    produção; cortar só os pendentes re-rotularia N NOVOS a cada re-run)."""
    rows = _rows(10)
    _escreve_mentions(paths, rows)
    fake = FakeOpenRouterClient()

    r1 = run_silver(MT, "x", cfg, fake, paths, limit=5)
    assert r1["chamadas"] == 5

    r2 = run_silver(MT, "x", cfg, fake, paths, limit=5)  # MESMO comando

    assert fake.call_count == 5  # ZERO chamadas novas — contagem do mock
    assert r2["chamadas"] == 0
    assert r2["hits"] == 5
    assert len(_ledger(paths)) == 5  # ledger não cresce no re-run
    cache = pd.read_parquet(silver_cache_path(paths))
    assert len(cache) == 5


def test_ambiguous_vai_ao_prompt_normalmente(paths, cfg):
    """Menção ambiguous VAI ao prompt (o LLM julga o contexto — discretion
    D-26/D-20); só nao_pontuavel é barrada."""
    rows = [_row(0, ambiguous=True)]
    _escreve_mentions(paths, rows)
    fake = FakeOpenRouterClient()

    run_silver(MT, "x", cfg, fake, paths)

    assert fake.call_count == 1
    assert "ambígua" in fake.bodies[0]["state"]  # nota D-20 vai junto


def test_cap_de_custo_aborta_e_preserva_ledger(paths, cfg):
    """Custo sintético acumulado acima do cap → CostCapExceeded com o ledger
    preservado, rótulos já pagos persistidos e NENHUM relatório gravado."""
    rows = _rows(3)
    _escreve_mentions(paths, rows)
    fake = FakeOpenRouterClient(custo=0.3)  # 2 chamadas = US$0.60 > cap 0.50

    with pytest.raises(CostCapExceeded):
        run_silver(MT, "x", cfg, fake, paths)

    assert fake.call_count == 2
    ledger = _ledger(paths)
    assert len(ledger) == 2  # ledger PRESERVADO
    assert all(l["cost_usd"] == 0.3 for l in ledger)
    cache = pd.read_parquet(silver_cache_path(paths))
    assert len(cache) == 2  # rótulos pagos e validados persistidos
    # nenhum relatório: run abortado não grava identidade parcial
    assert not list(Path(paths.logs_cost).parent.glob("audit/silver-run-*.json"))


def test_cap_de_custo_pelo_cli_exit_1(paths):
    rows = _rows(3)
    _escreve_mentions(paths, rows)
    fake = FakeOpenRouterClient(custo=0.3)

    rc = silver(["--match", MT, "--source", "x"], paths=paths, client=fake)

    assert rc == 1  # violação de cap → exit 1


def test_truncation_flag_no_cache_e_ledger_e_span_integro_no_prompt(paths, cfg):
    """Comentário acima do cap é truncado PRESERVANDO o span íntegro, com
    truncado=True no cache E no ledger (nada some sem rastro)."""
    recheio = "x" * 1300
    texto = f"inicio {recheio} meio jogador-teste fim"
    row = _row(0)
    start = texto.index("jogador")
    row["text_original"] = texto
    row["spans"] = [[start, start + len("jogador-teste")]]
    _escreve_mentions(paths, [row])
    fake = FakeOpenRouterClient()

    run_silver(MT, "x", cfg, fake, paths)

    assert fake.call_count == 1
    state = fake.bodies[0]["state"]
    assert "«jogador-teste»" in state  # span íntegro no prompt
    assert len(state) < len(texto)  # comentário truncado
    cache = pd.read_parquet(silver_cache_path(paths))
    assert bool(cache.iloc[0]["truncado"]) is True
    ledger = _ledger(paths)
    assert ledger[0]["truncado"] is True


def test_taxa_de_falha_acima_de_2_por_cento_aborta(paths, cfg):
    """Taxa de falha de parse acumulada > 2% → run abortado (falha recorrente
    é sinal de prompt/schema, AI-SPEC §4b/§6) com ledger preservado."""
    rows = _rows(5)
    _escreve_mentions(paths, rows)
    fake = FakeOpenRouterClient(falhar_substring="jogador")  # TODAS falham

    with pytest.raises(FailureRateExceeded):
        run_silver(MT, "x", cfg, fake, paths)

    assert fake.call_count == 2  # 1 tentativa + 1 retry da 1ª menção
    assert len(_ledger(paths)) == 2  # ledger preservado
    # nenhum relatório: run abortado
    assert not list(Path(paths.logs_cost).parent.glob("audit/silver-run-*.json"))


# --- insumo ausente -------------------------------------------------------------------


def test_mentions_ausente_nomeia_o_extrator(paths, cfg):
    with pytest.raises(FileNotFoundError, match="termometro-extract"):
        run_silver(MT, "x", cfg, FakeOpenRouterClient(), paths)


# --- CLI: exit codes e entry point ----------------------------------------------------


def test_cli_silver_sucesso_com_client_falso(paths):
    rows = _rows(2)
    _escreve_mentions(paths, rows)
    fake = FakeOpenRouterClient()

    rc = silver(["--match", MT, "--source", "x"], paths=paths, client=fake)

    assert rc == 0
    assert fake.call_count == 2


def test_cli_silver_insumo_ausente_exit_2(paths):
    rc = silver(
        ["--match", "nao-existe", "--source", "x"],
        paths=paths,
        client=FakeOpenRouterClient(),
    )
    assert rc == 2


def test_cli_silver_sem_source_exit_2(paths):
    with pytest.raises(SystemExit) as e:
        silver(["--match", MT], paths=paths, client=FakeOpenRouterClient())
    assert e.value.code == 2


def test_cli_silver_limit_zero_exit_2(paths):
    with pytest.raises(SystemExit) as e:
        silver(
            ["--match", MT, "--source", "x", "--limit", "0"],
            paths=paths,
            client=FakeOpenRouterClient(),
        )
    assert e.value.code == 2


# --- 03-05 Task 1: modo treino (--all) — held-out estruturalmente fora (T-03E-01) ----


def test_held_out_match_ids_pinada_uniao_d37():
    """A constante é a UNIÃO D-37 (ida D-27 + volta) — divergência aqui quebra
    o verify do plano ('held-out diverge da decisão D-27/D-37')."""
    assert HELD_OUT_MATCH_IDS == frozenset({M_HO, M_HO2})


def test_match_held_out_e_recusado_com_zero_chamadas(paths, cfg):
    """Tentativa de silver sobre partida held-out (ida OU volta) → ValueError
    citando D-27/D-37/§2 ANTES de qualquer chamada (T-03E-01): o piloto do
    gold foi AVALIAÇÃO às cegas; o corpus silver de treino nunca as contém."""
    for mid in (M_HO, M_HO2):
        _escreve_mentions(paths, _rows(2, match_id=mid), match_id=mid)
        fake = FakeOpenRouterClient()
        with pytest.raises(ValueError, match="D-27/D-37"):
            run_silver(mid, "x", cfg, fake, paths)
        assert fake.call_count == 0
        assert _ledger(paths) == []


def test_cli_silver_match_held_out_exit_1(paths):
    """Recusa de regra (D-27/D-37/§2) pelo CLI → exit 1 (mold recusa de
    tupla: violação de regra é 1, uso inválido é 2)."""
    _escreve_mentions(paths, _rows(2, match_id=M_HO), match_id=M_HO)
    rc = silver(
        ["--match", M_HO, "--source", "x"],
        paths=paths,
        client=FakeOpenRouterClient(),
    )
    assert rc == 1


def test_pares_treino_descobre_pares_e_exclui_held_out(paths):
    """A lista de treino é DERIVADA dos mentions_*.parquet existentes (nunca
    lista manual) com as DUAS held-out excluídas em código (não por
    disciplina)."""
    _escreve_mentions(paths, _rows(2), match_id=MT, source="x")
    _escreve_mentions(paths, _rows(2, source="instagram"), match_id=MT, source="instagram")
    _escreve_mentions(paths, _rows(2, match_id=MT2), match_id=MT2)
    _escreve_mentions(paths, _rows(2, match_id=M_HO), match_id=M_HO)
    _escreve_mentions(paths, _rows(2, match_id=M_HO2), match_id=M_HO2)

    pares = pares_treino(paths)

    assert (MT, "x") in pares
    assert (MT, "instagram") in pares
    assert (MT2, "x") in pares
    assert all(m not in HELD_OUT_MATCH_IDS for m, _ in pares)
    assert len(pares) == 3


def test_all_itera_somente_treino_e_relatorio_afirma_disjuncao(paths, cfg):
    """Fixture com held-out + treino coexistindo: --all recusa a held-out
    (zero chamadas nela) e o relatório agregado carrega silver_match_ids com
    a disjunção AFIRMADA antes de gravar; contagens ESCOPADAS por corpus
    (soma das fatias == total do arquivo) e chamadas == pontuáveis pendentes
    (as nao_pontuáveis de treino não chamam — D-21)."""
    _escreve_mentions(
        paths,
        [_row(0), _row(1), _row(2, nao_pontuavel=True)],
        match_id=MT,
        source="x",
    )
    _escreve_mentions(paths, [_row(3, source="instagram")], match_id=MT, source="instagram")
    _escreve_mentions(paths, [_row(4, match_id=MT2), _row(5, nao_pontuavel=True, match_id=MT2)], match_id=MT2)
    _escreve_mentions(paths, _rows(9, match_id=M_HO), match_id=M_HO)  # held-out presente no dir
    fake = FakeOpenRouterClient()

    resumo = run_silver_all(cfg, fake, paths)

    # chamadas == pontuáveis pendentes de treino (2 + 1 + 1 = 4); os 9
    # pontuáveis da held-out NUNCA chamam; as 2 nao_pontuáveis não chamam (D-21)
    assert fake.call_count == 4
    cache = pd.read_parquet(silver_cache_path(paths))
    assert len(cache) == 6  # 4 rótulos + 2 sem_classe — NENHUMA linha da held-out
    assert (cache["match_id"] != M_HO).all()
    assert (cache["match_id"] != M_HO2).all()

    rep = json.loads(Path(resumo["relatorio"]).read_text(encoding="utf-8"))
    assert rep["silver_match_ids"] == sorted({MT, MT2})
    assert rep["disjuncao_held_out"] is True
    assert set(rep["silver_match_ids"]).isdisjoint(HELD_OUT_MATCH_IDS)
    por_pool = {(p["match_id"], p["source"]): p for p in rep["pools"]}
    assert por_pool[(MT, "x")]["stages"]["total"] == 3
    assert por_pool[(MT, "x")]["stages"]["sem_classe"] == 1
    assert por_pool[(MT, "instagram")]["stages"]["total"] == 1
    assert por_pool[(MT2, "x")]["stages"]["total"] == 2
    # contagem escopada: soma das fatias == total do arquivo
    soma_fatias = sum(p["stages"]["total"] for p in rep["pools"])
    assert soma_fatias == rep["stages"]["total"] == 6
    assert rep["chamadas"]["miss"] == 4 and rep["chamadas"]["hit"] == 0


def test_all_violacao_de_disjuncao_nao_grava_relatorio(paths, cfg, monkeypatch):
    """Defesa em profundidade (mold T-02C-01): mesmo que a descoberta seja
    forçada a incluir a held-out, o assert de disjunção dispara ANTES de
    qualquer chamada e NENHUM relatório é gravado."""
    import termometro.annotate.silver as silver_mod

    _escreve_mentions(paths, _rows(2, match_id=M_HO), match_id=M_HO)
    monkeypatch.setattr(silver_mod, "pares_treino", lambda _paths: [(M_HO, "x")])
    fake = FakeOpenRouterClient()

    with pytest.raises(ValueError, match="disjun"):
        run_silver_all(cfg, fake, paths)

    assert fake.call_count == 0
    assert not list(Path(paths.logs_cost).parent.glob("audit/silver-run-all-*.json"))


def test_all_cache_quente_zero_chamadas(paths, cfg):
    """Re-executar o --all completo com cache quente faz ZERO chamadas novas
    (critério 3 do ROADMAP em escala — cache por mention_id + tupla) e o
    ledger não cresce (hit não é chamada)."""
    _escreve_mentions(paths, _rows(3), match_id=MT)
    _escreve_mentions(paths, _rows(2, match_id=MT2), match_id=MT2)
    fake = FakeOpenRouterClient()

    r1 = run_silver_all(cfg, fake, paths)
    assert fake.call_count == 5

    r2 = run_silver_all(cfg, fake, paths)

    assert fake.call_count == 5  # ZERO chamadas novas — contagem do mock
    assert r2["chamadas"] == 0
    assert r2["hits"] == 5
    assert len(_ledger(paths)) == 5


def test_all_segunda_tupla_e_recusada_antes_de_qualquer_chamada(paths, cfg):
    """Parquet com >1 tupla distinta é erro de configuração (regra STATE em
    escala): cache pré-semeado com duas tuplas recusa o --all INTEIRO antes
    de qualquer chamada."""
    import termometro.annotate.silver as silver_mod

    _escreve_mentions(paths, _rows(2), match_id=MT)

    def _linha(i, model_id, prompt_version, label):
        return {
            "mention_id": f"{i:016x}",
            "match_id": MT,
            "source": "x",
            "model_id": model_id,
            "prompt_version": prompt_version,
            "label": label,
            "confidence": 0.9,
            "justificativa": "",
            "custo_usd": 0.0,
            "ts": "2026-09-29T00:00:00Z",
            "truncado": False,
        }

    registros = [
        _linha(0xAAAA + i, "outro/model", "v9", "positivo") for i in range(2)
    ] + [_linha(0xBBBB, MODEL_ID, "v1", "neutro")]
    silver_mod._gravar_cache(registros, silver_cache_path(paths))
    fake = FakeOpenRouterClient()

    with pytest.raises(ValueError, match="relabel-all"):
        run_silver_all(cfg, fake, paths)

    assert fake.call_count == 0


def test_relabel_all_faz_backup_do_cache_antes_de_zerar(paths, cfg):
    """O cache é ÚNICO por corpora (piloto do gold + treino no MESMO arquivo):
    --relabel-all zera o cache INTEIRO (regra STATE — a migração de tupla é
    do corpus todo), mas ANTES disso grava um .bak-<model_id>@<prompt_version>
    com o estado corrente (convenção .bak do 03-04 — nunca apagar histórico;
    primeiro vence: bak existente não é sobrescrito)."""
    rows = _rows(3)
    _escreve_mentions(paths, rows)
    fake = FakeOpenRouterClient()
    run_silver(MT, "x", cfg, fake, paths)
    assert fake.call_count == 3

    cfg_v2 = _cfg(prompt_version="v2")
    run_silver(MT, "x", cfg_v2, fake, paths, relabel_all=True)

    sufixo = f"{MODEL_ID.replace('/', '-')}@v1"
    bak = silver_cache_path(paths).with_name(
        silver_cache_path(paths).name + f".bak-{sufixo}"
    )
    assert bak.exists(), "backup do cache anterior ausente"
    df_bak = pd.read_parquet(bak)
    assert len(df_bak) == 3 and (df_bak["prompt_version"] == "v1").all()
    cache = pd.read_parquet(silver_cache_path(paths))
    assert len(cache) == 3 and (cache["prompt_version"] == "v2").all()
    # segundo relabel NÃO sobrescreve o bak (primeiro vence — histórico)
    run_silver(MT, "x", cfg, fake, paths, relabel_all=True)
    df_bak2 = pd.read_parquet(bak)
    assert (df_bak2["prompt_version"] == "v1").all()


def test_entry_point_registrado_no_pyproject():
    text = (PROJ_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "termometro-silver" in text
