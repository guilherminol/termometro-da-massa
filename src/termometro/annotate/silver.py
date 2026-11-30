"""Runner silver de produção (PIPE-04): cache pela tupla completa + ledger por
chamada + relatório com identidade afirmada (03-03, tracer).

Contratos:
- Cache pela tupla COMPLETA (D-24/D-34): `cache_key(mention_id, model_id,
  prompt_version) = "{mention_id}:{model_id}@{prompt_version}"` — legível no
  audit (mold RESEARCH Pattern 1); a chave é derivada da config, NUNCA digitada.
  Trocar QUALQUER componente da tupla = MISS integral.
- Regra STATE (proibição do plano): NUNCA misturar anotador no meio do corpus —
  cache existente com (model_id, prompt_version) != cfg RECUSA o run sem
  `--relabel-all` explícito (que zera o cache e re-rotula do zero). Os κs de
  tentativas antigas viram comparação no relatório, nunca rótulos conviventes.
- HIT pula SEM tocar o cliente (mold collect/cache.py); MISS grava NA HORA com
  durabilidade em arquivo — reescrita atômica do parquet inteiro a cada put
  (tmp .part + os.replace, mold cache.py; decisão de discretion do plano:
  barato o suficiente e atomicamente seguro na escala <= 1096 linhas).
- D-21: menção `nao_pontuavel` NUNCA chega ao prompt e NUNCA recebe classe —
  registrada com label="sem_classe" e ZERO chamadas. Em run completo ela entra
  no cache com label="sem_classe"; em probe (--limit), fica fora do cache (o
  probe toca só pontuáveis — o smoke do plano exige cache = só rótulos) e é
  contada no relatório do parquet de qualquer forma.
- Ledger por chamada (mold collect/cost_ledger.py — MESMO contrato, chaves do
  anotador): uma linha JSONL append-only em logs/cost/annotator-runs.jsonl POR
  CHAMADA de API (miss; hit não é chamada e não gasta — não appenda). Chamada
  com falha de parse TAMBÉM appenda: o custo é real; usage vem de judge_one só
  no caminho válido, então a linha de falha carrega cost None + notes (o teto
  de exposição dessa despesa invisível é o guardrail de taxa de falha abaixo).
- Guardrails online (AI-SPEC §4b/§6): cap de custo por run checado A CADA
  chamada contra a soma do ledger (CostCapExceeded, ledger preservado); 1
  retry de aplicação com hint; 2ª falha na mesma menção vira pendente (nada
  não validado é gravado); taxa de falha acumulada > 2% aborta o run
  (FailureRateExceeded).
- Relatório logs/audit/silver-run-<run_id>.json (anti-clobber por run_id —
  runs diferentes nunca se sobrescrevem): identidade
  rotuladas + pendentes + sem_classe == total AFIRMADA antes de gravar (mold
  T-02C-01 — relatório que não fecha não é gravado); carrega a tupla, os
  contadores de falha, o custo total do run e o hash SHA-256 do template do
  prompt (instructions_hash).

O cliente é INJETÁVEL (mesma interface do transporte real — judge_one é o
ÚNICO ponto de chamada; nada aqui re-implementa HTTP). Este módulo NUNCA
recebe nem imprime o objeto Settings (T-01-01).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import json  # noqa: E402  (após o setdefault de PYTHONUTF8)
import time  # noqa: E402
import uuid  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from termometro.aliases import load_aliases  # noqa: E402
from termometro.annotate.client import (  # noqa: E402
    RETRY_HINT,
    judge_one_with_rate_limit_retry,
)
from termometro.annotate.prompt import (  # noqa: E402
    build_mention_prompt,
    instructions_hash,
    truncate_preserving_span,
)
from termometro.annotation_app.sampling import HELD_OUT_MATCH_IDS  # noqa: E402

# Reexport (03-05): a constante ÚNICA da união D-37 vive em
# annotation_app.sampling (fonte já consumida pelo κ piloto); silver.py a
# importa/reexporta para que o caminho de treino e os testes compartilhem a
# MESMA verdade — nunca uma lista paralela de partidas held-out.

# Cache ÚNICO por corpora (piloto do gold D-37 e treino do 03-05 gravam NO
# MESMO arquivo): match_id/source escopam as contagens e asserções por corpus.
CACHE_FILE = "silver_labels.parquet"

# Rótulo D-21 para menção nao_pontuável — nunca é classe de sentimento.
SEM_CLASSE = "sem_classe"

# Limiar de abort por falha de parse acumulada (AI-SPEC §4b/§6) — o check
# online entra na Task 2; o limiar já fica pinado aqui como contrato.
LIMIAR_FALHA = 0.02

# As 11 colunas do cache silver PINADAS na ordem — identidade + tupla nas 5
# primeiras (scope/audit por corpus e por anotador).
SILVER_LABEL_COLUMNS = (
    "mention_id",
    "match_id",
    "source",
    "model_id",
    "prompt_version",
    "label",
    "confidence",
    "justificativa",
    "custo_usd",
    "ts",
    "truncado",
)

# Chaves do ledger do anotador — réplica EXATA do molde cost_ledger.LEDGER_KEYS
# (ts/run_id/.../notes) com as chaves de chamada LLM do PIPE-04.
SILVER_LEDGER_KEYS = (
    "ts",
    "run_id",
    "match_id",
    "source",
    "mention_id",
    "model_id",
    "prompt_version",
    "prompt_tokens",
    "completion_tokens",
    "cost_usd",
    "cache",
    "truncado",
    "notes",
)

LEDGER_FILE = "annotator-runs.jsonl"


class CostCapExceeded(ValueError):
    """Soma dos custos do run (ledger) excedeu cfg.cost_cap_usd — run abortado
    com o ledger preservado para auditoria (guardrail AI-SPEC §6)."""


class FailureRateExceeded(ValueError):
    """Taxa de falha de parse acumulada > LIMIAR_FALHA (2%) — falha recorrente
    é sinal de prompt/schema, não de dado; run abortado (AI-SPEC §4b/§6)."""


def recusar_held_out(match_id: str) -> None:
    """RECUSA partida held-out (ida OU volta — união D-37) no caminho silver.

    Regra D-27/D-37/protocolo-gold.md §2 em CÓDIGO (T-03E-01 — a garantia não
    é disciplina): o piloto do gold foi AVALIAÇÃO às cegas contra o gold; o
    corpus silver de treino NUNCA contém as partidas held-out — rodar silver
    sobre elas contaminaria o único juiz cego do projeto. Disparada ANTES de
    qualquer leitura de insumo ou chamada (violação de regra → ValueError;
    CLI converte em exit 1)."""
    if match_id in HELD_OUT_MATCH_IDS:
        raise ValueError(
            f"partida held-out recusada no caminho silver: {match_id} ∈ "
            f"HELD_OUT_MATCH_IDS {sorted(HELD_OUT_MATCH_IDS)} — regra "
            "D-27/D-37 (protocolo-gold.md §2): o piloto do gold foi AVALIAÇÃO "
            "às cegas e o corpus silver de treino NUNCA contém as partidas "
            "held-out (ida e volta da união D-37) — contaminaria o único juiz "
            "cego do projeto (T-03E-01). O modo treino é `termometro-silver "
            "--all` (exclusão estrutural em código, não por convenção manual)."
        )


def pares_treino(paths) -> list[tuple[str, str]]:
    """Descobre os pares (match_id, source) de TREINO a partir dos
    mentions_*.parquet EXISTENTES em data/interim — a lista de treino é
    derivada do disco, NUNCA digitada à mão (mesmo princípio dos pools do
    gold build). Qualquer match_id em HELD_OUT_MATCH_IDS (união D-37: ida
    D-27 + volta) é EXCLUÍDO estruturalmente (T-03E-01) — o filtro é a
    constante compartilhada, não uma convenção manual."""
    pares: list[tuple[str, str]] = []
    for p in sorted(Path(paths.data_interim).glob("mentions_*.parquet")):
        nome = p.name[len("mentions_"):-len(".parquet")]
        match_id, source = nome.rsplit("_", 1)
        if match_id in HELD_OUT_MATCH_IDS:
            continue
        pares.append((match_id, source))
    return sorted(pares)


def _backup_antes_de_zerar(cache_path: Path) -> Path | None:
    """Backup `.bak-<model_id>@<prompt_version>` do cache ÚNICO ANTES de o
    --relabel-all zerá-lo (convenção .bak do 03-04 — NUNCA apagar histórico).

    O cache é compartilhado por corpora (piloto do gold D-37 + treino do
    03-05 no MESMO arquivo): o zero destruiria a fatia do piloto sem rastro.
    O sufixo do bak é a tupla LIDA DO CONTEÚDO (o bak carrega os rótulos da
    tupla antiga — mold `.bak-...@v5` do 03-04), não a config que chega.
    Cache ausente ou vazio → nada a preservar (None). Primeiro vence: bak
    existente NUNCA é sobrescrito (o histórico da primeira migração fica)."""
    if not cache_path.exists():
        return None
    registros = _ler_cache(cache_path)
    if not registros:
        return None
    primeira = registros[0]
    sufixo = (
        f"{str(primeira.get('model_id') or 'desconhecido').replace('/', '-')}"
        f"@{primeira.get('prompt_version') or 'desconhecido'}"
    )
    bak = cache_path.with_name(cache_path.name + f".bak-{sufixo}")
    if bak.exists():
        return bak  # primeiro vence — o histórico anterior permanece
    import shutil  # stdlib — cópia byte a byte do estado corrente

    shutil.copy2(cache_path, bak)
    return bak


def cache_key(mention_id: str, model_id: str, prompt_version: str) -> str:
    """Chave do cache silver: "{mention_id}:{model_id}@{prompt_version}".

    Legível no audit (mold RESEARCH Pattern 1) e derivada SEMPRE da config
    (AnnotatorConfig) — nunca digitada à mão. Componente novo na tupla (D-24:
    model_id + prompt_version ao lado do mention_id determinístico do extrator)
    = chave nova = MISS integral, nunca convivência de anotadores.
    """
    return f"{mention_id}:{model_id}@{prompt_version}"


def silver_cache_path(paths) -> Path:
    """Caminho do cache ÚNICO: data/gold/silver/silver_labels.parquet."""
    return Path(paths.data_gold) / "silver" / CACHE_FILE


def silver_audit_path(paths) -> Path:
    """Caminho do parquet da auditoria RIGOR-05 (03-05):
    data/gold/silver/silver_audit.parquet — mesmo diretório do cache, nome
    vindo da constante do store (schema pinado de AUDIT_COLUMNS)."""
    from termometro.annotation_app.store import SILVER_AUDIT_NAME

    return Path(paths.data_gold) / "silver" / SILVER_AUDIT_NAME


def _ts() -> str:
    """Timestamp UTC no formato do ledger (mold cost_ledger)."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sans_nan(row: dict) -> dict:
    """Normaliza NaN → None em uma row lida de Parquet (mold cli.py — pandas 3
    devolve None como float('nan') no round-trip e NaN é truthy, Pitfall 10)."""
    return {
        k: (None if isinstance(v, float) and pd.isna(v) else v)
        for k, v in row.items()
    }


def _ler_cache(cache_path: Path) -> list[dict]:
    """Lê o cache silver ([] se ausente) tolerante ao round-trip do Parquet."""
    if not cache_path.exists():
        return []
    df = pd.read_parquet(cache_path)
    return [_sans_nan(r) for r in df.to_dict("records")]


def _gravar_cache(registros: list[dict], cache_path: Path) -> Path:
    """Reescrita ATÔMICA do cache inteiro (tmp .part + os.replace, mold
    cache.py): crash no meio da escrita nunca deixa parquet parcial no destino.
    Barato nesta escala (<= 1096 linhas — decisão registrada no plano).

    No Windows, `os.replace` falha com PermissionError (WinError 5 — acesso
    negado) quando o destino está transitoriamente aberto por OUTRO processo
    (leitura de monitor, antivírus, indexador) — locks de milissegundos que
    derrubariam um run de centenas de chamadas já pagas (crash real do piloto
    do 03-04, cache na linha 184). Retry CURTO com backoff (5 tentativas,
    0.2s..1.6s): a despesa e os rótulos persistidos até o último put ficam
    intactos e o re-run do mesmo comando é cache-first (zero recobrança)."""
    df = pd.DataFrame.from_records(registros, columns=list(SILVER_LABEL_COLUMNS))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.parent / (cache_path.name + ".part")
    df.to_parquet(tmp)
    for attempt in range(1, 6):
        try:
            os.replace(tmp, cache_path)
            return cache_path
        except PermissionError:
            if attempt == 5:
                raise  # falha definitiva: .part fica para inspeção, nada parcial no destino
            time.sleep(min(0.2 * 2 ** (attempt - 1), 1.6))
    return cache_path


def _append_ledger(entry: dict, ledger_path: Path) -> Path:
    """Appenda UMA linha no ledger de anotação (append-only; mold EXATO de
    collect/cost_ledger.append_run com as chaves SILVER_LEDGER_KEYS)."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    row = {key: entry.get(key) for key in SILVER_LEDGER_KEYS}
    if row.get("ts") is None:
        row["ts"] = _ts()
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return ledger_path


def run_silver(
    match_id: str,
    source: str,
    cfg,
    client,
    paths,
    limit: int | None = None,
    relabel_all: bool = False,
) -> dict:
    """Runner silver de UM par match×source — cache-first por tupla completa.

    Fluxo (mold collect/cache.py): lê o mentions parquet do extrator (ausente →
    FileNotFoundError nomeando `termometro-extract`), carrega o cache silver se
    existir, RECUSA segunda tupla de anotador sem `relabel_all`, e processa as
    rows em ordem: nao_pontuável → sem_classe com ZERO chamadas (D-21, nunca ao
    prompt); pontuável com HIT no cache → pula SEM tocar o cliente; pontuável
    pendente → MISS: prompt → judge_one → persiste NA HORA (parquet atômico) +
    linha de ledger. `limit` corta a JANELA do scan às primeiras N pontuáveis
    do parquet (HITs na janela contam para o limite — re-executar o MESMO
    comando com cache quente faz ZERO chamadas novas; smoke/probe).

    Guardrails (AI-SPEC §4b/§6): cap de custo por chamada (CostCapExceeded, o
    rótulo já pago e validado é persistido antes do abort); 1 retry de
    aplicação com RETRY_HINT; 2ª falha de parse na mesma menção vira pendente
    (nada não validado é gravado); taxa de falha > 2% aborta
    (FailureRateExceeded). Relatório gravado SÓ com a identidade
    rotuladas + pendentes + sem_classe == total afirmada (T-02C-01).

    Devolve resumo {run_id, match_id, source, total, rotuladas, pendentes,
    sem_classe, chamadas, hits, n_retries, custo_total_usd, truncados,
    relatorio, cache}.
    """
    if limit is not None and limit < 1:
        raise ValueError(f"--limit deve ser >= 1 quando informado (recebido {limit})")
    # (0) partida held-out NUNCA entra no caminho silver (D-27/D-37/§2 — T-03E-01:
    # recusa ANTES de qualquer leitura de insumo ou chamada de API)
    recusar_held_out(match_id)
    mentions_path = Path(paths.data_interim) / f"mentions_{match_id}_{source}.parquet"
    if not mentions_path.exists():
        raise FileNotFoundError(
            f"mentions parquet não encontrado: {mentions_path} — rode "
            f"`uv run termometro-extract --match {match_id} --source {source}` "
            "antes do silver (o runner lê SOMENTE o mentions parquet do extrator)"
        )
    cache_path = silver_cache_path(paths)
    ledger_path = Path(paths.logs_cost) / LEDGER_FILE

    # (a) cache existente + recusa de segunda tupla (regra STATE) ANTES de
    # qualquer chamada; --relabel_all zera o cache e re-rotula do zero — com
    # backup .bak PRÉVIO do estado corrente (o cache é ÚNICO por corpora e o
    # zero destruiria a fatia do piloto sem rastro; primeiro vence).
    backup = _backup_antes_de_zerar(cache_path) if relabel_all else None
    registros = [] if relabel_all else _ler_cache(cache_path)
    tuplas_existentes = {
        (r.get("model_id"), r.get("prompt_version")) for r in registros
    }
    if tuplas_existentes and tuplas_existentes != {
        (cfg.model_id, cfg.prompt_version)
    }:
        raise ValueError(
            f"cache silver existente com OUTRA tupla de anotador: "
            f"{sorted(tuplas_existentes)} != ({cfg.model_id!r}, "
            f"{cfg.prompt_version!r}) da config — regra STATE: nunca misturar "
            "anotador no meio do corpus; use um output novo ou --relabel-all "
            "explícito (zera o cache e re-rotula do zero)"
        )

    df = pd.read_parquet(mentions_path)
    rows = [_sans_nan(r) for r in df.to_dict("records")]
    total = len(rows)

    def _key(row: dict) -> str:
        return cache_key(row["mention_id"], cfg.model_id, cfg.prompt_version)

    keys_cache = {_key(r) for r in registros}
    # slug → cargo (position de aliases.yaml): insumo do prompt role-aware v5
    # (candidato D-35); a v4 o ignora — builder byte-idêntico ao congelado.
    cargos = {p.slug: (p.position or "jogador") for p in load_aliases().players}
    probe = limit is not None
    if limit is None:
        alvo_keys = {
            _key(r)
            for r in rows
            if not r.get("nao_pontuavel") and _key(r) not in keys_cache
        }
    else:
        # --limit N corta a JANELA do scan às primeiras N pontuáveis do
        # parquet — HITs na janela contam para o limite: re-executar o MESMO
        # comando com cache quente faz ZERO chamadas novas (prova do smoke do
        # Task 3; cortar só os pendentes re-rotularia N NOVOS a cada re-run)
        janela = [r for r in rows if not r.get("nao_pontuavel")][:limit]
        alvo_keys = {_key(r) for r in janela if _key(r) not in keys_cache}

    run_id = uuid.uuid4().hex[:12]
    run_cost = 0.0
    n_miss = n_hit = n_retries = n_pendentes = n_truncados = 0
    pendentes_ids: list[str] = []

    for row in rows:
        key = _key(row)
        # (b) D-21: nao_pontuável NUNCA chega ao prompt e NUNCA dispara chamada
        # — registrada com label=sem_classe e ZERO chamadas (cache só em run
        # completo; probe com --limit toca só pontuáveis — ver docstring)
        if row.get("nao_pontuavel"):
            if not probe and key not in keys_cache:
                registros.append(
                    {
                        "mention_id": row["mention_id"],
                        "match_id": match_id,
                        "source": source,
                        "model_id": cfg.model_id,
                        "prompt_version": cfg.prompt_version,
                        "label": SEM_CLASSE,
                        "confidence": None,
                        "justificativa": "",
                        "custo_usd": 0.0,
                        "ts": _ts(),
                        "truncado": False,
                    }
                )
                keys_cache.add(key)
                _gravar_cache(registros, cache_path)
            continue
        # (c) HIT: pula SEM tocar o cliente (mold cache.py)
        if key in keys_cache:
            n_hit += 1
            continue
        if key not in alvo_keys:
            continue  # cortado pelo --limit — segue pendente
        # (d) MISS: prompt → judge (1 retry de aplicação com hint, §4b) →
        # persiste NA HORA. O cargo do perfil (aliases.yaml) só entra no
        # prompt na v5 (role-aware, candidato D-35) — na v4 é ignorado pelo
        # builder, que permanece byte-idêntico ao congelado.
        prompt = build_mention_prompt(
            row,
            prompt_version=cfg.prompt_version,
            cargo=cargos.get(row.get("player_slug")),
        )
        _, _, truncado = truncate_preserving_span(
            str(row.get("text_original") or ""), row.get("spans")
        )
        judgment = None
        usage: dict = {}
        for attempt in (1, 2):
            hint = RETRY_HINT if attempt == 2 else None
            try:
                judgment, usage = judge_one_with_rate_limit_retry(
                    client, cfg, prompt, hint=hint
                )
                break
            except ValidationError:
                judgment = None
                # a chamada falha de parse é DESPESA REAL: linha de ledger com
                # cost None + notes (usage só vem do judge no caminho válido)
                _append_ledger(
                    {
                        "run_id": run_id,
                        "match_id": match_id,
                        "source": source,
                        "mention_id": row["mention_id"],
                        "model_id": cfg.model_id,
                        "prompt_version": cfg.prompt_version,
                        "cache": "miss",
                        "truncado": bool(truncado),
                        "notes": f"parse_invalido (tentativa {attempt}/2)",
                    },
                    ledger_path,
                )
                if attempt == 1:
                    n_retries += 1
        if judgment is None:
            # 2 falhas na mesma menção → pendente (cache MISS; nada não
            # validado é gravado) + abort se a taxa acumulada > 2% (§4b/§6:
            # falha recorrente é sinal de prompt/schema, não de dado)
            n_pendentes += 1
            pendentes_ids.append(row["mention_id"])
            taxa = n_pendentes / total
            if taxa > LIMIAR_FALHA:
                raise FailureRateExceeded(
                    f"taxa de falha de parse acumulada {n_pendentes}/{total} = "
                    f"{taxa:.1%} > 2% — falha recorrente é sinal de prompt/"
                    "schema (AI-SPEC §4b/§6), não de dado; run abortado com o "
                    f"ledger preservado ({ledger_path})"
                )
            continue
        custo = usage.get("cost")
        _append_ledger(
            {
                "run_id": run_id,
                "match_id": match_id,
                "source": source,
                "mention_id": row["mention_id"],
                "model_id": cfg.model_id,
                "prompt_version": cfg.prompt_version,
                "prompt_tokens": usage.get("input_tokens"),
                "completion_tokens": usage.get("output_tokens"),
                "cost_usd": custo,
                "cache": "miss",
                "truncado": bool(truncado),
                "notes": "retry_aplicacao (2/2)" if attempt == 2 else None,
            },
            ledger_path,
        )
        n_miss += 1
        if truncado:
            n_truncados += 1
        registros.append(
            {
                "mention_id": row["mention_id"],
                "match_id": match_id,
                "source": source,
                "model_id": cfg.model_id,
                "prompt_version": cfg.prompt_version,
                "label": judgment.label,
                "confidence": float(judgment.confidence),
                "justificativa": judgment.justificativa,
                "custo_usd": float(custo) if custo is not None else None,
                "ts": _ts(),
                "truncado": bool(truncado),
            }
        )
        keys_cache.add(key)
        _gravar_cache(registros, cache_path)  # persiste NA HORA (atômico)
        # (e) cap de custo por chamada contra a soma do run (ledger) — checado
        # DEPOIS de persistir o rótulo já pago e validado (nada se perde)
        if custo is not None:
            run_cost += float(custo)
        if run_cost > cfg.cost_cap_usd:
            raise CostCapExceeded(
                f"cap de custo excedido: US${run_cost:.6f} > "
                f"US${cfg.cost_cap_usd:.2f} (configs/annotator.yaml) — run "
                f"abortado com o ledger preservado ({ledger_path})"
            )

    # (e) identidade do run AFIRMADA antes de gravar o relatório (T-02C-01)
    rotuladas = sum(
        1
        for row in rows
        if not row.get("nao_pontuavel") and _key(row) in keys_cache
    )
    sem_classe = sum(1 for row in rows if row.get("nao_pontuavel"))
    pendentes = total - rotuladas - sem_classe
    if rotuladas + pendentes + sem_classe != total:
        raise ValueError(
            f"identidade do run violada: rotuladas ({rotuladas}) + pendentes "
            f"({pendentes}) + sem_classe ({sem_classe}) != total ({total}); "
            "relatório que não fecha não é gravado (T-02C-01)"
        )

    report = {
        "run_id": run_id,
        "match_id": match_id,
        "source": source,
        "tupla": {
            "model_id": cfg.model_id,
            "model_version": cfg.model_version,
            "prompt_version": cfg.prompt_version,
            "transport": cfg.transport,
        },
        "template_sha256": instructions_hash(),
        "limit": limit,
        "relabel_all": bool(relabel_all),
        **(
            {
                "relabel_backup": backup.relative_to(Path(paths.root)).as_posix()
                if backup is not None and backup.is_relative_to(Path(paths.root))
                else (str(backup) if backup is not None else None)
            }
        ),
        "stages": {
            "total": total,
            "rotuladas": rotuladas,
            "pendentes": pendentes,
            "sem_classe": sem_classe,
        },
        "falhas": {
            "n_retries": n_retries,
            "n_pendentes": n_pendentes,
            "taxa_falha": round(n_pendentes / total, 4) if total else 0.0,
            "limiar": LIMIAR_FALHA,
        },
        "chamadas": {
            "miss": n_miss,
            "hit": n_hit,
            "custo_total_usd": round(run_cost, 10),
        },
        "truncados": n_truncados,
        "pendentes_ids": pendentes_ids,
        "cache": {
            "path": cache_path.relative_to(Path(paths.root)).as_posix()
            if cache_path.is_relative_to(Path(paths.root))
            else str(cache_path),
            "linhas": len(registros),
        },
    }
    # anti-clobber por run_id: runs diferentes nunca se sobrescrevem
    report_dir = Path(paths.logs_cost).parent / "audit"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"silver-run-{run_id}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "run_id": run_id,
        "match_id": match_id,
        "source": source,
        "total": total,
        "rotuladas": rotuladas,
        "pendentes": pendentes,
        "sem_classe": sem_classe,
        "chamadas": n_miss,
        "hits": n_hit,
        "n_retries": n_retries,
        "custo_total_usd": round(run_cost, 10),
        "truncados": n_truncados,
        "relatorio": report_path,
        "cache": cache_path,
    }


def run_silver_all(cfg, client, paths, relabel_all: bool = False) -> dict:
    """Runner silver de TREINO em escala (03-05, PIPE-04): itera TODOS os
    pares (match_id, source) de mentions_*.parquet EXISTENTES via
    `pares_treino` — as partidas held-out (união D-37: ida D-27 + volta) são
    excluídas ESTRUTURALMENTE pela constante HELD_OUT_MATCH_IDS (T-03E-01:
    exclusão em código, não por convenção manual).

    Cada par passa pelo MESMO `run_silver` da tupla congelada do gate (cache
    por tupla completa, ledger por chamada, guardrails AI-SPEC §4b/§6 —
    reuso integral, nada re-implementado). O relatório AGREGADO
    `logs/audit/silver-run-all-<run_id>.json` (anti-clobber por run_id)
    carrega `silver_match_ids` (lista de match_ids) e AFIRMA
    `silver_match_ids ∩ HELD_OUT_MATCH_IDS == vazio` ANTES de gravar (mold
    T-02C-01 — violação → ValueError, NENHUM arquivo; defesa em profundidade:
    `pares_treino` já exclui). As contagens são ESCOPADAS por corpus
    (match_id/source do schema do 03-03): a soma das fatias == o total do
    arquivo é afirmada no relatório.

    Devolve resumo agregado {run_id, pares, silver_match_ids, pools, stages
    agregados, chamadas, hits, custo_total_usd, relatorio, cache}.
    """
    pares = pares_treino(paths)
    if not pares:
        raise FileNotFoundError(
            f"nenhum mentions_*.parquet em {Path(paths.data_interim)} — rode "
            "`uv run termometro-extract --all` antes do silver em escala (a "
            "lista de treino é derivada dos parquets existentes, nunca manual)"
        )
    silver_match_ids = sorted({m for m, _ in pares})
    # disjunção com a held-out AFIRMADA ANTES de qualquer chamada (T-03E-01)
    intersecao = sorted(set(silver_match_ids) & HELD_OUT_MATCH_IDS)
    if intersecao:
        raise ValueError(
            f"disjunção com a held-out violada: {intersecao} ∈ "
            f"HELD_OUT_MATCH_IDS {sorted(HELD_OUT_MATCH_IDS)} (D-27/D-37) — o "
            "modo --all NUNCA itera partida held-out; run não parte e NENHUM "
            "relatório é gravado (T-03E-01)"
        )

    run_id = uuid.uuid4().hex[:12]
    pools: list[dict] = []
    soma = {"total": 0, "rotuladas": 0, "pendentes": 0, "sem_classe": 0}
    chamadas = hits = 0
    custo_total = 0.0
    relatorios_por_pool: list[str] = []
    for i, (match_id, source) in enumerate(pares):
        # com relabel_all, SOMENTE o 1º par zera o cache (o run_silver dele
        # grava o backup .bak do estado completo antes do zero) — os pares
        # seguintes seguem incrementais, senão cada par apagaria os rótulos
        # do par anterior no MESMO run
        r = run_silver(
            match_id,
            source,
            cfg,
            client,
            paths,
            relabel_all=bool(relabel_all and i == 0),
        )
        pools.append(
            {
                "match_id": r["match_id"],
                "source": r["source"],
                "run_id": r["run_id"],
                "stages": {
                    "total": r["total"],
                    "rotuladas": r["rotuladas"],
                    "pendentes": r["pendentes"],
                    "sem_classe": r["sem_classe"],
                },
                "chamadas": r["chamadas"],
                "hits": r["hits"],
                "custo_total_usd": r["custo_total_usd"],
            }
        )
        relatorios_por_pool.append(
            r["relatorio"].relative_to(Path(paths.root)).as_posix()
            if r["relatorio"].is_relative_to(Path(paths.root))
            else str(r["relatorio"])
        )
        soma["total"] += r["total"]
        soma["rotuladas"] += r["rotuladas"]
        soma["pendentes"] += r["pendentes"]
        soma["sem_classe"] += r["sem_classe"]
        chamadas += r["chamadas"]
        hits += r["hits"]
        custo_total += r["custo_total_usd"]

    # identidade agregada AFIRMADA antes de gravar (mold T-02C-01): a soma
    # das fatias por corpus == o total do arquivo do modo treino
    if soma["rotuladas"] + soma["pendentes"] + soma["sem_classe"] != soma["total"]:
        raise ValueError(
            f"identidade do modo --all violada: rotuladas ({soma['rotuladas']}) "
            f"+ pendentes ({soma['pendentes']}) + sem_classe "
            f"({soma['sem_classe']}) != total ({soma['total']}); relatório que "
            "não fecha não é gravado (T-02C-01)"
        )

    cache_path = silver_cache_path(paths)
    report = {
        "run_id": run_id,
        "modo": "all",
        "tupla": {
            "model_id": cfg.model_id,
            "model_version": cfg.model_version,
            "prompt_version": cfg.prompt_version,
            "transport": cfg.transport,
        },
        "template_sha256": instructions_hash(),
        "relabel_all": bool(relabel_all),
        "silver_match_ids": silver_match_ids,
        "disjuncao_held_out": set(silver_match_ids).isdisjoint(HELD_OUT_MATCH_IDS),
        "pools": pools,
        "stages": dict(soma),
        "chamadas": {
            "miss": chamadas,
            "hit": hits,
            "custo_total_usd": round(custo_total, 10),
        },
        "relatorios_por_pool": relatorios_por_pool,
        "cache": {
            "path": cache_path.relative_to(Path(paths.root)).as_posix()
            if cache_path.is_relative_to(Path(paths.root))
            else str(cache_path),
        },
    }
    report_dir = Path(paths.logs_cost).parent / "audit"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"silver-run-all-{run_id}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "run_id": run_id,
        "pares": len(pares),
        "silver_match_ids": silver_match_ids,
        "pools": pools,
        "total": soma["total"],
        "rotuladas": soma["rotuladas"],
        "pendentes": soma["pendentes"],
        "sem_classe": soma["sem_classe"],
        "chamadas": chamadas,
        "hits": hits,
        "custo_total_usd": round(custo_total, 10),
        "relatorio": report_path,
        "cache": cache_path,
    }
