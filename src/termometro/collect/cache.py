"""Wrapper cache-first de coleta (COLETA-03, Pattern 1).

Contratos:
- cache_key EXATO da Pattern 1: sha256("{actor_id}|{json(run_input, sort_keys)}")[:12].
- RECUSA run_input sem teto explícito (maxItems/resultsLimit) ANTES de qualquer
  chamada — o default do actor é Infinity (Pitfall 1, T-01-05).
- Lookup de data/raw/<source>/<match_id>/<cache_key>/raw.jsonl ANTES do cliente:
  HIT (raw + run_meta não-vazio) retorna o arquivo e registra no ledger SEM
  tocar o cliente (zero crédito).
- MISS chama o client, baixa os itens no MESMO fluxo do call() (retenção Apify
  free = 7 dias, Pitfall 2), grava raw.jsonl write-once de forma ATÔMICA
  (utf-8, ensure_ascii=False; tmp .part + os.replace — CR-03/Gap 2) e SÓ DEPOIS
  grava run_meta.json (run_id, actor_id, input, usage, fetched_at). Crash no
  meio do download NUNCA deixa raw.jsonl/run_meta.json no destino.
- raw.jsonl ÓRFÃO (sem run_meta irmão) nunca é hit: é removido e a coleta
  re-executa do zero (CR-03/Gap 2).
- Todo run (hit ou miss) appenda UMA linha no ledger (usage_total_usd).
- Snapshots raw são write-once: correções são runs incrementais NOVOS (novas
  chaves de cache), nunca re-execução que sobrescreva (proibição do plano).

O cliente é INJETÁVEL (parâmetro `client`): o FakeApifyClient dos testes e o
ApifyClient real (plano 01-02) compartilham a mesma interface — trocar um pelo
outro não muda arquitetura.
"""

import hashlib
import json
import os
import time
from pathlib import Path

from termometro.collect.cost_ledger import append_run

# Chaves que contam como teto explícito (X usa maxItems; actor IG OFICIAL usa
# resultsLimit; actor IG DEDICADO — G-2 — usa limitPerSource).
CAP_KEYS = ("maxItems", "resultsLimit", "limitPerSource")


class MissingCapError(ValueError):
    """run_input sem teto explícito — recusado antes de qualquer chamada."""


def cache_key(actor_id: str, run_input: dict) -> str:
    """Chave de cache estável: sha256(actor_id + json canônico sort_keys)[:12]."""
    canonical = json.dumps(run_input, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(f"{actor_id}|{canonical}".encode("utf-8")).hexdigest()[:12]


def _run_as_dict(run) -> dict:
    """Normaliza o retorno de actor().call() — A2 confirmada no 1º run real (spike
    01-02): o apify-client 3.x devolve objeto pydantic (Run) cujo model_dump()
    carrega os campos em snake_case (usage_total_usd, default_dataset_id); o
    cliente simulado dos testes devolve dict puro. Aceita ambos."""
    if isinstance(run, dict):
        return run
    dump = run.model_dump() if hasattr(run, "model_dump") else None
    return dump if isinstance(dump, dict) else {}


def _usage_total_usd(run: dict):
    """Custo total do run com fallbacks (A2: chaves confirmadas no 1º run real —
    o objeto real do cliente carrega usage_total_usd em snake_case)."""
    if not isinstance(run, dict):
        return None
    for key in ("usageTotalUsd", "usage_total_usd", "usageUsd", "usage_usd"):
        if run.get(key) is not None:
            return run[key]
    usage = run.get("usage")
    if isinstance(usage, dict):
        for key in ("totalUsd", "total_usd", "usageUsd", "usage_usd"):
            if usage.get(key) is not None:
                return usage[key]
    return None


def collect_post(
    client,
    actor_id: str,
    run_input: dict,
    match_id: str,
    source: str,
    out_dir: Path | str,
    ledger_path: Path | str | None = None,
) -> tuple[Path, str]:
    """Executa UMA coleta por post, cache-first.

    Retorna a tupla (raw_file, cache_status), com cache_status em
    {"hit", "miss"} — a CLI usa o status real para a proveniência do audit
    trail (WR-01).

    Unidade de cache = 1 post (1 run_input por URL): adicionar um post à partida
    reusa o cache dos irmãos em vez de re-pagar a partida inteira (Pattern 1).
    """
    # (a) teto explícito obrigatório — recusa ANTES de qualquer chamada
    if not any(key in run_input for key in CAP_KEYS):
        raise MissingCapError(
            "run_input sem teto explícito: defina 'maxItems' (ou 'resultsLimit') — "
            "o default do actor é Infinity e o custo escala com os itens "
            "(Pitfall 1, T-01-05)"
        )

    key = cache_key(actor_id, run_input)
    run_dir = Path(out_dir) / source / match_id / key
    raw_file = run_dir / "raw.jsonl"
    n_items = 0
    run_id = None
    usage_total_usd = None
    usage_usd = None

    cache_status = "miss"
    meta: dict = {}
    if raw_file.exists():
        meta = read_run_meta(raw_file)
        if not meta:
            # Órfão (CR-03/Gap 2): raw.jsonl sem run_meta irmão é resíduo de
            # download interrompido — NUNCA é hit. Descarta e segue o caminho
            # de MISS normal (re-coleta do zero); nenhuma linha de ledger é
            # gravada para o estado órfão em si.
            raw_file.unlink(missing_ok=True)
            meta = {}
        else:
            # (b) HIT: lê o arquivo local e registra no ledger — o cliente NUNCA é tocado
            with raw_file.open("r", encoding="utf-8") as f:
                n_items = sum(1 for line in f if line.strip())
            run_id = meta.get("run_id")
            usage_total_usd = meta.get("usage_total_usd")
            usage_usd = meta.get("usage_usd")
            cache_status = "hit"
    if cache_status == "miss":
        # (c) MISS: run + download no MESMO fluxo (retenção de 7 dias, Pitfall 2)
        run_dir.mkdir(parents=True, exist_ok=True)
        run = client.actor(actor_id).call(run_input=run_input)
        run_d = _run_as_dict(run)
        run_id = run_d.get("id")
        usage_total_usd = _usage_total_usd(run_d)
        usage_usd = next(
            (run_d[k] for k in ("usageUsd", "usage_usd") if run_d.get(k) is not None),
            None,
        )
        dataset_id = run_d.get("defaultDatasetId") or run_d.get("default_dataset_id")
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            # CR-03: dataset_id ausente/vazio falha com erro claro ANTES de
            # qualquer gravação — nunca client.dataset(valor inválido) dentro
            # do bloco de escrita (nada foi gravado; re-tente a coleta).
            raise RuntimeError(
                f"run '{run_id}' do actor '{actor_id}' respondeu sem "
                "defaultDatasetId/default_dataset_id usável — download "
                "cancelado antes de qualquer gravação"
            )
        # raw write-once + gravação ATÔMICA (CR-03/Gap 2): os itens vão para o
        # .part irmão (mesma pasta = mesmo volume, replace atômico no Windows)
        # e só entram no destino COMPLETOS, via os.replace. Crash no meio da
        # iteração propaga a exceção sem deixar raw.jsonl/run_meta.json no
        # destino (o .part residual é sobrescrito pela próxima coleta).
        tmp_file = run_dir / (raw_file.name + ".part")
        with tmp_file.open("w", encoding="utf-8") as f:
            for item in client.dataset(dataset_id).iterate_items():
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                n_items += 1
        os.replace(tmp_file, raw_file)
        meta = {
            "run_id": run_id,
            "actor_id": actor_id,
            "input": run_input,
            "usage_total_usd": usage_total_usd,
            "usage_usd": usage_usd,
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        # run_meta SÓ DEPOIS do replace: raw.jsonl no destino implica completo
        (run_dir / "run_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # (d) todo run (hit ou miss) appenda UMA linha no ledger com usage_total_usd
    append_run(
        {
            "match_id": match_id,
            "source": source,
            "actor_id": actor_id,
            "run_id": run_id,
            "cache": cache_status,
            "max_items": run_input.get(
                "maxItems", run_input.get("resultsLimit", run_input.get("limitPerSource"))
            ),
            "n_items": n_items,
            "usage_total_usd": usage_total_usd,
            "usage_usd": usage_usd,
        },
        ledger_path=ledger_path,
    )
    return raw_file, cache_status


def read_run_meta(raw_file: Path | str) -> dict:
    """Lê o run_meta.json ao lado de raw.jsonl ({} se ausente)."""
    meta_file = Path(raw_file).parent / "run_meta.json"
    if meta_file.exists():
        return json.loads(meta_file.read_text(encoding="utf-8"))
    return {}
