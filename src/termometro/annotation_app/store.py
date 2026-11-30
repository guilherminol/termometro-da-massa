"""Persistência incremental das anotações humanas (D-32) — durabilidade em ARQUIVO.

`st.session_state` morre no reload da aba (RESEARCH Pattern 4): todo rótulo é
gravado em Parquet NO CLIQUE — reescrita atômica do parquet pequeno via tmp
.part + os.replace (mold cache.py CR-03; crash nunca deixa arquivo corrompido,
T-03B-03) — e a retomada lê SEMPRE do arquivo (Pitfall 1). Primeiro vence por
(mention_id, passada): re-anotar a mesma menção na mesma passada NÃO duplica
nem sobrescreve — o rótulo às cegas é imutável; correção de engano é caso de
auditoria, não de re-anotação.

Este módulo NUNCA recebe nem imprime o objeto Settings (mesmo contrato do
cost_ledger) e o schema de anotação não tem NENHUM campo de autor (T-03B-02:
o corpus já chega pseudonimizado — author_hash/@_anon, D-10/D-22 — e o store
não reintroduz identidade).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import json  # noqa: E402  (após o setdefault de PYTHONUTF8)
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

# Schema pinado das anotações (ordem = contrato, testado). `seed_ordem` registra
# a seed que definiu a ordem às cegas vista pelo anotador (auditável, T-03B-04).
GOLD_ANNOTATION_COLUMNS = (
    "mention_id",
    "passada",
    "label",
    "nota_duvida",
    "annotated_at",
    "seed_ordem",
)

# Domínio FECHADO do rótulo: as 3 classes D-26 + sem_classe para o bloco
# nao_pontuável (D-21 — julgada, registrada, nunca pontua).
LABEL_DOMAIN = ("positivo", "neutro", "negativo", "sem_classe")

# Chaves pinadas do log de dúvidas (mold cost_ledger — JSONL append-only).
# Insumo das diretrizes v2: dúvida recorrente nunca vira regra escondida (§6).
DUVIDA_LOG_KEYS = ("ts", "mention_id", "passada", "nota")

GOLD_ANNOTATIONS_NAME = "gold_annotations.parquet"
ANOTACAO_LOG_NAME = "anotacao-log.jsonl"

# --- 03-05: auditoria RIGOR-05 (o dono confirma/corrige o rótulo do LLM) ------

# Schema pinado do parquet de auditoria (ordem = contrato, testado): o rótulo
# do LLM auditado fica AO LADO do julgamento humano — é dele que o κ
# humano-vs-silver precisa (lado B).
AUDIT_COLUMNS = (
    "mention_id",
    "label_silver",
    "label_humano",
    "acao",
    "nota_duvida",
    "annotated_at",
)

# Domínio FECHADO da ação do auditor: confirmar (concorda com o LLM) ou
# corrigir (discorda) — a identidade acao×rótulos é validada abaixo.
AUDIT_ACOES = ("confirmar", "corrigir")

SILVER_AUDIT_NAME = "silver_audit.parquet"

# --- emenda de protocolo 2026-11-04: estabilidade temporal + hard positives -----

# A estabilidade é uma passada NOVA do gold (re-leitura às cegas ~6 semanas
# depois da passada 1 — emenda de protocolo 2026-11-04). O `passada` do store
# é tipado NUMÉRICO (gold_annotations.parquet grava 1 e 2 como int64), então a
# estabilidade é o inteiro 3 — o mapeamento 3 = "estabilidade" é registrado na
# emenda (protocolo-gold.md), nunca edição silenciosa de constante.
PASSADA_ESTABILIDADE = 3

# Parquet PRÓPRIO da estabilidade — SEPARADO do gold_annotations.parquet (as
# passadas 1/2 fechadas nunca são tocadas; mold gate.py: store separado por
# modo). Mesmo schema GOLD_ANNOTATION_COLUMNS; append_annotation/resume_set
# reusados sem alteração.
ESTABILIDADE_ANNOTATIONS_NAME = "estabilidade_annotations.parquet"

# Parquet da auditoria de HARD POSITIVES (emenda 2026-11-04): os positivos da
# v4 em comentários misto-negativos, julgados com o rótulo visível. MESMO
# schema AUDIT_COLUMNS (append_audit/resume_audit reusados); store SEPARADO da
# auditoria RIGOR-05 fechada e do gate D-35.
SILVER_AUDIT_HARDPOS_NAME = "silver_audit_hardpos.parquet"


def _agora_iso() -> str:
    """Timestamp UTC ISO-8601 (mold cost_ledger) — preenche `annotated_at` e `ts`."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _gravar_atomico(df: pd.DataFrame, parquet_path: Path) -> Path:
    """Reescrita ATÔMICA do parquet pequeno (334 linhas é barato): o .part
    irmão (mesma pasta = mesmo volume) entra no destino COMPLETO via os.replace
    — crash no meio da gravação nunca deixa parquet corrompido (T-03B-03)."""
    parquet_path = Path(parquet_path)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = parquet_path.with_name(parquet_path.name + ".part")
    df.to_parquet(tmp)
    os.replace(tmp, parquet_path)
    return parquet_path


def append_annotation(record: dict, parquet_path) -> Path:
    """Grava o rótulo NO CLIQUE. Contratos:

    - `label` no domínio fechado LABEL_DOMAIN — fora dele, ValueError ANTES de
      qualquer gravação (V5: entrada do app nunca persiste sem validação);
    - `annotated_at` é preenchido pelo STORE quando ausente — 100% dos rótulos
      com timestamp, a base do intervalo ≥7 dias da 2ª passada (D-30);
    - PRIMEIRO vence por (mention_id, passada): registro existente → o parquet
      retorna INTACTO (nem duplica, nem sobrescreve).

    Campos fora de GOLD_ANNOTATION_COLUMNS são descartados (schema pinado).
    """
    parquet_path = Path(parquet_path)
    label = record.get("label")
    if label not in LABEL_DOMAIN:
        raise ValueError(
            f"label '{label}' fora do domínio fechado {LABEL_DOMAIN} "
            "(D-26: positivo/neutro/negativo; D-21: nao_pontuável → sem_classe)"
        )
    if not record.get("mention_id") or record.get("passada") is None:
        raise ValueError("registro de anotação exige mention_id e passada")

    row = {chave: record.get(chave) for chave in GOLD_ANNOTATION_COLUMNS}
    if not row.get("annotated_at"):
        row["annotated_at"] = _agora_iso()

    if parquet_path.exists():
        existing = pd.read_parquet(parquet_path)
        ja_anotada = existing[
            (existing["mention_id"] == row["mention_id"])
            & (existing["passada"] == row["passada"])
        ]
        if not ja_anotada.empty:
            return parquet_path  # primeiro vence — o rótulo às cegas é imutável
        registros = existing.to_dict("records")
    else:
        registros = []
    registros.append(row)
    df = pd.DataFrame.from_records(registros, columns=list(GOLD_ANNOTATION_COLUMNS))
    return _gravar_atomico(df, parquet_path)


def resume_set(passada, parquet_path) -> set:
    """SET de mention_id já anotados NA PASSADA — lido do ARQUIVO (Pitfall 1:
    a retomada NUNCA vem de st.session_state, que morre no reload da aba).
    Arquivo ausente → conjunto vazio (primeira sessão da passada)."""
    parquet_path = Path(parquet_path)
    if not parquet_path.exists():
        return set()
    df = pd.read_parquet(parquet_path)
    return set(df[df["passada"] == passada]["mention_id"])


def log_duvida(record: dict, jsonl_path) -> Path:
    """Append-only do log de dúvidas (mold cost_ledger): UMA linha JSON por
    dúvida, UTF-8 com ensure_ascii=False (🤡/acentos crus no arquivo, Pitfall 7).
    Campos fora de DUVIDA_LOG_KEYS são descartados; `ts` preenchido quando
    ausente. Nunca reescreve linhas — o log é apêndice puro (auditável).
    """
    jsonl_path = Path(jsonl_path)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    row = {chave: record.get(chave) for chave in DUVIDA_LOG_KEYS}
    if not row.get("ts"):
        row["ts"] = _agora_iso()
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return jsonl_path


def append_audit(record: dict, parquet_path) -> Path:
    """Grava o julgamento da auditoria RIGOR-05 NO CLIQUE (mold
    append_annotation — Parquet atômico .part + os.replace). Contratos:

    - `acao` no domínio fechado AUDIT_ACOES e `label_humano` em LABEL_DOMAIN —
      fora deles, ValueError ANTES de qualquer gravação (V5);
    - identidade acao×rótulos AFIRMADA: `confirmar` exige label_humano ==
      label_silver e `corrigir` exige diferente — julgamento contraditório é
      bug de tela, não dado (o κ nunca herda ambiguidade de acao);
    - `annotated_at` é preenchido pelo STORE quando ausente (rastro de
      julgamento real — T-03E-05);
    - PRIMEIRO vence por mention_id: registro existente → o parquet retorna
      INTACTO (o julgamento da auditoria é imutável, mesma regra do gold).

    Campos fora de AUDIT_COLUMNS são descartados (schema pinado).
    """
    parquet_path = Path(parquet_path)
    acao = record.get("acao")
    if acao not in AUDIT_ACOES:
        raise ValueError(
            f"acao '{acao}' fora do domínio fechado {AUDIT_ACOES} "
            "(RIGOR-05: confirmar|corrigir)"
        )
    label_silver = record.get("label_silver")
    label_humano = record.get("label_humano")
    if label_humano not in LABEL_DOMAIN:
        raise ValueError(
            f"label_humano '{label_humano}' fora do domínio fechado "
            f"{LABEL_DOMAIN} (D-26/D-21)"
        )
    if not record.get("mention_id"):
        raise ValueError("registro de auditoria exige mention_id")
    if not label_silver:
        raise ValueError(
            "registro de auditoria exige label_silver (o rótulo do LLM "
            "auditado — é o lado B do κ humano-vs-silver)"
        )
    if acao == "confirmar" and label_humano != label_silver:
        raise ValueError(
            f"acao 'confirmar' com rótulo divergente do silver "
            f"({label_silver} → {label_humano}) — discordância é 'corrigir'"
        )
    if acao == "corrigir" and label_humano == label_silver:
        raise ValueError(
            f"acao 'corrigir' com rótulo IGUAL ao silver ({label_humano}) — "
            "concordância é 'confirmar'"
        )

    row = {chave: record.get(chave) for chave in AUDIT_COLUMNS}
    if not row.get("annotated_at"):
        row["annotated_at"] = _agora_iso()

    if parquet_path.exists():
        existing = pd.read_parquet(parquet_path)
        if (existing["mention_id"] == row["mention_id"]).any():
            return parquet_path  # primeiro vence — o julgamento é imutável
        registros = existing.to_dict("records")
    else:
        registros = []
    registros.append(row)
    df = pd.DataFrame.from_records(registros, columns=list(AUDIT_COLUMNS))
    return _gravar_atomico(df, parquet_path)


def resume_audit(parquet_path) -> set:
    """SET de mention_id já auditados — lido do ARQUIVO (Pitfall 1: a retomada
    NUNCA vem de st.session_state). Arquivo ausente → conjunto vazio."""
    parquet_path = Path(parquet_path)
    if not parquet_path.exists():
        return set()
    df = pd.read_parquet(parquet_path)
    return set(df["mention_id"])
