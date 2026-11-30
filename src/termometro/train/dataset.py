"""Builder do dataset de treino do BERTimbau (04-02, PIPE-05) — o treino
como artefato auditável: silver × mentions → parquets treino/validação com
entrada span-marcada, held-out FORA por assert estrutural, cap SÓ no treino
e spec JSON com sha256 (a identidade que o notebook Colab do 04-04 e a banca
consomem).

ORDEM CONTRATUAL FIXA (RESEARCH Pitfall 3-4 / T-04B-01..03 — cada etapa
consumida EXATAMENTE uma vez, na ordem):
  (1) lê o cache silver congelado (data/gold/silver/silver_labels.parquet,
      tupla v4 — D-35); insumo ausente → FileNotFoundError nomeando o comando
      (mold sampling.py:174-189);
  (2) held-out FORA ANTES de qualquer coisa: as linhas com match_id ∈
      HELD_OUT_MATCH_IDS são EXCLUÍDAS estruturalmente COM CONTAGEM honesta
      no spec (o cache silver é único e carrega legitimamente a fatia piloto
      Santos — 707 linhas — o mesmo arquivo do degrau LLM do ladder) e a
      disjunção da lista RESULTANTE é AFIRMADA (mold silver.py:636-645 —
      D-27/D-37: o juiz cego é o kill-shot metodológico; falha da
      pós-condição → ValueError SEM arquivo);
  (3) para cada (match_id, source) do silver, exige o mentions parquet
      (mold sampling.py:174-189) e faz o join por mention_id — join que não
      fecha não grava (T-02C-01: mention ausente nos mentions → ValueError);
  (4) descarta sem_classe (D-21) e nao_pontuavel==True COM CONTAGEM no
      resumo; menções ambiguous NÃO filtram — entram com o rótulo silver v4
      (Open Question 6; a coluna segue no parquet como metadado de auditoria
      da fatia dificil);
  (5) split POR GRUPO de partida: dividir_por_partida (train/split.py 04-01,
      seed do TrainConfig — a MESMA constante SEED_TREINO, pinada por teste);
  (6) cap SÓ no treino: aplicar_cap + pesos_de_classe SOBRE O TREINO JÁ
      CAPADO (train/rebalance.py 04-01 — a ordem está na assinatura);
  (7) entrada span-marcada: marcar_span insere [ENT]/[/ENT] pelos offsets da
      coluna spans (D-24/D-25 — o MESMO texto_original julgado pela v4) e
      NENHUMA outra transformação: sem lowercase, sem remoção de acento/
      emoji (D-12..14, BERTimbau cased; anti-padrão #1 do STACK);
  (8) identidade AFIRMADA antes de gravar (mold T-02C-01 sampling.py:211-220):
      o SPLIT não perde linhas (treino pré-cap + validação == n com classe
      do silver exceto Santos) e o DATASET ENTREGUE fecha (n_treino +
      n_validação == n_com_classe, o total das partições gravadas — as
      linhas removidas pelo cap ficam contadas em n_descartados_pelo_cap e
      no resumo_cap antes/depois), mention_id sem duplicata em cada partição,
      nenhuma partida em dois lados, nenhuma partida held-out — VIOLAÇÃO →
      ValueError SEM arquivo;
  (9) gravação ATÔMICA (tmp .part + os.replace com retry PermissionError
      Windows, mold _gravar_cache silver.py:248-272 — T-04B-05): train/
      valid parquets (schema PINADO) + train-spec JSON com sha256 de CADA
      parquet via stable_digest, listas EXATAS de partidas, seed, fator_cap,
      resumo do cap, pesos na ordem LABELS, contagens de descarte, p99 de
      PALAVRAS (proxy local honesto do max_len — a taxa REAL de truncamento
      em tokens é medida no notebook do 04-04, flagged A6) e gerado_em.

ZERO import de torch/transformers (D-42/D-43): o parquet já vai pronto para
o tokenizador do Colab. NENHUMA chamada de rede.
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import json  # noqa: E402  (após o setdefault de PYTHONUTF8)
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from termometro.annotation_app.sampling import HELD_OUT_MATCH_IDS  # noqa: E402
from termometro.config import stable_digest  # noqa: E402
from termometro.train.ladder import LABELS  # noqa: E402
from termometro.train.rebalance import aplicar_cap, pesos_de_classe  # noqa: E402
from termometro.train.split import dividir_por_partida  # noqa: E402

# Constantes locais no mold ladder.py (GOLD_SET_NAME/SILVER_CACHE_NAME — o
# degrau do 04-01 definiu as suas; nunca import do privado de silver.py):
# o cache silver ÚNICO (piloto D-37 + treino 03-05 gravam no MESMO arquivo).
SILVER_CACHE_NAME = "silver_labels.parquet"
# Rótulo D-21 para menção nao_pontuável/sem julgamento — nunca é classe
# (mesmo valor de silver.py:81; definido localmente para o treino não
# importar a pilha do anotador).
SEM_CLASSE = "sem_classe"

# Schema PINADO do parquet de treino/validação (mold SILVER_LABEL_COLUMNS de
# silver.py:89-101) — identidade do artefato que o notebook do 04-04 consome;
# `ambiguous` é METADADO de auditoria da fatia dificil (nunca filtro —
# Open Question 6 do RESEARCH).
TRAIN_PARQUET_COLUMNS = (
    "mention_id",
    "match_id",
    "label",
    "label_id",
    "texto_marcado",
    "ambiguous",
)

_LABEL_ID = {c: i for i, c in enumerate(LABELS)}


def _spans_normais(spans_raw) -> list:
    """spans → lista de tuplas (start, end), tolerante ao round-trip do
    Parquet (mold EXATO de prompt.py:288-309: pandas 3 devolve numpy array
    que não aceita truthiness e None como NaN — Pitfall 10)."""
    if spans_raw is None:
        return []
    if isinstance(spans_raw, float):
        return []  # NaN do round-trip Parquet → dict
    try:
        return [(int(s[0]), int(s[1])) for s in spans_raw]
    except (TypeError, ValueError, KeyError):
        return []


def marcar_span(texto: str, spans) -> str:
    """Insere `[ENT]` antes e `[/ENT]` depois da superfície da menção usando
    os offsets da coluna spans (D-24/D-25) — A ÚNICA transformação do texto
    de treino (T-04B-03).

    NENHUMA outra alteração: sem lowercase, sem remoção de acento/emoji
    (D-12..14 — BERTimbau CASED, do_lower_case=False no Colab; anti-padrão #1
    do STACK: preprocessamento agressivo destrói sinal). Vários spans (1:1
    com matched_aliases do extrator) → marcadores em TODOS, inseridos do
    último para o primeiro para os offsets permanecerem válidos (mold
    build_mention_prompt de prompt.py). Spans ausentes/vazios (incl. NaN do
    round-trip Parquet) → texto INTACTO.
    """
    if texto is None or (isinstance(texto, float) and pd.isna(texto)):
        return ""
    marcado = str(texto)
    validos = _spans_normais(spans)
    for start, end in sorted(validos, reverse=True):
        start = max(0, min(start, len(marcado)))
        end = max(start, min(end, len(marcado)))
        if end <= start:
            continue  # span vazio/fora do texto — nada a marcar
        marcado = (
            marcado[:start] + "[ENT]" + marcado[start:end] + "[/ENT]" + marcado[end:]
        )
    return marcado


def _gravar_parquet_atomico(df: pd.DataFrame, destino: Path) -> Path:
    """Gravação ATÔMICA de parquet (tmp .part + os.replace, mold
    _gravar_cache silver.py:248-272): crash no meio da escrita nunca deixa
    parquet parcial no destino; no Windows o os.replace falha com
    PermissionError (WinError 5) quando o destino está transitoriamente
    aberto por outro processo (antivírus/indexador) — retry curto com backoff
    (T-04B-05: artefato velho permanece íntegro até o replace)."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.parent / (destino.name + ".part")
    df.to_parquet(tmp)
    for attempt in range(1, 6):
        try:
            os.replace(tmp, destino)
            return destino
        except PermissionError:
            if attempt == 5:
                raise  # falha definitiva: .part fica para inspeção
            time.sleep(min(0.2 * 2 ** (attempt - 1), 1.6))
    return destino  # pragma: no cover — unreachable (raise acima)


def _gravar_json_atomico(payload: dict, destino: Path) -> Path:
    """Spec JSON com a MESMA disciplina atômica do parquet (identidade do
    artefato: spec que não fecha não é gravado)."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.parent / (destino.name + ".part")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for attempt in range(1, 6):
        try:
            os.replace(tmp, destino)
            return destino
        except PermissionError:
            if attempt == 5:
                raise  # pragma: no cover — falha definitiva
            time.sleep(min(0.2 * 2 ** (attempt - 1), 1.6))
    return destino  # pragma: no cover


def _p99_palavras(textos) -> int:
    """p99 do número de PALAVRAS por linha (proxy LOCAL honesto do max_len —
    sem tokenizador no lock, D-43; a taxa REAL de truncamento em tokens é
    medida no notebook do 04-04 e registrada no metrics.json do artefato,
    flagged A6 do RESEARCH)."""
    contagens = [len(str(t).split()) for t in textos]
    if not contagens:
        return 0
    return int(np.percentile(contagens, 99))


def build_train_parquet(cfg, paths) -> dict:
    """Executa a ORDEM CONTRATUAL (docstring do módulo) e grava em
    data/processed/:
      - `train-<model_version>.parquet` / `valid-<model_version>.parquet`
        (schema TRAIN_PARQUET_COLUMNS — unidade MENÇÃO com sinal de span);
      - `train-spec-<model_version>.json` (partidas EXATAS, seed, fator_cap,
        resumo do cap, pesos na ordem LABELS, descartes, sha256 dos dois
        parquets, p99 de palavras com a ressalva do proxy, gerado_em).

    Devolve o resumo (= o spec gravado + `arquivos` com caminhos relativos)
    para o CLI imprimir. Violação de identidade/regra → ValueError SEM
    arquivo (T-02C-01/T-04B-01); insumo ausente → FileNotFoundError nomeando
    o comando que o gera (mold sampling.py:174-189).
    """
    # (1) insumo silver congelado — ausente é FileNotFoundError NOMEANDO o
    # comando (o treino NUNCA re-deriva rótulos; única linhagem: mentions →
    # silver → train parquet, D-24).
    silver_path = Path(paths.data_gold) / "silver" / SILVER_CACHE_NAME
    if not silver_path.exists():
        raise FileNotFoundError(
            f"Cache silver não encontrado: {silver_path} — rode "
            "`uv run termometro-silver --all` antes do build do dataset de "
            "treino (o builder NUNCA re-deriva rótulos — única linhagem: "
            "mentions → silver → train parquet, D-24/D-29)"
        )
    silver = pd.read_parquet(silver_path)
    if silver.empty:
        raise ValueError(
            f"cache silver vazio (0 linhas): {silver_path} — nada a treinar; "
            "rode `uv run termometro-silver --all` (o dataset nunca nasce "
            "com 0 linhas)"
        )

    # (2) held-out FORA ANTES de qualquer coisa (T-04B-01, D-27/D-37): o
    # cache silver é ÚNICO e carrega legitimamente a fatia PILOTO do held-out
    # (707 linhas Santos — o mesmo arquivo que o degrau LLM zero-shot do
    # ladder consome), então a exclusão é ESTRUTURAL aqui: as linhas held-out
    # saem ANTES de qualquer coisa, COM CONTAGEM honesta no spec (nunca
    # silêncio), e a disjunção da lista RESULTANTE é AFIRMADA (mold
    # silver.py:636-645 — ValueError se a pós-condição da exclusão falhar;
    # violação de regra → ValueError SEM arquivo).
    mask_held = silver["match_id"].astype(str).isin(HELD_OUT_MATCH_IDS)
    n_held_out_excluidas = int(mask_held.sum())
    held_out_excluidos = sorted(set(silver.loc[mask_held, "match_id"].astype(str)))
    silver = silver[~mask_held].copy()
    intersecao = sorted(set(silver["match_id"].astype(str)) & HELD_OUT_MATCH_IDS)
    if intersecao:
        raise ValueError(
            f"disjunção com a held-out violada no insumo do treino: "
            f"{intersecao} ∈ HELD_OUT_MATCH_IDS {sorted(HELD_OUT_MATCH_IDS)} "
            "(D-27/D-37) — a exclusão estrutural ANTES de qualquer coisa "
            "falhou (bug de filtro); o gold set (Santos ida + volta) é o "
            "único juiz cego do projeto e NUNCA entra no treino; NENHUM "
            "arquivo é gravado (T-02C-01)"
        )
    if silver.empty:
        raise ValueError(
            "nenhuma linha de treino no cache silver após a exclusão do "
            "held-out — rode `uv run termometro-silver --all` (o modo treino "
            "exclui as partidas held-out estruturalmente; o dataset nunca "
            "nasce com 0 linhas)"
        )

    # (3) join silver × mentions POR mention_id — mentions exigidos do disco
    # por par (match_id, source) do silver (a lista vem do SILVER, nunca
    # digitada nem derivada de arquivos soltos que o silver não rotulou).
    pares = sorted(
        {(str(m), str(s)) for m, s in zip(silver["match_id"], silver["source"])}
    )
    frames_men = []
    for match_id, source in pares:
        mentions_path = (
            Path(paths.data_interim) / f"mentions_{match_id}_{source}.parquet"
        )
        if not mentions_path.exists():
            raise FileNotFoundError(
                f"Mentions parquet não encontrado: {mentions_path} — rode "
                f"`uv run termometro-extract --match {match_id} --source "
                f"{source}` antes do build do dataset de treino (o builder "
                "NUNCA re-deriva menções — única linhagem: corpus → "
                "mentions, D-24/D-29)"
            )
        frames_men.append(
            pd.read_parquet(mentions_path)[
                ["mention_id", "text_original", "spans", "nao_pontuavel", "ambiguous"]
            ]
        )
    men = pd.concat(frames_men, ignore_index=True)
    if men["mention_id"].duplicated().any():
        duplicados = sorted(
            men.loc[men["mention_id"].duplicated(), "mention_id"].astype(str).unique()
        )
        raise ValueError(
            f"mention_id duplicado nos mentions parquets ({duplicados[:5]}…) — "
            "o join por mention_id fan-out fabricaria linhas de treino; "
            "join que não fecha não grava (T-02C-01)"
        )
    j = silver.merge(men, on="mention_id", how="left", suffixes=("", "_men"))
    if len(j) != len(silver) or j["text_original"].isna().any():
        perdidos = sorted(
            set(silver["mention_id"].astype(str))
            - set(j.loc[j["text_original"].notna(), "mention_id"].astype(str))
        )
        raise ValueError(
            f"join silver × mentions não fecha: {len(j)} linhas != {len(silver)} "
            f"do silver ({len(perdidos)} menções sem text_original, ex.: "
            f"{perdidos[:5]}…) — mention ausente nos mentions é erro ALTO, "
            "nunca descarte silencioso; join que não fecha não grava "
            "(T-02C-01)"
        )

    # (4) descartes CONTADOS (sem_classe D-21; nao_pontuavel D-21) — menções
    # ambiguous NÃO filtram (entram com o rótulo silver v4; Open Question 6).
    rotulos = j["label"].astype(str)
    mask_sem_classe = rotulos == SEM_CLASSE
    mask_np = j["nao_pontuavel"].fillna(False).astype(bool)
    n_sem_classe_descartadas = int(mask_sem_classe.sum())
    n_nao_pontuaveis_descartadas = int(mask_np.sum())
    df = j[~mask_sem_classe & ~mask_np].copy()
    fora = sorted(set(df["label"].astype(str)) - set(LABELS))
    if fora:
        raise ValueError(
            f"rótulo(s) fora das 3 classes no silver de treino: {fora} — o "
            "treino é das 3 classes por menção (D-26); rótulo estranho é "
            "contaminação do insumo, não linha a ignorar"
        )
    if df.empty:
        raise ValueError(
            "nenhuma menção com classe após os descartes — não há treino; "
            "confira o cache silver (`uv run termometro-silver --all`)"
        )
    n_com_classe = len(df)

    # (5) split POR GRUPO de partida (04-01) — held-out já recusado acima; a
    # função re-afirma (defesa em profundidade) e devolve o spec com as
    # listas EXATAS de partidas.
    treino, validacao, spec_split = dividir_por_partida(
        df, seed=cfg.seed_treino, test_size=cfg.test_size_grupo
    )

    # (6) cap SÓ no treino + pesos SOBRE O TREINO JÁ CAPADO (04-01 — a ordem
    # contratual está na docstring de rebalance.py; T-04B-02).
    treino_capado, resumo_cap = aplicar_cap(
        treino, fator_cap=cfg.fator_cap, seed=cfg.seed_treino
    )
    pesos = pesos_de_classe(treino_capado["label"])

    # (7) entrada span-marcada + label_id na ordem LABELS (nunca alfabética —
    # Pitfall 2): a ÚNICA transformação de texto é marcar_span (T-04B-03).
    for parte in (treino_capado, validacao):
        parte["texto_marcado"] = [
            marcar_span(t, s)
            for t, s in zip(parte["text_original"], parte["spans"])
        ]
        parte["label_id"] = parte["label"].map(_LABEL_ID)
        parte["ambiguous"] = parte["ambiguous"].fillna(False).astype(bool)

    # (8) identidade AFIRMADA antes de gravar (mold T-02C-01 — dataset que
    # não fecha não é gravado; T-04B-01/T-04B-02). DUAS identidades honestas:
    # (a) o SPLIT não perde linhas — treino pré-cap + validação == n com
    #     classe do silver exceto Santos (pós-descartes);
    # (b) o DATASET ENTREGUE fecha — n_com_classe é o total das DUAS
    #     partições gravadas (treino JÁ CAPADO + validação); as linhas que o
    #     cap removeu ficam contadas em n_descartados_pelo_cap e no
    #     resumo_cap (antes/depois por classe) — nenhum número escondido.
    n_treino, n_valid = len(treino_capado), len(validacao)
    n_antes_do_cap = int(n_com_classe)
    if len(treino) + len(validacao) != n_antes_do_cap:
        raise ValueError(
            f"identidade do split violada: {len(treino)} treino pré-cap + "
            f"{len(validacao)} validação != {n_antes_do_cap} menções com "
            "classe — o split perdeu/duplicou linhas; NENHUM arquivo é "
            "gravado (T-02C-01)"
        )
    removidos_pelo_cap = len(treino) - n_treino
    if removidos_pelo_cap != (
        sum(v["antes"] for v in resumo_cap["por_classe"].values())
        - sum(v["depois"] for v in resumo_cap["por_classe"].values())
    ):
        raise ValueError(
            f"contabilidade do cap violada: {removidos_pelo_cap} linhas "
            "removidas do treino != diferença antes→depois do resumo_cap — "
            "o resumo tem que fechar com o parquet; NENHUM arquivo é "
            "gravado (T-02C-01)"
        )
    n_com_classe = n_treino + n_valid
    if treino_capado["mention_id"].duplicated().any() or validacao[
        "mention_id"
    ].duplicated().any():
        raise ValueError(
            "mention_id duplicado em uma das partições — 1 linha = 1 menção "
            "(D-24); dataset que não fecha não é gravado (T-02C-01)"
        )
    partidas_treino = sorted(set(treino_capado["match_id"].astype(str)))
    partidas_valid = sorted(set(validacao["match_id"].astype(str)))
    if set(partidas_treino) & set(partidas_valid):
        comuns = sorted(set(partidas_treino) & set(partidas_valid))
        raise ValueError(
            f"partida nos DOIS lados do split: {comuns} — GroupShuffleSplit "
            "por grupo garante a disjunção; violação aqui é bug estrutural; "
            "NENHUM arquivo é gravado (T-02C-01)"
        )
    for nome_part, partidas in (
        ("treino", partidas_treino),
        ("validação", partidas_valid),
    ):
        ainda = sorted(set(partidas) & HELD_OUT_MATCH_IDS)
        if ainda:
            raise ValueError(
                f"partida held-out na partição de {nome_part}: {ainda} ∈ "
                f"HELD_OUT_MATCH_IDS {sorted(HELD_OUT_MATCH_IDS)} (D-27/D-37) "
                "— o juiz cego NUNCA entra no treino/validação interna; "
                "NENHUM arquivo é gravado (T-02C-01)"
            )

    # (9) gravação ATÔMICA — parquets primeiro, spec DEPOIS com o sha256 dos
    # arquivos já gravados (a linhagem treino→artefato fecha por hash).
    dp = Path(paths.data_processed)
    nome_tr = f"train-{cfg.model_version}.parquet"
    nome_va = f"valid-{cfg.model_version}.parquet"
    nome_spec = f"train-spec-{cfg.model_version}.json"
    _gravar_parquet_atomico(treino_capado[list(TRAIN_PARQUET_COLUMNS)], dp / nome_tr)
    _gravar_parquet_atomico(validacao[list(TRAIN_PARQUET_COLUMNS)], dp / nome_va)
    sha256 = {
        nome_tr: stable_digest((dp / nome_tr).read_bytes()),
        nome_va: stable_digest((dp / nome_va).read_bytes()),
    }
    try:
        rel_tr = (dp / nome_tr).relative_to(Path(paths.root)).as_posix()
        rel_va = (dp / nome_va).relative_to(Path(paths.root)).as_posix()
        rel_spec = (dp / nome_spec).relative_to(Path(paths.root)).as_posix()
    except ValueError:  # pragma: no cover — paths fora do root (testes)
        rel_tr, rel_va, rel_spec = str(dp / nome_tr), str(dp / nome_va), str(dp / nome_spec)
    spec = {
        "model_version": cfg.model_version,
        "base_model": cfg.base_model,
        "gerado_em": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": int(cfg.seed_treino),
        "test_size": float(cfg.test_size_grupo),
        "fator_cap": float(cfg.fator_cap),
        "max_len": int(cfg.max_len),
        "partidas_treino": partidas_treino,
        "partidas_validacao": partidas_valid,
        "granularidade": spec_split["granularidade"],
        "regra": spec_split["regra"],
        "n_com_classe": int(n_com_classe),
        "n_com_classe_antes_do_cap": n_antes_do_cap,
        "n_descartados_pelo_cap": int(removidos_pelo_cap),
        "n_held_out_excluidas": n_held_out_excluidas,
        "held_out_excluidos": held_out_excluidos,
        "n_treino": int(n_treino),
        "n_validacao": int(n_valid),
        "n_sem_classe_descartadas": n_sem_classe_descartadas,
        "n_nao_pontuaveis_descartadas": n_nao_pontuaveis_descartadas,
        "n_por_classe": {
            "treino": {
                c: int((treino_capado["label"] == c).sum()) for c in LABELS
            },
            "validacao": {c: int((validacao["label"] == c).sum()) for c in LABELS},
        },
        "cap": {
            "cap_aplicado": bool(resumo_cap["cap_aplicado"]),
            "dominante": resumo_cap["dominante"],
            "teto": float(resumo_cap["teto"]),
        },
        "resumo_cap": resumo_cap["por_classe"],
        "pesos": {c: pesos[i] for i, c in enumerate(LABELS)},
        "sha256": sha256,
        "p99_palavras": {
            "treino": _p99_palavras(treino_capado["texto_marcado"]),
            "validacao": _p99_palavras(validacao["texto_marcado"]),
        },
        "p99_ressalva": (
            "p99 de PALAVRAS é proxy local do max_len (tokenizador fora do "
            "lock, D-43); a taxa REAL de truncamento em tokens é medida na "
            "célula de inferência do notebook Colab (04-04, A6) e registrada "
            "no metrics.json do artefato"
        ),
    }
    _gravar_json_atomico(spec, dp / nome_spec)
    resumo = {
        **spec,
        "arquivos": {"treino": rel_tr, "validacao": rel_va, "spec": rel_spec},
    }
    return resumo
