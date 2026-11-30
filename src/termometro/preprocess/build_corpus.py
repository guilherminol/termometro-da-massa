r"""Construção do corpus canônico: espelhos sanitizados → corpus_<match>_<source>.parquet.

O artefato canônico downstream (02-03 extração, 02-04 diretrizes) passa a ser
`data/interim/corpus_<match_id>_<source>.parquet` — 16 colunas (as 15 canônicas
+ text_norm) construído a partir dos ESPELOS sanitizados (data/raw-sanitized),
que regeneram localmente sob o contrato D-22 emendado. SUPERSESSION (T-02B-02,
Pitfall 2 da research): os `comments_*.parquet` escritos pelo collect carregam
text_original do RAW — handles de terceiros NÃO mascarados (299/302 linhas
medidas na Fluminense X) — e ficam como artefatos regeneráveis da etapa de
coleta; nenhum consumidor downstream deve lê-los como corpus.

Linhagem arquivo-a-arquivo: cada `raw-sanitized.jsonl` mapeia 1:1 com seu
`raw.jsonl` (regenerate_sanitized_mirrors); `author_hash` vem DIRETO do payload
sanitizado (autor já colapsado pelo passe R1) — NUNCA re-hasheado, o salt não
entra neste módulo. `run_id`/`actor_id` vêm do run_meta.json irmão;
`collected_at` = `fetched_at` do cache (a marca "agora" do collect não sobrevive
no espelho — a marca de busca é a proveniência honesta disponível); `raw_ref`
deriva do caminho do espelho (o raw gêmeo é reconstruível); a URL do post do X
vem do audit trail do matches.yaml (WR-01 — o backbone é a fonte da
proveniência), a do IG sobrevive no próprio payload (`postUrl`).

ASSEMBLY (antes do funil): itens que NÃO são comentários — placeholders do
actor ({"demo": true} / {"noResults": true}, sem id) e metadado do post IG
(id próprio, sem postUrl/commentUrl) — são EXCLUÍDOS, e o corpus é dedupicado
por comment_id (primeiro vence). `coletados` = comentários DISTINTOS — a MESMA
semântica do corpus congelado (1.382 = Σ distinct), por isso o contador
`dedupe_comment_id` do funil fica 0 (a assembly é upstream; nenhum comentário
"some" no funil sem contador).

Funil A8 (ordem PINADA — cada registro cai no PRIMEIRO filtro que casar):
    dedupe(comment_id, assembly) → near-dup D-18 → sem-texto D-19 →
    lang D-16 → spam D-17
A identidade `coletados == relevantes + Σ descartes` é AFIRMADA em código
(ValueError, não assert — Pitfall 6) e gravada no counters.json ao lado do
Parquet: `lang_ausente` é sub-contagem de MANTIDOS (D-16, IG sem campo) e fica
FORA da soma de descartes.

Windows/UTF-8 (padrão S5): `encoding="utf-8"` em todo open; JSON com
`ensure_ascii=False`. T-02B-04: caminhos só via Paths/glob do espelho — nunca
derivados de string solta. T-02B-05: logs carregam contadores, nunca conteúdo.
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import json  # noqa: E402  (após o setdefault de PYTHONUTF8)
import logging  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from termometro.collect.dedupe import dedupe_by_comment_id  # noqa: E402
from termometro.collect.instagram import (  # noqa: E402
    _is_reply,
    extract_ig_replies,
    ig_post_id_from_url,
)
from termometro.config import load_matches  # noqa: E402
from termometro.preprocess.filters import (  # noqa: E402
    filter_lang_pt,
    filter_near_duplicates,
    filter_spam,
    has_usable_text,
)
from termometro.preprocess.pipeline import (  # noqa: E402
    CORPUS_COLUMNS,
    record_to_corpus_row,
)

logger = logging.getLogger(__name__)

# Chaves raiz do counters.json por par (contrato do plano 02-02) — a fonte da
# reconciliação Σ coletados == 1.382 e da identidade por par.
COUNTERS_KEYS = ("match_id", "source", "coletados", "relevantes", "descartes",
                 "lang_ausente")

# Contadores de descarte de schema ESTÁVEL (presentes mesmo em 0); padrões de
# spam entram como `spam_<name>` quando ocorrem.
_BASE_DROPS = ("dedupe_comment_id", "near_dup_autor_texto",
               "sem_texto_utilizavel", "lang_nao_pt")


def discover_mirrors(sanitized_root) -> list:
    """Espelhos do root sanitizado: [{source, match_id, cache_key, file}] em
    ordem estável — a MESMA derivação de caminho do regenerate script
    (data/raw-sanitized/<source>/<match_id>/<cache_key>/raw-sanitized.jsonl).
    """
    refs = []
    for f in sorted(Path(sanitized_root).rglob("raw-sanitized.jsonl")):
        refs.append({
            "source": f.parent.parent.parent.name,
            "match_id": f.parent.parent.name,
            "cache_key": f.parent.name,
            "file": f,
        })
    return refs


def _read_run_meta(mirror_file: Path) -> dict:
    """run_meta.json irmão do espelho (copiado na regeneração) — {} se ausente
    (schema-tolerante: proveniência segue None, o corpus não quebra)."""
    meta = mirror_file.parent / "run_meta.json"
    if not meta.exists():
        return {}
    try:
        return json.loads(meta.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        logger.warning("run_meta.json ilegível ao lado de %s — proveniência None", meta)
        return {}


def _post_url_index(paths) -> dict:
    """(match_id, source, cache_key) → URL do post — do audit trail do
    matches.yaml (WR-01: o backbone registra o post REAL por cache_key).
    matches.yaml ausente/ilegível → índice vazio (post_url segue None)."""
    try:
        matches = load_matches(Path(paths.configs) / "matches.yaml")
    except Exception as e:  # noqa: BLE001 — proveniência é best-effort
        logger.warning("audit trail do matches.yaml indisponível (%s) — post_url None", e)
        return {}
    idx = {}
    for m in matches.matches:
        for source, entries in (m.collection or {}).items():
            for e in entries if isinstance(entries, list) else []:
                if isinstance(e, dict) and e.get("cache_key") and e.get("post"):
                    idx[(m.match_id, source, e["cache_key"])] = e["post"]
    return idx


def mirror_item_to_record(item, match_id: str, source: str, ctx) -> dict | None:
    """Um item do payload SANITIZADO → registro canônico (15 colunas), ou None
    quando o item não é comentário (assembly exclui com contador logado).

    Reaproveita o contrato dos adapters onde o campo sobrevive: X (id/text/
    createdAt/likeCount/isReply/lang; `author` já é {"author_hash"} pós-R1) e
    IG (id/text/timestamp/likesCount; `owner` em author_hash; post identity no
    postUrl/commentUrl; is_reply pelo parentCommentId — mesma derivação do
    adapter). `author_hash` vem DIRETO do payload — nunca re-hashear (D-10: o
    salt não entra aqui). Nunca muta a entrada."""
    if not isinstance(item, dict):
        return None
    comment_id = item.get("id")
    if source == "x":
        if comment_id is None:
            # placeholders reais do actor: {"demo": true} / {"noResults": true}
            return None
        author = item.get("author") or {}
        return {
            "comment_id": comment_id,
            "match_id": match_id,
            "source": source,
            "post_id": item.get("conversationId"),  # o post coletado É a conversa
            "post_url": ctx.get("post_url"),
            "text_original": item.get("text"),
            "author_hash": author.get("author_hash") if isinstance(author, dict) else None,
            "created_at": item.get("createdAt"),
            "like_count": item.get("likeCount"),
            "is_reply": item.get("isReply"),
            "lang": item.get("lang"),
            "collected_at": ctx.get("collected_at"),
            "run_id": ctx.get("run_id"),
            "actor_id": ctx.get("actor_id"),
            "raw_ref": ctx.get("raw_ref"),
        }
    # instagram
    url = item.get("postUrl") or item.get("commentUrl")
    if comment_id is None or not url:
        # metadado do post (id próprio, sem URL de comentário) ou placeholder
        return None
    owner = item.get("owner") or {}
    return {
        "comment_id": comment_id,
        "match_id": match_id,
        "source": source,
        "post_id": ig_post_id_from_url(url),
        "post_url": url,
        "text_original": item.get("text"),
        "author_hash": owner.get("author_hash") if isinstance(owner, dict) else None,
        "created_at": item.get("timestamp"),
        "like_count": item.get("likesCount"),
        "is_reply": _is_reply(item),
        "lang": item.get("lang"),  # IG dedicado não traz → D-16 mantém (lang_ausente)
        "collected_at": ctx.get("collected_at"),
        "run_id": ctx.get("run_id"),
        "actor_id": ctx.get("actor_id"),
        "raw_ref": ctx.get("raw_ref"),
    }


def read_mirror_records(mirror_file, source: str, match_id: str, ctx) -> tuple:
    """Lê um espelho (UTF-8, pula linha em branco) e devolve (registros
    canônicos, n_excluidos_na_assembly). Respostas IG embutidas na lista
    `replies` viram registro individual (o MESMO achatamento do collect,
    passo do 01-04). Registros fora da assembly são logados por contagem —
    nunca com conteúdo (V7)."""
    registros: list = []
    excluidos = 0
    with Path(mirror_file).open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            item = json.loads(line)
            candidatos = [item]
            if source == "instagram":
                candidatos.extend(extract_ig_replies(item))
            for candidato in candidatos:
                rec = mirror_item_to_record(candidato, match_id, source, ctx)
                if rec is None:
                    excluidos += 1
                    continue
                registros.append(rec)
    return registros, excluidos


def _afirma_identidade(coletados: int, relevantes: int, descartes: dict) -> None:
    """Identidade do funil AFIRMADA em código (Pitfall 6): cada registro cai em
    EXATAMENTE UM contador — `coletados == relevantes + soma(descartes)`.
    ValueError (não assert, que sumiria com `python -O`): é exatamente quando o
    usuário for usá-la (decisão D-27) que ela não pode mentir."""
    soma = sum(descartes.values())
    if coletados != relevantes + soma:
        raise ValueError(
            f"identidade do funil violada: coletados ({coletados}) != "
            f"relevantes ({relevantes}) + soma dos descartes ({soma}) — {descartes}; "
            "cada descarte tem que ficar explicado por um contador (nada some "
            "sem rastro)"
        )


def build_pair_corpus(source, match_id, mirror_files, output_dir, spam_config,
                      post_urls=None) -> dict:
    """Constrói o corpus canônico de UM par match×source a partir dos espelhos
    informados: assembly (não-comentários fora + dedupe por comment_id) →
    funil A8 com contadores → Parquet 16 colunas + counters.json ao lado.

    Identidade violada levanta ValueError (o CLI converte em exit 1).
    Devolve o resumo {match_id, source, coletados, relevantes, descartes,
    lang_ausente, counters, parquet}.
    """
    mirror_files = [Path(f) for f in mirror_files]
    post_urls = post_urls or {}
    registros: list = []
    nao_comentario = 0
    for mirror in mirror_files:
        cache_key = mirror.parent.name
        meta = _read_run_meta(mirror)
        ctx = {
            "post_url": post_urls.get((match_id, source, cache_key)),
            "run_id": meta.get("run_id"),
            "actor_id": meta.get("actor_id"),
            "collected_at": meta.get("fetched_at"),
            "raw_ref": f"data/raw/{source}/{match_id}/{cache_key}/raw.jsonl",
        }
        novos, excluidos = read_mirror_records(mirror, source, match_id, ctx)
        registros.extend(novos)
        nao_comentario += excluidos

    # --- assembly (upstream do funil; a mesma do corpus congelado) ----------
    deduped = dedupe_by_comment_id(registros)
    duplicatas = len(registros) - len(deduped)
    coletados = len(deduped)
    logger.info(
        "%s [%s]: assembly — %d registro(s) lido(s), %d não-comentário(s) "
        "(placeholder/metadata do actor), %d duplicata(s) por comment_id, "
        "coletados = %d distintos",
        match_id, source, len(registros), nao_comentario, duplicatas, coletados,
    )

    # --- funil A8: cada registro cai no PRIMEIRO filtro que casar -----------
    atual = filter_near_duplicates(deduped, match_id)
    c_near = coletados - len(atual)

    com_texto, c_semtexto = [], 0
    for r in atual:
        if has_usable_text(r.get("text_original")):
            com_texto.append(r)
        else:
            c_semtexto += 1

    com_lang, c_lang, lang_ausente = [], 0, 0
    for r in com_texto:
        manteve, contador = filter_lang_pt(r)
        if manteve:
            com_lang.append(r)
            if r.get("lang") is None:
                lang_ausente += 1  # sub-contagem de MANTIDOS (D-16)
        else:
            c_lang += 1

    atuais, spam_counters = filter_spam(com_lang, spam_config)
    relevantes = len(atuais)

    descartes = {
        "dedupe_comment_id": 0,  # assembly é upstream do funil (ver docstring)
        "near_dup_autor_texto": c_near,
        "sem_texto_utilizavel": c_semtexto,
        "lang_nao_pt": c_lang,
        **spam_counters,
    }
    _afirma_identidade(coletados, relevantes, descartes)

    rows = [record_to_corpus_row(r, source, match_id) for r in atuais]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / f"corpus_{match_id}_{source}.parquet"
    df = pd.DataFrame.from_records(rows, columns=list(CORPUS_COLUMNS))
    df.to_parquet(parquet_path)

    counters = {
        "match_id": match_id,
        "source": source,
        "coletados": coletados,
        "relevantes": relevantes,
        "descartes": descartes,
        "lang_ausente": lang_ausente,
    }
    counters_path = output_dir / f"corpus_{match_id}_{source}.counters.json"
    counters_path.write_text(
        json.dumps(counters, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "%s [%s]: funil — coletados %d | relevantes %d | descartes %s | "
        "lang_ausente %d → %s",
        match_id, source, coletados, relevantes, descartes, lang_ausente,
        parquet_path.name,
    )
    return {
        "match_id": match_id,
        "source": source,
        "coletados": coletados,
        "relevantes": relevantes,
        "descartes": descartes,
        "lang_ausente": lang_ausente,
        "counters": counters,
        "parquet": parquet_path,
    }


def build_all(paths, spam_config=None) -> list:
    """Descobre TODOS os espelhos e constrói o corpus de cada par match×source
    (ordenado). `spam_config` default: load_spam_config do configs do paths."""
    from termometro.aliases import load_spam_config

    spam_config = spam_config or load_spam_config(Path(paths.configs) / "spam.yaml")
    grupos: dict = {}
    for ref in discover_mirrors(paths.data_raw_sanitized):
        grupos.setdefault((ref["match_id"], ref["source"]), []).append(ref["file"])
    urls = _post_url_index(paths)
    return [
        build_pair_corpus(source, match_id, files, paths.data_interim,
                          spam_config, post_urls=urls)
        for (match_id, source), files in sorted(grupos.items())
    ]
