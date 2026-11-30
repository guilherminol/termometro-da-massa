r"""Funil de cobertura COLETA-05 (02-03): espelhos → contadores na ordem A8 →
menções → relatório JSON com a identidade AFIRMADA (T-02C-01) e agregado por
partida para a decisão D-27 da partida held-out.

compute_funnel RE-DERIVA os contadores a partir dos ESPELHOS sanitizados usando
AS MESMAS funções do 02-02 (dedupe_by_comment_id, filter_near_duplicates D-18,
has_usable_text D-19, filter_lang_pt D-16, filter_spam D-17 — a MESMA ordem
pinada A8 do build_corpus, primeiro filtro que casar reivindica o drop) e o
extrator do 02-01 (mentions_for_comment) — UMA única lógica de contagem no repo,
nunca recontagem à mão.

`lang_ausente` é sub-contagem de MANTIDOS (D-16, IG sem campo) e fica FORA do
dict `descartes` do relatório — mesmo contrato do counters.json do 02-02.

A identidade `coletados == relevantes + Σ descartes` é AFIRMADA ANTES de gravar
cada relatório (T-02C-01): relatório que não fecha não é gravado — é exatamente
quando o usuário for usá-lo (decisão D-27) que ele não pode mentir (Pitfall 6).

Relatórios QUALIFICADOS por fonte (`funnel-<match>-<source>.json` — precedente
anti-clobber do 01-04: fontes diferentes da MESMA partida nunca se sobrescrevem).
`pontuados` permanece null na Fase 2 (só a Phase 5 popula — ROADMAP critério 3).
T-02C-04: relatórios carregam CONTAGENS, nunca texto de comentário (V7).
T-02C-05: o resultado V/E/D do agregado vem do matches.yaml validado por
pydantic (backbone COLETA-04) — nunca digitado à mão no relatório.
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import json  # noqa: E402  (após o setdefault de PYTHONUTF8)
import logging  # noqa: E402
from pathlib import Path  # noqa: E402

from termometro.aliases import build_alias_index, load_aliases, load_spam_config  # noqa: E402
from termometro.collect.dedupe import dedupe_by_comment_id  # noqa: E402
from termometro.config import load_matches  # noqa: E402
from termometro.extract.matching import build_alias_matcher  # noqa: E402
from termometro.extract.mentions import mentions_for_comment  # noqa: E402
from termometro.preprocess.build_corpus import discover_mirrors, read_mirror_records  # noqa: E402
from termometro.preprocess.filters import (  # noqa: E402
    filter_lang_pt,
    filter_near_duplicates,
    filter_spam,
    has_usable_text,
)

logger = logging.getLogger(__name__)


def compute_funnel(match_id, source, paths, spam_config=None, matcher=None,
                   aliases_index=None) -> dict:
    """Re-deriva os contadores do funil de UM par match×source a partir dos
    ESPELHOS sanitizados (COLETA-05).

    Assembly (mesma do build_corpus: não-comentários fora, dedupe por
    comment_id — `coletados` = distintos) → funil A8 na ordem pinada
    (near-dup D-18 → sem-texto D-19 → lang D-16 → spam D-17; `dedupe_comment_id`
    fica 0 pois a assembly é upstream) → extração do dicionário congelado sobre
    os SOBREVIVENTES → com_mencao/mencoes/mencoes_ambiguas/mencoes_nao_pontuaveis;
    `pontuados` None (Phase 5). `lang_ausente` fora do dict descartes (D-16).

    spam_config/matcher/aliases_index injetáveis (o CLI carrega uma vez por
    run); default: spam.yaml e aliases.yaml do configs — o dicionário é o
    CONGELADO (D-23), a mesma fonte do termometro-extract. Espelho ausente →
    FileNotFoundError nomeando o caminho (o CLI converte em exit 2).
    """
    mirror_files = [
        ref["file"]
        for ref in discover_mirrors(paths.data_raw_sanitized)
        if ref["match_id"] == match_id and ref["source"] == source
    ]
    if not mirror_files:
        raise FileNotFoundError(
            f"Espelho sanitizado não encontrado para o par '{match_id}' "
            f"[{source}] em {Path(paths.data_raw_sanitized)} — rode a coleta e "
            "scripts/regenerate_sanitized_mirrors.py antes do funil"
        )
    if spam_config is None:
        spam_config = load_spam_config(Path(paths.configs) / "spam.yaml")
    if matcher is None or aliases_index is None:
        aliases = load_aliases()
        aliases_index = build_alias_index(aliases)
        matcher = build_alias_matcher(aliases_index.keys())

    # --- assembly (a MESMA do corpus canônico: coletados = distintos) --------
    registros: list = []
    for mirror in mirror_files:
        novos, _excluidos = read_mirror_records(mirror, source, match_id, {})
        registros.extend(novos)
    deduped = dedupe_by_comment_id(registros)
    coletados = len(deduped)

    # --- funil A8: cada registro cai no PRIMEIRO filtro que casar ------------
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
        manteve, _contador = filter_lang_pt(r)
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

    # --- extração sobre os sobreviventes (o extrator do 02-01, D-24/D-25) ----
    linhas: list = []
    for r in atuais:
        linhas.extend(mentions_for_comment(r, matcher, aliases_index))

    return {
        "coletados": coletados,
        "descartes": descartes,
        "lang_ausente": lang_ausente,
        "relevantes": relevantes,
        "com_mencao": len({l["comment_id"] for l in linhas}),
        "mencoes": len(linhas),
        "mencoes_ambiguas": sum(1 for l in linhas if l["ambiguous"]),
        "mencoes_nao_pontuaveis": sum(1 for l in linhas if l["nao_pontuavel"]),
        "pontuados": None,  # populado a partir da Phase 5 (ROADMAP critério 3)
    }


def funnel_report(match_id, source, paths, stages=None) -> dict:
    """Afirma a identidade, grava o JSON qualificado por fonte e devolve o
    relatório (COLETA-05).

    A identidade `coletados == relevantes + Σ descartes` é AFIRMADA AQUI, antes
    de qualquer gravação (T-02C-01, Pitfall 6): contadores que não fecham
    perdem a credibilidade exatamente na decisão D-27 — violação levanta
    ValueError e NENHUM arquivo é gravado (o CLI converte em exit 1).

    Arquivo: `logs/audit/funnel-<match>-<source>.json` (ensure_ascii=False,
    UTF-8 — padrão S5); mesmo match com fontes diferentes não colidem e fontes
    diferentes com o mesmo match tampouco (precedente do fix anti-clobber do
    01-04 em yield-<match>-<source>.json). `stages` é injetável — os testes
    usam um doctored para provar o gate da identidade.
    """
    if stages is None:
        stages = compute_funnel(match_id, source, paths)
    soma = sum(stages["descartes"].values())
    if stages["coletados"] != stages["relevantes"] + soma:
        raise ValueError(
            f"identidade do funil violada: coletados ({stages['coletados']}) != "
            f"relevantes ({stages['relevantes']}) + soma dos descartes ({soma}) "
            f"— {stages['descartes']}; relatório que não fecha não é gravado "
            "(T-02C-01 — é dele que vem a decisão D-27)"
        )
    report = {"match_id": match_id, "source": source, "stages": stages}
    report_dir = Path(paths.logs_cost).parent / "audit"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"funnel-{match_id}-{source}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def aggregate_reports(reports, matches_file=None) -> dict:
    """Agregado por partida — o insumo da decisão D-27 (partida held-out).

    Para cada match_id, soma coletados/relevantes/com_mencao/mencoes através
    das fontes e computa o VOLUME DE MENÇÕES PONTUÁVEIS (`mencoes -
    mencoes_nao_pontuaveis`; menções ambiguous seguem dentro — a decisão
    filme-vs-jogador é da anotação, D-20) + o resultado V/E/D lido do
    matches.yaml pelo match_id (T-02C-05: o backbone COLETA-04 é a fonte —
    nunca digitado à mão). Schema-tolerante: matches.yaml ausente/ilegível →
    resultado None + warning, o agregado não quebra (partida fora do backbone
    idem). Contagens apenas — nunca texto de comentário (T-02C-04/V7).
    """
    por_partida: dict = {}
    for rep in reports:
        st = rep["stages"]
        agg = por_partida.setdefault(
            rep["match_id"],
            {
                "coletados": 0,
                "relevantes": 0,
                "com_mencao": 0,
                "mencoes": 0,
                "mencoes_nao_pontuaveis": 0,
                "mencoes_pontuaveis": 0,
                "fontes": [],
            },
        )
        for chave in (
            "coletados", "relevantes", "com_mencao", "mencoes",
            "mencoes_nao_pontuaveis",
        ):
            agg[chave] += int(st[chave])
        agg["mencoes_pontuaveis"] += int(st["mencoes"]) - int(
            st["mencoes_nao_pontuaveis"]
        )
        agg["fontes"].append(rep["source"])

    resultados: dict = {}
    if matches_file is not None and Path(matches_file).exists():
        try:
            for m in load_matches(matches_file).matches:
                resultados[m.match_id] = m.result
        except Exception as e:  # noqa: BLE001 — proveniência é best-effort
            logger.warning(
                "matches.yaml ilegível para o agregado (%s) — resultado None", e
            )
    for match_id, agg in por_partida.items():
        agg["resultado"] = resultados.get(match_id)

    return {"por_partida": dict(sorted(por_partida.items()))}
