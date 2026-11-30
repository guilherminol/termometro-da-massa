"""Filtros do funil "relevantes": sem-texto (D-19) e idioma (D-16).

Funções puras no estilo `collect/dedupe.py`: devolvem (manteve, delta_de_contador)
e NUNCA mutam a entrada. Nenhum registro é descartado silenciosamente — todo
descarte incrementa EXATAMENTE UM contador nomeado do funil (COLETA-05/Pitfall 6).

- D-19: comentário sem texto utilizável (só emoji/imagem/vazio/pontuação) não
  tem menção nem sentimento — sai na etapa "relevantes" com contador próprio.
- D-16: gate `lang == "pt"` usa o campo da PLATAFORMA (X já carrega; BERTimbau
  é pt-only). `lang` None/ausente MANTÉM o registro (schema-tolerante — IG é
  assim em 123/123 linhas; a maioria dos casos IG é o caminho tolerante, não
  uma borda) e conta no sub-contador `lang_ausente` de MANTIDOS — fica FORA da
  soma de descartes (contrato herdado pelo counters.json do 02-02).
"""

import os
import re

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

from termometro.extract.matching import fold  # noqa: E402  (após o setdefault)

# Nome do contador de descarte por falta de texto utilizável (D-19).
COUNTER_SEM_TEXTO = "sem_texto_utilizavel"
# Nome do contador de descarte por idioma não-pt (D-16).
COUNTER_LANG_NAO_PT = "lang_nao_pt"
# Sub-contador de registros MANTIDOS sem campo lang (D-16; IG) — fora da soma
# de descartes do funil.
COUNTER_LANG_AUSENTE = "lang_ausente"


def has_usable_text(text) -> bool:
    """True se sobra ao menos um caractere alfanumérico após strip (D-19).

    Emoji não é alfanumérico: "🙏🏻" → False (o contador D-19 mede ~9 linhas no
    corpus congelado). None/ausente → False (nunca crash).
    """
    if not isinstance(text, str):
        return False
    return any(ch.isalnum() for ch in text.strip())


def filter_lang_pt(record) -> tuple[bool, str | None]:
    """Gate de idioma D-16 — devolve (manteve, contador_de_descarte ou None).

    - `lang` None/ausente → MANTÉM (D-16 schema-tolerante; o chamador soma
      `lang_ausente` quando `record.get("lang") is None`).
    - `lang == "pt"` (case-insensitive) → MANTÉM.
    - qualquer outro valor → DESCARTA com contador `lang_nao_pt`.
    """
    lang = record.get("lang") if hasattr(record, "get") else None
    if lang is None:
        return True, None
    if str(lang).strip().lower() == "pt":
        return True, None
    return False, COUNTER_LANG_NAO_PT


# Nome do contador de descarte por near-duplicate (D-18).
COUNTER_NEAR_DUP = "near_dup_autor_texto"


def filter_near_duplicates(records, match_id) -> list:
    """D-18 — near-duplicate por `author_hash` + texto foldado idêntico DENTRO
    da mesma partida: 2ª+ ocorrência descartada, PRIMEIRA vence, ordem
    preservada. Chame POR PARTIDA (o build_corpus constrói por par match×fonte;
    `match_id` nomeia o escopo no contador `near_dup_autor_texto` do funil).

    Registros sem `author_hash` ou sem texto utilizável NUNCA colapsam — não há
    chave suficiente para julgar duplicidade (mesmo princípio do dedupe.py para
    `comment_id` None). Retorna NOVA lista (nunca muta a entrada — o raw é
    imutável por contrato).

    Texto comparado com `fold()` (caixa/acento-insensível, a MESMA dobra do
    extrator): "Vamooo GALO" e "vamooo galo" são a mesma FRASE.

    Reversibility: COSTLY (D-18) — mudar esta política depois invalida qualquer
    anotação (gold/silver da Phase 3) feita sobre o corpus e exige reanotar.
    """
    del match_id  # escopo documentado: o chamador constrói por partida
    vistas: set = set()
    out: list = []
    for record in records:
        get = record.get if hasattr(record, "get") else None
        autor = get("author_hash") if get else None
        texto = get("text_original") if get else None
        if not autor or not isinstance(texto, str) or not texto:
            out.append(record)  # sem chave suficiente — nunca colapsa
            continue
        chave = (autor, fold(texto))
        if chave in vistas:
            continue
        vistas.add(chave)
        out.append(record)
    return out


def filter_spam(records, spam_config) -> tuple[list, dict]:
    """D-17 — spam/promoção por heurísticas leves do spam.yaml validado.

    A ALLOWLIST é checada ANTES de qualquer padrão (salvaguarda pinada do
    usuário: hashtag de campanha da torcida NUNCA é sinal de spam — padrões
    miram FORMATO promocional). Contador POR padrão (`spam_<name>`) — nenhum
    bloqueio sem contador auditável; NUNCA loga nem devolve o conteúdo do
    comentário descartado (V7 — loga-se contagem, não texto).

    Registro que casa 2 padrões cai em EXATAMENTE 1 contador (o primeiro na
    ordem do config) — a identidade do funil não conta descarte dobrado.
    Registros sem texto nunca são spam (nada a casar). Puro: nova lista.
    O terceiro formato nomeado pela D-17 ("texto idêntico repetido da mesma
    conta na partida") é POLÍTICA do near-dup D-18 — roda ANTES deste filtro
    na ordem pinada A8, e não é regex deste config.
    """
    padroes = [(p.name, re.compile(p.regex)) for p in spam_config.patterns]
    allowlist = [
        fold(a.strip()) for a in (spam_config.allowlist or [])
        if isinstance(a, str) and a.strip()
    ]
    kept: list = []
    counters: dict[str, int] = {}
    for record in records:
        get = record.get if hasattr(record, "get") else None
        texto = get("text_original") if get else None
        if not isinstance(texto, str) or not texto:
            kept.append(record)  # sem texto não há padrão a casar
            continue
        dobrado = fold(texto)
        if any(token in dobrado for token in allowlist):
            kept.append(record)  # salvaguarda: campanha orgânica protegida
            continue
        for nome, rx in padroes:
            if rx.search(texto):
                contador = f"spam_{nome}"
                counters[contador] = counters.get(contador, 0) + 1
                break
        else:
            kept.append(record)
    return kept, counters
