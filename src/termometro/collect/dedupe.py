"""Dedupe/higiene leve por ID de plataforma (condição do G-1, Pattern 2).

A condição imposta pelo usuário na resposta 5 do gate G-1 (2026-09-14):
**coleta em escala só prossegue com o dedupe de comentários distintos
provado** — o corpus de uma partida (todos os posts da fonte) sai com
`distinct_ids == total_rows`.

A chave canônica de dedupe é `comment_id` (o ID da plataforma — tweet id /
comment id), único estável dentro da fonte. Política:

- PRIMEIRA ocorrência vence; ordem dos registros preservada (raw é append e
  o espelho sanitizado é rastreável na ordem de coleta).
- Dedupe acontece por PARTIDA+fonte, DEPOIS de acumular todos os posts: o
  mesmo comentário pode voltar em runs de posts diferentes (conversas se
  sobrepõem — ex.: resposta que cita dois posts da partida).
- Registro sem `comment_id` (None — schema-tolerante) NÃO participa do
  dedupe: não colide com outro None e não derruba o run.
"""

from typing import Iterable


def dedupe_by_comment_id(records: Iterable[dict]) -> list[dict]:
    """Mantém a primeira ocorrência de cada `comment_id`; ordem preservada.

    Registros sem `comment_id` (None/ausente) são sempre mantidos — não há
    ID de plataforma para julgar duplicidade. Retorna NOVA lista (nunca
    muta a entrada — o raw é imutável por contrato).
    """
    seen: set = set()
    out: list[dict] = []
    for record in records:
        comment_id = record.get("comment_id") if hasattr(record, "get") else None
        if comment_id is None:
            out.append(record)
            continue
        if comment_id in seen:
            continue
        seen.add(comment_id)
        out.append(record)
    return out
