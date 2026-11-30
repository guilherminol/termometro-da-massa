"""Camada de coleta: um módulo por fonte, todos escrevendo o MESMO schema canônico.

- cache.py: wrapper cache-first (COLETA-03) — toda coleta passa por aqui.
- x_twitter.py: adapter do actor X → registro canônico (COLETA-01).
- instagram.py: nasce no plano 01-03 (D-07: X primeiro, IG depois).
- cost_ledger.py: ledger de custo append-only por run (Pattern 5).
"""
