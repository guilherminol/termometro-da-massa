"""Coleta X de contingência (2026-11-03): kaito (G-1) segue morto, então o
driver usa o mecanismo `search_conversation` do apidojo — recusado no Free por
cobrar itens-placeholder (gate G-1) e VIÁVEL no plano STARTER.

Patchs vs CLI puro:
- `--x-mechanism search_conversation` em todas as partidas;
- `_update_collection_audit` NULO durante a execução: a coleta IG (driver
  collect_via_official_ig.py) roda em paralelo e ambos fariam read-modify-write
  concorrente no matches.yaml. O audit trail é reconstruído depois com um
  segundo passe cache-HIT (sem custo Apify).

Pós-checagem: partida com 0 itens em post de conversa grande = provável corrida
do dataset do apidojo (iterar imediatamente após o fim do run retorna vazio) —
apagar o dir do run e re-coletar.

Uso: python scripts/collect_x_via_search_conversation.py <match_id> ...
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import termometro.cli as cli  # noqa: E402


def main() -> int:
    cli._update_collection_audit = lambda *a, **k: None  # audit no 2º passe
    rc = 0
    for match_id in sys.argv[1:]:
        print(f"=== {match_id} [x:search_conversation] ===", flush=True)
        code = cli.collect(
            ["--match", match_id, "--source", "x", "--x-mechanism", "search_conversation"]
        )
        if code != 0:
            rc = code
    return rc


if __name__ == "__main__":
    sys.exit(main())
