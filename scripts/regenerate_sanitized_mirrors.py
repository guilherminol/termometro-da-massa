"""Regeneração LOCAL dos espelhos sanitizados (01-06, CR-01 — Gap 1).

Percorre `data/raw/` (rglob de raw.jsonl), deriva source/match_id/cache_key do
caminho (`data/raw/<source>/<match_id>/<cache_key>/raw.jsonl`) e regenera cada
`raw-sanitized.jsonl` via `run_sanitized_mirror` com o salt do `.env` — o
MESMO salt do congelamento, para os hashes dos espelhos permanecerem
consistentes com os Parquets canônicos (D-10).

Garantias estruturais (T-01-G1-03/T-01-G1-04):
- ZERO rede: não importa cliente Apify, não tem caminho de chamada externa —
  só leitura de data/raw e escrita de data/raw-sanitized (nenhum gasto;
  ledger de custo intocado);
- asserção de contagem de linhas 1:1 por arquivo — qualquer desvio entre o
  raw de origem e o espelho produzido é erro (exit não-zero listando os
  arquivos), nunca um espelho silenciosamente truncado;
- `--only <cache_key>` regenera um único espelho (pilotagem do 01-06: o
  Santos 862f0c9e9c7f, o mais contaminado, antes do batch).

Windows/UTF-8 (padrão S5 do projeto): `encoding="utf-8"` explícito em todo
open. Uso: `uv run python scripts/regenerate_sanitized_mirrors.py [--only KEY]`.
"""

import argparse
import sys
from pathlib import Path

from termometro.cli import run_sanitized_mirror
from termometro.config import get_paths, get_settings


def _count_data_lines(path: Path) -> int:
    """Linhas de DADO do arquivo (não-vazias) — a mesma definição de linha que
    run_sanitized_mirror usa ao copiar o raw."""
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="regenerate_sanitized_mirrors",
        description=(
            "Regenera os espelhos sanitizados de data/raw/ LOCALMENTE — zero "
            "rede, zero gasto Apify, ledger intocado (01-06, CR-01)"
        ),
    )
    parser.add_argument(
        "--only",
        default=None,
        help="regenera apenas o espelho deste cache_key (pilotagem)",
    )
    args = parser.parse_args(argv)

    paths = get_paths()
    salt = get_settings().author_hash_salt
    if not salt:
        print(
            "ERRO: AUTHOR_HASH_SALT ausente no .env — regenerar sem o salt do "
            "congelamento mudaria todo author_hash (D-10: o salt é estável "
            "para sempre)",
            file=sys.stderr,
        )
        return 2

    raws = sorted(paths.data_raw.rglob("raw.jsonl"))
    if not raws:
        print(f"ERRO: nenhum raw.jsonl em {paths.data_raw}", file=sys.stderr)
        return 2

    erros: list[str] = []
    regenerados = 0
    for raw in raws:
        cache_dir = raw.parent.name
        if args.only is not None and cache_dir != args.only:
            continue
        match_id = raw.parent.parent.name
        source = raw.parent.parent.parent.name
        out = run_sanitized_mirror(
            raw, source, match_id, salt, paths.data_raw_sanitized
        )
        n_raw = _count_data_lines(raw)
        n_out = _count_data_lines(out)
        if n_raw != n_out:
            erros.append(
                f"{source}/{match_id}/{cache_dir}: raw {n_raw} linhas != "
                f"espelho {n_out} linhas (regeneração 1:1 violada)"
            )
            continue
        regenerados += 1
        print(f"  {source}/{match_id}/{cache_dir}: {n_out} linha(s)")

    if erros:
        print(
            f"ERRO: {len(erros)} espelho(s) com contagem de linhas divergente:",
            file=sys.stderr,
        )
        for erro in erros:
            print(f"  - {erro}", file=sys.stderr)
        return 1

    print(f"regenerados: {regenerados} espelho(s) — zero rede, ledger intocado")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
