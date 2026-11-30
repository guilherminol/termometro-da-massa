r"""Análise de frequência de apelidos no corpus congelado — insumo do gate D-23 (PIPE-01).

Plano 02-01 Task 2: lê os 6 Parquets de data/interim/comments_*.parquet
(LEITURA de análise APENAS — Pitfall 2 do RESEARCH: esses Parquets, escritos
pelo `collect`, carregam handles de terceiros NÃO mascarados; o corpus canônico
downstream é outro artefato, produzido pelo preprocess no 02-02), folda o texto
e conta ocorrências COM FRONTEIRA DE PALAVRA de cada candidato (as contagens de
substring do RESEARCH superestimam — "alan" 53 incluía "chalan" etc.).

Grava docs/evidence/alias-candidates.md com a tabela token → contagem por
fonte → jogador candidato proposto → status. O arquivo NÃO congela o
dicionário: D-23 manda o freeze passar pelo USUÁRIO (gate blocking-human da
Task 3). Este script NÃO altera configs/aliases.yaml.

Uso: uv run python scripts/alias_frequency.py
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import re  # noqa: E402  (após o setdefault de PYTHONUTF8)
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from termometro.audit.pilot_yield import PROVISIONAL_ALIASES  # noqa: E402
from termometro.config import get_paths  # noqa: E402
from termometro.extract.matching import alias_branch, fold  # noqa: E402

# Candidatos: a lista provisória do piloto (que o aliases.yaml substitui) + os
# tokens medidos no RESEARCH (Verified Corpus Numbers) + nomes genéricos
# observados (A6). Propostas são RASCUNHO — o gate D-23 decide.
CANDIDATOS: dict[str, tuple[str, str]] = {
    # token: (jogador candidato proposto, status)
    "vitão": ("?? — SÓ O USUÁRIO MAPÉIA (A5)", "confirmar no gate — maior fluxo"),
    "alan": ("Alan Franco? — genérico (A6)", "confirmar no gate"),
    "everson": ("everson", "confirmar no gate"),
    "bernard": ("bernard", "confirmar no gate"),
    "scarpa": ("scarpa", "confirmar no gate"),
    "gustavo scarpa": ("scarpa", "confirmar no gate"),
    "rubens": ("Rubens (goleiro)?", "confirmar no gate"),
    "reinier": ("reinier", "confirmar no gate"),
    "junior": ("genérico — Júnior Alonso? (A6)", "confirmar no gate"),
    "gabriel": ("genérico — Gabriel Delfim/Ágil? (A6)", "confirmar no gate"),
    "hulk": ("hulk", "confirmar no gate — filme vs jogador (D-20)"),
    "givanildo": ("hulk", "confirmar no gate"),
    "deyvinho": ("deyverson", "confirmar no gate — 0 no substring do RESEARCH"),
    "deyverson": ("deyverson", "confirmar no gate"),
    "igor": ("genérico — Igor Rabello? (A6)", "confirmar no gate"),
    "arana": ("arana", "confirmar no gate"),
    "guilherme arana": ("arana", "confirmar no gate"),
    "guilherme": ("arana (nome próprio) — genérico (A6)", "confirmar no gate"),
    "lima": ("?? — confirmar (Lima?)", "confirmar no gate"),
    "ph": ("?? — confirmar (PH?)", "confirmar no gate — token curto"),
    "gustavo": ("genérico — Scarpa? (A6)", "confirmar no gate"),
    "everton": ("?? — confirmar (Éverton é rival?)", "confirmar no gate"),
}


def _padrao_candidato(token: str) -> re.Pattern:
    """Regex do candidato com fronteira de palavra — mesma mecânica do extrator."""
    return re.compile(rf"(?<!\w){alias_branch(token)}(?!\w)")


def contar_por_fonte(paths) -> tuple[dict, dict, int]:
    """Conta ocorrências (com fronteira) de cada candidato, por fonte e total.

    Retorna (por_candidato: {token: {source: n}}, linhas_por_fonte, total_linhas).
    LEITURA de análise apenas — nada é escrito em data/.
    """
    padroes = {token: _padrao_candidato(token) for token in CANDIDATOS}
    contagens: dict[str, dict[str, int]] = {
        token: defaultdict(int) for token in CANDIDATOS
    }
    linhas_por_fonte: dict[str, int] = defaultdict(int)
    total = 0
    for parquet in sorted(paths.data_interim.glob("comments_*.parquet")):
        df = pd.read_parquet(parquet, columns=["text_original", "source"])
        for texto, fonte in zip(df["text_original"], df["source"]):
            total += 1
            fonte_chave = str(fonte) if fonte is not None else "?"
            linhas_por_fonte[fonte_chave] += 1
            if not isinstance(texto, str) or not texto:
                continue
            dobrado = fold(texto)
            for token, padrao in padroes.items():
                n = len(padrao.findall(dobrado))
                if n:
                    contagens[token][fonte_chave] += n
    return contagens, linhas_por_fonte, total


def gerar_relatorio(paths=None) -> Path:
    """Gera docs/evidence/alias-candidates.md a partir das contagens REAIS."""
    paths = paths or get_paths()
    contagens, linhas_por_fonte, total = contar_por_fonte(paths)
    fontes = sorted(linhas_por_fonte)
    tokens_ordenados = sorted(
        CANDIDATOS, key=lambda t: sum(contagens[t].values()), reverse=True
    )

    linhas: list[str] = [
        "# Candidatos a apelido — frequência REAL do corpus congelado (gate D-23)",
        "",
        f"Gerado por `scripts/alias_frequency.py` (re-executável: "
        f"`uv run python scripts/alias_frequency.py`). Corpus: {total} comentários "
        f"em {len(linhas_por_fonte)} fonte(s) — "
        + ", ".join(f"{f} {linhas_por_fonte[f]}" for f in fontes)
        + ".",
        "",
        "Contagem com FRONTEIRA DE PALAVRA sobre o texto foldado (case/acento-"
        "insensível) — as contagens de substring do RESEARCH superestimavam "
        "(\"alan\" 53 incluía \"chalan\"). LEITURA de análise apenas sobre os "
        "Parquets do `collect` (Pitfall 2); o corpus canônico downstream é o "
        "Parquet do preprocess (02-02).",
        "",
        "## PERGUNTAS ABERTAS do gate D-23 (decisão do USUÁRIO — bloqueante)",
        "",
        "1. **A5 — \"vitão\"**: a qual jogador do elenco 2026 o token se refere? "
        "É o maior fluxo de menções do corpus — mapear errado misatribui o maior "
        "fluxo. Se a resposta for NENHUM/ambíguo demais, registrar a rejeição "
        "justificada (satisfaz o gate tanto quanto o mapeamento).",
        "2. **A4 — handles**: quais @handles de jogadores entram no campo "
        "`handles:` de cada perfil? Alimentam a whitelist D-22 do sanitizador "
        "(plano 02-02) — handle faltante = menções via @handle continuam "
        "mascaradas.",
        "3. **A6 — flags ambiguous**: confirmar os perfis marcados como nome "
        "próprio genérico (guilherme, alan, gabriel, junior, igor) e o "
        "\"hulk\" filme-vs-jogador (D-20). Super-marcação custa tempo de "
        "anotador; sub-marcação envenena score por jogador.",
        "4. **Apelidos de cabeça** que o corpus não captura (ex.: \"Deyvinho\", "
        "0 ocorrências; \"Givanildo\", ~0) — acrescentar do conhecimento do "
        "usuário.",
        "",
        "## Tabela de frequência (contagens reais desta execução)",
        "",
        "| token | " + " | ".join(fontes) + " | total | jogador candidato (proposta) | status |",
        "|---|" + "---|" * (len(fontes) + 3),
    ]
    for token in tokens_ordenados:
        por_fonte = contagens[token]
        tot = sum(por_fonte.values())
        proposta, status = CANDIDATOS[token]
        celulas = " | ".join(str(por_fonte.get(f, 0)) for f in fontes)
        linhas.append(f"| {token} | {celulas} | {tot} | {proposta} | {status} |")

    linhas += [
        "",
        "## Notas",
        "",
        "- Contagens são OCORRÊNCIAS (um comentário com 2 \"hulk\" conta 2) — a "
        "unidade do funil é outra (1 linha por jogador×comentário, D-24).",
        "- Tokens 0 no corpus NÃO são descartados: \"deyvinho\"/\"givanildo\" "
        "mediram ~0 aqui e ainda entram por conhecimento de cabeça (D-23).",
        "- NENHUMA alteração é feita em configs/aliases.yaml por este script — "
        "o congelamento é do usuário no gate D-23 (Task 3).",
        "",
        "---",
        "",
        f"*Gerado em 2026-09-16 pelo executor do plano 02-01 (Task 2).*",
    ]

    destino = paths.root / "docs" / "evidence" / "alias-candidates.md"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    return destino


if __name__ == "__main__":
    caminho = gerar_relatorio()
    print(f"relatório gravado: {caminho}")
    print("\n".join(Path(caminho).read_text(encoding="utf-8").splitlines()[:6]))
