r"""Matching do dicionário de apelidos com fold que PRESERVA offsets (PIPE-03, D-25).

Arquitetura pinada pela pesquisa da fase (RESEARCH Patterns 1-2, Pitfalls 1 e 4):
a extração NUNCA casa sobre `text_norm` — D-12 ([LINK]), D-13 (perde o #) e
D-14 (colapso 3+→2) mudam o comprimento da string, então offsets medidos lá não
apontam para o lugar certo em `text_original`. Em vez disso, o match roda sobre
`fold(text_original)`, uma transformação 1 código-point → 1 código-point com o
INVARIANTE `len(fold(t)) == len(t)` — todo span `(start, end)` recorta
`text_original` diretamente, sem mapa de volta.

Fronteiras de palavra: SEMPRE `(?<!\w)…(?!\w)` — `\b` cru falha em
sublinhado/dígito ("hulk_10" casaria "hulk") e substring cru pega palavras
alheias ("alan" casaria "chalan"). Cada apelido entra com `re.escape`
(texto de config nunca vira sintaxe de regex).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import re  # noqa: E402  (após o setdefault de PYTHONUTF8)
import unicodedata  # noqa: E402

# Tabela de dobra construída 1x no import (pré-compostos acentuados → base,
# A-Z → a-z; `.lower()` final é cinto-e-cóleras). str.translate mapeia
# código-point → código-point, então o comprimento é preservado SEMPRE —
# é exatamente isso que mantém os spans 1:1 com text_original (D-25).
_DEACCENT = {
    cp: ord(unicodedata.normalize("NFD", chr(cp))[0])
    for cp in range(0x00C0, 0x0180)
    if unicodedata.category(chr(cp)).startswith("L")
    and len(unicodedata.normalize("NFD", chr(cp))) > 1
}
_FOLD_TABLE = str.maketrans(
    {**_DEACCENT, **{cp: cp + 0x20 for cp in range(ord("A"), ord("Z") + 1)}}
)


def fold(text: str) -> str:
    """Dobra caixa e acentos preservando o comprimento — `len(fold(t)) == len(t)`.

    Cada caractere vira EXATAMENTE um caractere (pré-compostos acentuados → base
    via str.translate; A-Z → a-z na tabela; `.lower()` cobre o resto — o único
    código-point que `str.lower()` expande, U+0130 'İ', já está na tabela e vira
    'i' 1:1). Emoji e pontuação passam intocados. `text` None/vazio volta como
    veio ("" → "", None → None).
    """
    if not text:
        return text
    return text.translate(_FOLD_TABLE).lower()


def alias_branch(alias: str) -> str:
    r"""Corpo de regex de UM apelido foldado — tokens múltiplos unidos por `\s+`.

    "guilherme arana" vira `guilherme\\s+arana`: casa com 1+ espaços/quebras
    entre os tokens. Cada token passa por `re.escape` (apelido de config nunca
    interpreta regex).
    """
    folded = fold(alias)
    return r"\s+".join(re.escape(tok) for tok in folded.split())


def build_alias_matcher(aliases) -> re.Pattern:
    r"""Compila a alternância ÚNICA de todos os apelidos, longest-first.

    Ordena por `len(fold(alias))` decrescente para que, na mesma posição, o
    apelido MAIS LONGO vença ("guilherme arana" casa o alias completo, não só
    "arana"; e não engole o span de outro perfil). Fronteiras
    `(?<!\w)…(?!\w)` em toda a alternância (Pitfall 4). Lista vazia → padrão
    que nunca casa (extrator devolve zero menções sem crash).
    """
    tokens = [str(a) for a in aliases if a and str(a).strip()]
    # Ordena por len(fold(alias)) decrescente — o MAIS LONGO vence na posição
    # (pinado no plano; ordenar pelo corpo de regex seria aproximação frágil,
    # pois re.escape/\s+ mudam o comprimento do branch).
    pares = sorted(
        ((len(fold(a)), alias_branch(a)) for a in tokens),
        key=lambda par: par[0],
        reverse=True,
    )
    branches = [corpo for _, corpo in pares]
    if not branches:
        # (?!) é um lookahead negativo do vazio — nunca casa em posição alguma.
        return re.compile(r"(?!)")
    return re.compile(rf"(?<!\w)(?:{'|'.join(branches)})(?!\w)")
