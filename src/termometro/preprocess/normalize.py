r"""text_norm: as EXATAS 3 reescritas do plano (D-12, D-13, D-14) — e nada mais (D-15).

BERTimbau é CASED (do_lower_case=False): caixa, acento e emoji carregam sinal —
`text_norm` NUNCA aplica lowercase, stemming, remoção de stopword ou substituição
de gíria (proibição D-15; gíria é documento de apoio, não transformação).

As 3 reescritas, NESTA ORDEM:
- D-12: URLs → placeholder fixo "[LINK]" (preserva "havia um link" — às vezes é
  spam/promoção — sem poluir tokens do BERTimbau).
- D-13: hashtags perdem só o cerilha — "#forascarpa" → "forascarpa" (hashtag
  costuma SER sentimento puro; o sinal lexical fica para o tokenizer).
- D-14: repetição 3+ → 2, SOMENTE sobre caracteres de palavra (\w) — runs de
  emoji (sequências com modificador de tom de pele presentes no corpus) e
  pontuação ("sumiu!!!") permanecem intactos (Pitfall 5).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import re  # noqa: E402  (após o setdefault de PYTHONUTF8)

# Constantes compiladas no topo (convenção do módulo — 02-PATTERNS.md).
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
HASHTAG_RE = re.compile(r"#(\w+)", re.UNICODE)
# Somente \w: colapsar dentro de emoji composto corromperia a renderização
# (Pitfall 5) — emoji NÃO é caractere de palavra e passa intocado.
REPEAT_RE = re.compile(r"(\w)\1{2,}", re.UNICODE)

LINK_PLACEHOLDER = "[LINK]"


def normalize_text(text):
    """Aplica D-12 → D-13 → D-14 e faz strip final; caixa/acento/emoji intocados.

    `text` None/vazio devolve a ENTRADA sem crash (tolerância a schema herdada
    dos adapters). Função pura — nunca muta a entrada.
    """
    if not text:
        return text
    out = URL_RE.sub(LINK_PLACEHOLDER, text)
    out = HASHTAG_RE.sub(r"\1", out)
    out = REPEAT_RE.sub(r"\1\1", out)
    return out.strip()
