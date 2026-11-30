"""Template do prompt do anotador — versionado e congelado (03-01, PIPE-04).

Primeiro template de prompt LLM do repo (sem análogo — 03-PATTERNS). Fonte de
verdade do conteúdo: `docs/anotacao/diretrizes-v1.md` (D-26) — o template
DESTILA as diretrizes, nunca reinventa. Contratos:

- instructions = papel do anotador + destilado CONGELADO das diretrizes (as 3
  classes, regra de comentário misto, few-shots INLINE FIXOS da tabela de
  casos difíceis reais). É o que carrega o `prompt_version` do annotator.yaml;
  few-shot dinâmico é PROIBIDO (mudaria o prompt por chamada e quebraria a
  semântica do cache D-24).
- Emenda D-38 (2026-09-21, dono durante o gate RIGOR-02): a regra de
  substituição/escalação (reclamação da ENTRADA do jogador = negativo para
  ele; reclamação da SAÍDA = positivo) entrou NOS INSTRUCTIONS e bumpou o
  `prompt_version` (v1 → v2) ANTES da primeira chamada do piloto do 03-04 —
  honestidade de cache: nunca misturar anotador no meio do corpus; os
  rótulos do smoke sob a tupla antiga re-rotulam do zero via --relabel-all.
  Exemplo real congelado na tabela: comment_id 2097843312166068367
  (docs/anotacao/diretrizes-v1.md, v1 emendada).
- Emenda v3 (2026-09-24, decisão D-35 do dono — opção `novo-prompt-version`):
  o piloto v2 REPROVOU o gate (κ positivo 0.51 / neutro 0.25 / negativo 0.53
  — pacote docs/evidence/fase3-gate-kappa.md). Diagnóstico do dono: o jev lê
  ironia/deboche LITERALMENTE (ex.: "Obrigado Vitor Hugo, Lyanco e Fred"
  pós-derrota marcado positivo) e produz neutro abaixo da proporção das
  diretrizes (62 vs 101 do gold). v3 reforça: ironia pelo significado
  PRETENDIDO com few-shot do agradecimento sarcástico pós-jogo ruim,
  neutro com narrativa factual + regra "não force polaridade", e a regra
  D-38 com o espelho de quem ficou de fora. Bump v2 → v3 ANTES do re-piloto
  integral (--relabel-all; cache MISS garantido; κs da v2 ficam como
  comparação — anti-clobber T-03D-02).
- Emenda v4 (2026-09-24, TRIAL do fallback documentado — D-35 opção (a),
  executor por AUSÊNCIA do dono na 2ª falha do gate): o re-piloto v3 REPROVOU
  o gate de novo (κ global 0.4698; positivo 0.4986 / neutro 0.2621 / negativo
  0.5455 — pacote docs/evidence/fase3-gate-kappa.md) — a iteração de prompt
  esgotou-se no primitivo `choice` do Decisions API. A tupla corrente passa a
  ser o FALLBACK DOCUMENTADO google/gemini-2.5-flash-lite via TRANSPORTE CHAT
  (envelope 03-AI-SPEC §3 — a privacidade POR REQUEST volta a valer:
  extra_body provider.require_parameters + data_collection "deny" em 100% das
  chamadas, D-33). As instruções v3 são PRESERVADAS (ironia pelo significado
  PRETENDIDO com few-shots reais, regra D-38 explícita com espelho, neutro
  reforçado) e a regra 7 é ADAPTADA ao contrato de saída do chat: objeto JSON
  {label, confidence, justificativa} via response_format json_schema
  estruturado + validação Pydantic client-side (AI-SPEC §4b). Bump v3 → v4
  ANTES do re-piloto integral (--relabel-all; cache MISS garantido; κs v2/v3
  ficam como comparação — anti-clobber T-03D-02). TRIAL, não freeze: a
  decisão do dono permanece AGUARDANDO (D-35).
- A ordem das classes é FIXA e congelada dentro do prompt_version — viés de
  posição auditável e constante, nunca intermitente (AI-SPEC §1b/Pezeshkpour).
- state = o COMENTÁRIO do row com o span da menção marcado «assim» + o
  player_slug em julgamento (julgamento POR MENÇÃO — Pitfall 6). Menção
  `nao_pontuavel` NUNCA chega aqui (guarda no runner do 03-03, D-21).
- Truncation de comentário longo: cap que PRESERVA os spans íntegros (nunca
  corta o trecho julgado; AI-SPEC §4b) e devolve flag `truncado` para o
  ledger do runner (nada some sem rastro).
- Hash SHA-256 do template via stdlib hashlib (molde `stable_digest` de
  config.py): o 03-04 grava este hash no relatório do piloto — editar o
  template sem bump de `prompt_version` é erro de configuração detectável.
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import hashlib  # noqa: E402  (após o setdefault de PYTHONUTF8)

# Cap de caracteres do comentário no state (AI-SPEC §4b: comentários são
# curtos, ~100 tokens; o cap existe para o raro outlier — nunca corta o span).
COMMENT_MAX_CHARS = 1200

# Destilado das 3 classes D-26 — critérios da questão `choice` do transporte
# decisions (fonte única AQUI; client.py importa — dicionário e consumidor
# compartilham a mesma verdade, mesmo princípio D-22/D-23).
CLASS_CRITERIA = {
    "positivo": (
        "Elogio, defesa ou satisfação com o jogador em julgamento."
    ),
    "neutro": (
        "Registro factual sem juízo do torcedor (comunicado, escalação, lesão, "
        "substituição, narrativa factual do jogo); citação de terceiros sem "
        "juízo próprio também é neutro — não force polaridade quando o "
        "torcedor apenas relata."
    ),
    "negativo": (
        "Crítica, ironia ou frustração com o jogador em julgamento; ironia "
        "rotula o significado PRETENDIDO (kkk/🤡 é deboche → negativo)."
    ),
}

# Template CONGELADO das instructions — editar este texto exige bump de
# `prompt_version` em configs/annotator.yaml (regra do annotator.yaml).
INSTRUCTIONS_TEMPLATE = """\
Você é um anotador de sentimento de torcedor para um estudo acadêmico de \
futebol brasileiro (ABSA, canon SemEval-2014 Task 4). Tarefa: julgar UMA \
menção a UM jogador em um comentário e classificar o sentimento do torcedor \
sobre AQUELE jogador.

Regras:
1. A unidade de julgamento é a MENÇÃO (o trecho do jogador marcado entre «» \
no comentário), nunca o comentário inteiro, o time ou o técnico. Em comentário \
misto, cada menção recebe sua classe de forma INDEPENDENTE — o sentimento de \
uma não contamina a outra. Exemplo-âncora: "Outra partidaça do Vitão, Cisse e \
Passini. Alexander tem bola demais. Dudu é peso morto." → Vitão positivo, \
Cisse positivo, Dudu negativo.
2. As 3 classes, nesta ordem fixa:
   - positivo: elogio, defesa ou satisfação com o jogador.
   - neutro: registro factual sem juízo do torcedor — comunicado, lesão, \
escalação, substituição, citação de terceiros, narrativa factual do jogo. \
NÃO force polaridade quando o torcedor apenas relata fatos: neutro é classe \
legítima e comum nas diretrizes, não rejeição.
   - negativo: crítica, ironia ou frustração com o jogador.
3. Ironia/deboche: rotule o significado PRETENDIDO, NUNCA o literal (exemplos \
REAIS do corpus):
   - Riso de zombaria: "Fico com pena do Vitão. Lyanco?kkkkkkkk🤡🤡" → kkk + \
palhaço zombam DO Lyanco → NEGATIVO (o riso aqui não é gracejo).
   - Elogio negado (dupla negação): "ele não é craque" → NEGATIVO.
   - Agradecimento/elogio sarcástico pós-jogo ruim: "Obrigado X, Y e Z." \
escrito após derrota ou atuação ruim é DEBOCHE com os citados → NEGATIVO \
para eles (o "obrigado" literal não é gratidão — é ironia cobrando os \
culpados).
4. Gírias: "bagre" = desempenho ruim → NEGATIVO; "craque" = muito acima da \
média → POSITIVO. Citação de terceiro sem juízo próprio → NEUTRO.
5. Substituição/escalação (regra D-38): reclamação da ENTRADA do jogador é \
NEGATIVO para ele ("nunca mais coloca o X no lugar do Y" → X NEGATIVO, \
Y POSITIVO); reclamação da SAÍDA é POSITIVO para ele ("por que tiraram \
o Z?" → Z POSITIVO). Espelho para quem ficou de fora: comemorar a ausência \
de X ("pelo menos não escalou X") é NEGATIVO para X; reclamar que X ficou \
no banco é POSITIVO. Exemplo real congelado (comment_id 2097843312166068367): \
"NUNCA MAIS COLOCA A PORRA DO LYANCO NO LUGAR DO VITÃO" → Lyanco (que \
ENTROU) NEGATIVO; Vitão (que SAIU) POSITIVO.
6. A ordem das classes é fixa e congelada dentro desta versão do prompt — \
mantenha-a.
7. Devolva APENAS o objeto JSON do esquema: label (positivo | neutro | \
negativo — ordem fixa acima), confidence (0 a 1) e justificativa — UMA \
frase curta que resolve ironia/gíria pelo significado PRETENDIDO, nunca \
cópia do comentário.
"""

# Candidato v5 (2026-11-03, reabertura D-35 — cegueira de cargo documentada no
# adendo de docs/evidence/fase3-gate-kappa.md: o anotador tratava o técnico
# Eduardo Dominguez "Barba" como JOGADOR em 165 menções de treino+piloto).
# CANDIDATO, NÃO congelado: só vira o anotador corrente quando o
# annotator.yaml bumpa prompt_version para v5 E o gate κ do dono aprovar
# (mesmo protocolo RIGOR-05; o comparador roda v4 e v5 sobre a MESMA amostra
# auditada pelo dono — uma única anotação humana serve às duas versões).
# A v4 segue BYTE-IDÊNTICA ao congelado: build_mention_prompt(version="v4")
# ignora cargo e devolve instructions/state exatamente como antes.
INSTRUCTIONS_TEMPLATE_V5 = """\
Você é um anotador de sentimento de torcedor para um estudo acadêmico de \
futebol brasileiro (ABSA, canon SemEval-2014 Task 4). Tarefa: julgar UMA \
menção a UM alvo (jogador ou técnico) em um comentário e classificar o \
sentimento do torcedor sobre AQUELE alvo.

Regras:
1. A unidade de julgamento é a MENÇÃO (o trecho do alvo marcado entre «» \
no comentário), nunca o comentário inteiro, o time ou outros citados. Em \
comentário misto, cada menção recebe sua classe de forma INDEPENDENTE — o \
sentimento de uma não contamina a outra. Exemplo-âncora: "Outra partidaça do \
Vitão, Cisse e Passini. Alexander tem bola demais. Dudu é peso morto." → \
Vitão positivo, Cisse positivo, Dudu negativo.
2. As 3 classes, nesta ordem fixa:
   - positivo: elogio, defesa ou satisfação com o alvo.
   - neutro: registro factual sem juízo do torcedor — comunicado, lesão, \
escalação, substituição, citação de terceiros, narrativa factual do jogo. \
NÃO force polaridade quando o torcedor apenas relata fatos: neutro é classe \
legítima e comum nas diretrizes, não rejeição.
   - negativo: crítica, ironia ou frustração com o alvo.
3. Ironia/deboche: rotule o significado PRETENDIDO, NUNCA o literal (exemplos \
REAIS do corpus):
   - Riso de zombaria: "Fico com pena do Vitão. Lyanco?kkkkkkkk🤡🤡" → kkk + \
palhaço zombam DO Lyanco → NEGATIVO (o riso aqui não é gracejo).
   - Elogio negado (dupla negação): "ele não é craque" → NEGATIVO.
   - Agradecimento/elogio sarcástico pós-jogo ruim: "Obrigado X, Y e Z." \
escrito após derrota ou atuação ruim é DEBOCHE com os citados → NEGATIVO \
para eles (o "obrigado" literal não é gratidão — é ironia cobrando os \
culpados).
4. Gírias: "bagre" = desempenho ruim → NEGATIVO; "craque" = muito acima da \
média → POSITIVO. Citação de terceiro sem juízo próprio → NEUTRO.
5. Substituição/escalação (regra D-38): reclamação da ENTRADA do jogador é \
NEGATIVO para ele ("nunca mais coloca o X no lugar do Y" → X NEGATIVO, \
Y POSITIVO); reclamação da SAÍDA é POSITIVO para ele ("por que tiraram \
o Z?" → Z POSITIVO). Espelho para quem ficou de fora: comemorar a ausência \
de X ("pelo menos não escalou X") é NEGATIVO para X; reclamar que X ficou \
no banco é POSITIVO. Exemplo real congelado (comment_id 209784331216606367): \
"NUNCA MAIS COLOCA A PORRA DO LYANCO NO LUGAR DO VITÃO" → Lyanco (que \
ENTROU) NEGATIVO; Vitão (que SAIU) POSITIVO.
6. Cargo do alvo (role-aware): o state informa o CARGO do alvo em julgamento \
(JOGADOR ou TÉCNICO — nunca assuma jogador). O cargo NUNCA troca o alvo nem \
decide a classe sozinho; os critérios de sentimento são os MESMOS. \
Especificamente quando o alvo é o TÉCNICO: crítica às escolhas dele \
(escalação, substituição, tática; apelidos depreciativos como "pardal") é \
NEGATIVO para ele; elogio/defesa ("acerta", "gênio", "eu te amo") é \
POSITIVO; relato factual (contrato, coletiva) é NEUTRO. E não inverta o \
alvo: se o comentário critica um JOGADOR escalado pelo técnico, o jogador \
cai na regra 5 — o técnico só é julgado na menção dele.
7. A ordem das classes é fixa e congelada dentro desta versão do prompt — \
mantenha-a.
8. Devolva APENAS o objeto JSON do esquema: label (positivo | neutro | \
negativo — ordem fixa acima), confidence (0 a 1) e justificativa — UMA \
frase curta que resolve ironia/gíria pelo significado PRETENDIDO, nunca \
cópia do comentário.
"""

# Versões publicadas do template — a v4 é o congelado corrente (annotator.yaml
# prompt_version=v4); a v5 é o candidato role-aware aguardando o gate do dono.
# Valores são NOMES de atributo do módulo, resolvidos em instructions_for no
# call-time: monkeypatch de INSTRUCTIONS_TEMPLATE (teste (g)) tem que ser visto.
TEMPLATES = {"v4": "INSTRUCTIONS_TEMPLATE", "v5": "INSTRUCTIONS_TEMPLATE_V5"}

# Rótulos HISTÓRICOS do annotator.yaml (v1–v3, era 03-01→03-04): até a v5 o
# builder devolvia SEMPRE o template corrente — não havia templates por versão;
# o label existia só como identidade da tupla de cache. Mapear esses rótulos ao
# congelado preserva o comportamento byte-idêntico que tuplas antigas (testes e
# caches de piloto) sempre observaram. Versão FORA de TEMPLATES ∪ LEGACY é erro.
LEGACY_VERSIONS = frozenset({"v1", "v2", "v3"})


def instructions_for(version: str = "v4") -> str:
    """Template de instructions da versão pedida.

    v4 = congelado corrente; v5 = candidato role-aware; v1–v3 = rótulos
    históricos → congelado (comportamento do builder da época, ver
    LEGACY_VERSIONS). Versão fora de TEMPLATES ∪ LEGACY_VERSIONS é ERRO de
    configuração — nunca fallback silencioso (mesma disciplina do
    build_x_run_input com mecanismo desconhecido).
    """
    if version in LEGACY_VERSIONS:
        return INSTRUCTIONS_TEMPLATE
    try:
        nome = TEMPLATES[version]
    except KeyError:
        raise ValueError(
            f"prompt_version desconhecida: '{version}' — publicadas: "
            f"{', '.join(sorted(TEMPLATES))}; históricas: "
            f"{', '.join(sorted(LEGACY_VERSIONS))}"
        ) from None
    return globals()[nome]


def instructions_hash(version: str = "v4") -> str:
    """SHA-256 hex do template da versão pedida (molde stable_digest).

    Estável entre chamadas enquanto o template não mudar; muda se o template
    mudar — o relatório do piloto (03-04) grava este hash, então editar o
    template da versão SEM bump correspondente fica detectável. Nenhuma
    criptografia caseira — stdlib sha256 (precedente config.py).
    """
    return hashlib.sha256(instructions_for(version).encode("utf-8")).hexdigest()


def truncate_preserving_span(
    texto: str, spans: list, cap: int = COMMENT_MAX_CHARS
) -> tuple[str, list, bool]:
    """Cap de caracteres que PRESERVA os spans íntegros (AI-SPEC §4b).

    Devolve `(texto_truncado, spans_ajustados, truncado)`. O trecho julgado
    NUNCA é cortado: a janela mantém todos os spans e o máximo de contexto
    simétrico que couber no cap. Spans ficam vazios/inválidos → devolve o
    texto cortado no cap puro (sem span a preservar).
    """
    if len(texto) <= cap:
        return texto, _spans_normais(spans), False
    validos = _spans_normais(spans)
    if not validos:
        return texto[:cap], [], True
    lo = min(s[0] for s in validos)
    hi = max(s[1] for s in validos)
    margem = cap - (hi - lo)
    if margem <= 0:
        # cap menor que o próprio span: devolve SÓ o span (nunca corta o trecho
        # julgado — AI-SPEC §4b).
        janela = texto[lo:hi]
        offset = lo
    else:
        left = max(0, lo - margem // 2)
        right = min(len(texto), left + cap)
        # garante que right cobre o fim dos spans
        if right < hi:
            right = hi
            left = max(0, right - cap)
        janela = texto[left:right]
        offset = left
    ajustados = [(s[0] - offset, s[1] - offset) for s in validos]
    return janela, ajustados, True


def _spans_normais(spans_raw) -> list[tuple[int, int]]:
    """spans → lista de tuplas (start, end), tolerante ao round-trip do Parquet.

    O pandas 3 devolve a coluna `spans` como numpy array (que NÃO aceita
    truthiness direto — `array or []` levanta ValueError) e None como NaN
    (Pitfall 10). Normalização defensiva: None/NaN → [], itens não-numéricos
    → [] (nunca crashar na montagem do prompt por ruído do round-trip).
    """
    if spans_raw is None:
        return []
    if isinstance(spans_raw, float):
        return []  # NaN do round-trip Parquet → dict
    try:
        return [(int(s[0]), int(s[1])) for s in spans_raw]
    except (TypeError, ValueError, KeyError):
        return []


def build_mention_prompt(
    row, prompt_version: str = "v4", cargo: str | None = None
) -> tuple[str, str]:
    """Row de menção (13 colunas de MENTION_COLUMNS) → (instructions, state).

    - instructions: template da `prompt_version` (v4 = congelado corrente;
      v5 = candidato role-aware, aguardando gate do dono — ver docstring do
      módulo e comentário de INSTRUCTIONS_TEMPLATE_V5).
    - state: o COMENTÁRIO com TODOS os spans do alvo marcados «assim» (spans e
      matched_aliases são 1:1 por construção do extrator), o slug em julgamento
      e — para menções `ambiguous` — a nota de que o julgamento é pelo
      contexto, como o anotador humano faria (D-20/D-26).
    - `cargo` (position do perfil em aliases.yaml: "tecnico", "jogador", ...)
      entra no state APENAS na v5 — a v4 o IGNORA para permanecer
      BYTE-IDÊNTICA ao congelado (honestidade de cache D-24: a tupla v4 não
      pode mudar de comportamento sem bump).
    - Comentário acima de COMMENT_MAX_CHARS é truncado com spans íntegros e
      ganha nota de truncation no state (a flag `truncado` para o ledger do
      runner vem de `truncate_preserving_span`).
    """
    instructions = instructions_for(prompt_version)
    texto = str(row.get("text_original") or "")
    spans = _spans_normais(row.get("spans"))
    texto, spans, truncado = truncate_preserving_span(texto, spans)
    # Marca do ÚLTIMO span para o primeiro: offsets permanecem válidos.
    marcado = texto
    for start, end in sorted(spans, reverse=True):
        marcado = marcado[:start] + "«" + marcado[start:end] + "»" + marcado[end:]
    linhas = [
        f"Jogador em julgamento: {row.get('player_slug')}",
        "Comentário (a menção do jogador em julgamento está marcada entre «»):",
        marcado,
    ]
    if truncado:
        linhas.append(
            "Nota: o comentário excedeu o limite de caracteres e foi truncado — "
            "o trecho julgado (a menção entre «») está íntegro."
        )
    if prompt_version == "v5":
        # v5 fala de ALVO (pode ser técnico); a v4 mantém o texto congelado
        # byte a byte — honestidade de cache D-24.
        linhas[0] = f"Alvo em julgamento: {row.get('player_slug')}"
        linhas[1] = (
            "Comentário (a menção do alvo em julgamento está marcada entre «»):"
        )
        if cargo:
            rotulo_cargo = "TÉCNICO (não é jogador)" if cargo == "tecnico" else "JOGADOR"
            linhas.insert(2, f"Cargo do alvo em julgamento: {rotulo_cargo}")
    if row.get("ambiguous"):
        linhas.append(
            "Nota: esta menção é ambígua — julgue pelo contexto do comentário, "
            "como um anotador humano faria (flag D-20 alerta, não decide)."
        )
    state = "\n".join(linhas)
    return instructions, state
