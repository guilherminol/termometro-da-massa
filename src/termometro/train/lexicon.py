"""Degrau 1 do ladder — léxico pt-BR escolhido no gate D-44 (04-03, RIGOR-07).

Decisão D-44 (registrada verbatim em
docs/evidence/fase4-gate-d44-ladder.md §5, 2026-11-04): degrau 1 =
**OpLexicon v3.x** (PUCRS); degrau 2 = cardiffnlp/twitter-xlm-roberta-
base-sentiment (roda no Colab, 04-04 — fora deste módulo). A regra de
cálculo abaixo é a §4 do pacote, APROVADA COMO ESCRITA pelo dono — ajustá-la
para "melhorar o número" é tampering (T-04C-03).

Regra §4 (aprovada):
1. Janela do span: offsets `spans` do gold sobre `text_original` LOWER —
   sem stemming, sem remoção de acento/emoji (match na superfície).
2. Score = Σ polaridade dos termos do lexicon VENDORADO presentes na
   janela — match com fronteiras de palavra (substring NÃO conta; termo
   presente conta UMA vez por janela, independente de repetição).
3. Negação simples {"não", "nao", "nunca", "nem", "ninguém"} presente na
   janela INVERTE o sinal do score daquela janela (negação composta/
   aninhada NÃO é tratada — limitação declarada no pacote). Com múltiplos
   spans, a inversa é POR JANELA e o total soma as janelas.
4. score > 0 → positivo; score < 0 → negativo; else (0, incl. janela sem
   nenhum termo) → neutro. Empate/tie → neutro — a taxa alta de neutro é
   número honesto do piso do ladder, nunca bug a "corrigir".
5. `configs/slang.yaml` NÃO entra (D-15: documento de apoio sem
   polaridade); NENHUM termo artesanal além do arquivo vendorado.

Formato REAL observado no depósito do vendor (OpLexicon v3.0 —
`oplexicon-v3.txt`, registrado no PROVENANCE.yaml): CSV por VÍRGULA, 4
campos por linha — `termo,classificação,polaridade,origem` (ex.:
`zunir,vb,1,A`; sem linha de cabeçalho). O parse é pela DIREITA (o termo
pode, em princípio, conter vírgula — 0 casos medidos no depósito):
origem = último campo, polaridade = penúltimo, classificação =
antepenúltimo, termo = tudo antes. polaridade ∈ {-1, 0, 1}; origem ∈
{A, M} (A = atribuição automática, M = revisão manual — README oficial
versionado como `README-oplexicon-v3.txt`). Linhas vazias são ignoradas;
NÃO existe convenção de comentário na distribuição oficial — linhas
começando com `#` são termos HASHTAG (classe `htag`, 471 entradas no
depósito) e são parseadas como qualquer outra (tratá-las como comentário
engoliria 471 entradas oficiais em silêncio). Parse LOUD: linha malformada, polaridade
fora do domínio ou origem desconhecida levantam ValueError nomeando a
linha — parser que engole linha estranha é tampering silencioso
(T-04C-01). DUPLICATA CONFLITANTE EXISTE na distribuição oficial (26
termos medidos no depósito — contagem no PROVENANCE.yaml): a regra é
determinística e declarada — a entrada **M prefere A** (a revisão manual
dos linguistas Vanin/Hogetop é o sinal mais forte dentro do próprio
arquivo) e, com origem empatada (A×A ou M×M), vence a **ÚLTIMA ocorrência
no arquivo**; nunca silêncio nem escolha arbitrária. Encoding: utf-8
observado no depósito (sem BOM, sem CR), com fallback latin-1 (arquivos BR
legados). Se a distribuição oficial do arquivo vier em formato DIFERENTE
do documentado acima, o parser É AJUSTADO ao formato observado e este
docstring é atualizado — nunca um parser tolerante que adivinha (o formato
legado `;`-separado hipotetizado antes do depósito NÃO é aceito: linhas
com `;` e sem os 4 campos de vírgula falham alto).

Provenance: o arquivo vendorado mora em `configs/lexicon/` com o nome
registrado em `configs/lexicon/PROVENANCE.yaml` (fonte URL oficial PUCRS +
data + sha256 via stable_digest + licença confirmada na fonte + citação).
Rota citar-sem-redistribuir (§7.1 do pacote): sem licença exibida pela
fonte, o arquivo do lexicon fica FORA do git (.gitignore) e o PROVENANCE
versiona a trilha — o degrau segue auditável da fonte ao número.

Predição é determinística e OFFLINE: nenhuma chamada de rede neste módulo
(o download do arquivo é passo ÚNICO do vendor, com provenance). Este
módulo nunca importa client/openai/urllib/torch (D-43).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento) — mold ladder.py: UTF-8 no
# processo inteiro antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import re  # noqa: E402  (após o setdefault de PYTHONUTF8)
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from termometro.train.ladder import (  # noqa: E402
    ESCOPO_GOLD_COM_CLASSE,
    GOLD_SET_NAME,
    LABELS,
)

# Negação simples aprovada na §4 do pacote D-44 — match por palavra inteira
# na janela (o texto é apenas lower: acentos contam — "nao" e "não" são os
# DOIS grafos, torcida escreve sem acento).
NEGACOES = frozenset({"não", "nao", "nunca", "nem", "ninguém"})

# Tokens = sequências de caracteres de palavra unicode (letras acentuadas
# incluídas), sem `_` — a mesma noção de "fronteira de palavra" da §4.
_RE_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)

ARQUIVO_LEXICON_PADRAO = "oplexicon-v3.txt"
PROVENANCE_NAME = "PROVENANCE.yaml"
PREDICOES_NAME = "ladder-lexico.parquet"

# Polaridade válida do OpLexicon (§2 do pacote: termo → polarity ∈ {-1, 0, 1})
_POLARIDADES = {-1, 0, 1}

# Origem válida da distribuição oficial (README original versionado: campo
# classificação de polaridade = A automática ou M revisão manual dos linguistas)
_ORIGENS = frozenset({"A", "M"})


def _sans_nan(row: dict) -> dict:
    """Normaliza NaN → None numa row lida de Parquet (mold ladder.py:76-82 /
    silver.py:231-237 — pandas 3 devolve None como float('nan') no round-trip
    e NaN é truthy)."""
    return {
        k: (None if isinstance(v, float) and pd.isna(v) else v)
        for k, v in row.items()
    }


def carregar_lexicon(path=None, configs=None) -> dict:
    """Faz parse do lexicon vendorado (formato REAL do depósito, §4/docstring:
    CSV por vírgula `termo,classificação,polaridade,origem` — parse pela
    DIREITA) e devolve {termo: polaridade ∈ {-1,0,1}}.

    `path=None` resolve o arquivo via PROVENANCE.yaml (`configs/lexicon/
    PROVENANCE.yaml` → chave `arquivo` — fonte ÚNICA do nome vendorado),
    com fallback para `oplexicon-v3.txt` quando o PROVENANCE ainda não
    existe. Arquivo ausente → FileNotFoundError nomeando o vendor D-44 (o
    degrau NUNCA roda sem o arquivo vendorado com provenance — proibição do
    plano; lexicon caseiro/slang.yaml não existe neste módulo).

    Loud por linha: número da linha no erro de parse/polaridade/origem —
    arquivo adulterado/corrompido falha alto (T-04C-01). Duplicata com a
    MESMA polaridade é tolerada; duplicata CONFLITANTE (existe na
    distribuição oficial — 26 termos) resolve pela regra determinística
    declarada no docstring do módulo: M prefere A, empate de origem →
    última ocorrência no arquivo.
    """
    if path is None:
        base = Path(configs) if configs is not None else Path("configs")
        dir_lex = base / "lexicon"
        prov_path = dir_lex / PROVENANCE_NAME
        nome = ARQUIVO_LEXICON_PADRAO
        if prov_path.exists():
            prov = yaml.safe_load(prov_path.read_text(encoding="utf-8")) or {}
            informado = str(prov.get("arquivo", "")).strip()
            if informado:
                nome = informado
        path = dir_lex / nome
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"lexicon vendorado não encontrado: {path} — o degrau 1 do "
            "ladder (D-44: OpLexicon v3.x) só roda sobre o ARQUIVO OFICIAL "
            "vendorado em configs/lexicon/ com PROVENANCE.yaml (fonte URL + "
            "data + sha256 + licença + citação); lexicon caseiro/slang.yaml "
            "é proibido (T-04C-03/D-15)"
        )
    bruto = path.read_bytes()
    try:
        texto = bruto.decode("utf-8")
        encoding = "utf-8"
    except UnicodeDecodeError:
        texto = bruto.decode("latin-1")
        encoding = "latin-1"
    lexicon: dict[str, int] = {}
    origem_vencedora: dict[str, str] = {}
    for n_linha, linha in enumerate(texto.splitlines(), start=1):
        linha = linha.strip()
        if not linha:
            continue  # linha vazia não é entrada; `#...` É entrada (hashtag/htag)
        campos = linha.split(",")
        if len(campos) < 4:
            raise ValueError(
                f"{path.name}:{n_linha}: linha fora do formato REAL "
                f"documentado (`termo,classificação,polaridade,origem` — "
                f"encoding {encoding}): {linha[:80]!r} — se a distribuição "
                "oficial vier em outro formato, o parser É AJUSTADO ao "
                "formato observado (docstring), nunca tolerado em silêncio"
            )
        termo = ",".join(campos[:-3]).strip().lower()
        origem = campos[-1].strip()
        if origem not in _ORIGENS:
            raise ValueError(
                f"{path.name}:{n_linha}: origem fora do domínio "
                f"{{'A', 'M'}} ({origem!r}) na linha: {linha[:80]!r} — "
                "campo classificação de polaridade da distribuição oficial "
                "(README original versionado)"
            )
        bruto_pol = campos[-2].strip()
        try:
            polaridade = int(bruto_pol)
        except ValueError as e:
            raise ValueError(
                f"{path.name}:{n_linha}: polaridade não inteira "
                f"({bruto_pol!r}) na linha: {linha[:80]!r}"
            ) from e
        if polaridade not in _POLARIDADES:
            raise ValueError(
                f"{path.name}:{n_linha}: polaridade fora do domínio "
                f"{{-1, 0, 1}} ({polaridade}) na linha: {linha[:80]!r}"
            )
        if not termo:
            raise ValueError(
                f"{path.name}:{n_linha}: termo vazio na linha: "
                f"{linha[:80]!r}"
            )
        anterior = lexicon.get(termo)
        if anterior is None:
            lexicon[termo] = polaridade
            origem_vencedora[termo] = origem
        elif anterior == polaridade:
            pass  # duplicata com a MESMA polaridade — presença dupla é ruído do arquivo, não conflito
        else:
            # Conflito REAL de polaridade (existe na distribuição oficial —
            # 26 termos medidos no depósito, PROVENANCE.yaml
            # `duplicatas_conflitantes`): regra determinística declarada —
            # M prefere A (revisão manual dos linguistas); origem empatada
            # → ÚLTIMA ocorrência no arquivo vence (a iteração é em ordem).
            if origem == "M" or origem_vencedora[termo] != "M":
                lexicon[termo] = polaridade
                origem_vencedora[termo] = origem
            # caso restante: vencedora atual é M e a nova é A → mantém o M
    if not lexicon:
        raise ValueError(
            f"{path.name}: nenhuma entrada parseada — arquivo vazio ou em "
            "formato não reconhecido; vendor D-44 exige o arquivo oficial "
            "com entradas"
        )
    return lexicon


def _tokens(janela: str) -> frozenset:
    """Tokens da janela em minúsculas (a janela JÁ chega lower — §4)."""
    return frozenset(_RE_TOKEN.findall(janela))


def _normalizar_spans(spans, mention_id: str) -> list[tuple[int, int]]:
    """Normaliza a coluna `spans` do gold (ndarray/lista de pares [ini, fim])
    em lista de tuplas ints — LOUD: menção sem janela ou offsets fora do
    texto é erro nomeado, nunca neutro por acidente (o degrau léxico é POR
    MENÇÃO, D-24/D-25)."""
    if spans is None:
        raise ValueError(
            f"degrau lexico: menção {mention_id} sem spans — o degrau é POR "
            "MENÇÃO (janela do span sobre text_original, §4 do pacote "
            "D-44); linha sem janela não pode pontuar nem ficar de fora "
            "silenciosamente"
        )
    pares: list[tuple[int, int]] = []
    for par in spans:
        try:
            ini, fim = int(par[0]), int(par[1])
        except (TypeError, ValueError, IndexError) as e:
            raise ValueError(
                f"degrau lexico: menção {mention_id} com span malformado "
                f"({par!r}) — offsets [ini, fim] esperados"
            ) from e
        pares.append((ini, fim))
    if not pares:
        raise ValueError(
            f"degrau lexico: menção {mention_id} com spans vazio — janela do "
            "span é o insumo da regra §4"
        )
    return pares


def score_span(texto, spans, lexicon: dict) -> str:
    """Regra §4 aprovada no pacote D-44 (docstring do módulo tem o texto
    integral): janela(s) do span sobre `texto` LOWER, Σ polaridade dos
    termos do lexicon presentes por fronteiras de palavra (presença conta
    UMA vez por janela), negação simples na janela INVERTE o sinal dela,
    total somado entre spans; > 0 → positivo, < 0 → negativo, else → neutro.

    Termos multi-palavra do lexicon (ex.: expressões com espaço) são
    matchados com fronteiras de palavra por regex sobre a janela (raro no
    OpLexicon; caminho existente para o formato real). Offsets fora do texto
    levantam ValueError — nunca silêncio (T-04C-01).
    """
    texto_l = str(texto).lower()
    pares = _normalizar_spans(spans, mention_id="<score_span direto>")
    multi = {t: p for t, p in lexicon.items() if " " in t}
    total = 0
    for ini, fim in pares:
        if not (0 <= ini <= fim <= len(texto_l)):
            raise ValueError(
                f"score_span: offsets [{ini}, {fim}] fora do texto "
                f"(len={len(texto_l)}) — janela inválida é erro, não neutro "
                "por acidente"
            )
        janela = texto_l[ini:fim]
        toks = _tokens(janela)
        score = sum(pol for termo, pol in lexicon.items() if termo in toks)
        for termo, pol in multi.items():
            padrao = re.compile(
                rf"(?<!\w){re.escape(termo.lower())}(?!\w)"
            )
            if padrao.search(janela):
                score += pol
        if toks & NEGACOES:
            score = -score
        total += score
    if total > 0:
        return "positivo"
    if total < 0:
        return "negativo"
    return "neutro"


def _caminho_parquet(paths) -> Path:
    return Path(paths.data_predictions) / PREDICOES_NAME


def _gravar_predicoes(pares: list[tuple[str, str]], destino: Path) -> Path:
    """Gravação ATÔMICA do parquet de predições (mold silver._gravar_cache:
    tmp .part + os.replace com retry curto de PermissionError — crash nunca
    deixa parquet parcial no destino; Windows lock de milissegundos não
    derruba o run)."""
    df = pd.DataFrame(pares, columns=["mention_id", "pred"])
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.parent / (destino.name + ".part")
    df.to_parquet(tmp)
    for attempt in range(1, 6):
        try:
            os.replace(tmp, destino)
            return destino
        except PermissionError:
            if attempt == 5:
                raise  # falha definitiva: .part fica para inspeção
            time.sleep(min(0.2 * 2 ** (attempt - 1), 1.6))
    return destino


def build_lexicon_predictions(
    paths, escopo_esperado: int = ESCOPO_GOLD_COM_CLASSE, lexicon_path=None
) -> dict:
    """Degrau 1 do ladder sobre o GOLD congelado (D-27/D-37): as MESMAS 687
    menções COM classe do degrau LLM (schema único — 04-01), score §4 por
    linha, parquet `data/predictions/ladder-lexico.parquet` com colunas
    (mention_id, pred) — consumido por `termometro-ladder --degrau todos`
    (04-05) com o MESMO join por mention_id.

    Identidade AFIRMADA antes de gravar (mold predicoes_llm_zeroshot —
    relatório/parquet que não fecha não é gravado, T-02C-01/T-03D-03):
    mention_id sem duplicata no gold; n com classe == `escopo_esperado`
    (default 687 — pin do gold congelado; o parâmetro existe para o mundo
    sintético dos testes).

    Devolve dict resumo: contagens por pred (`distribuicao_pred` — a taxa
    ALTA de neutro num léxico puro é número honesto do piso, §4), metadados
    do vendor (arquivo/fonte/n_termos), o caminho do parquet e os vetores
    alinhados (`y_true`/`y_pred`/`flags_dificil`/`n_dificil_gold`) para o
    `relatorio_degrau` do CLI — nenhum texto cru/author_hash sai daqui para
    o disco (T-04A-04: o parquet carrega APENAS mention_id + pred).
    """
    gold_path = Path(paths.data_gold) / GOLD_SET_NAME
    if not gold_path.exists():
        raise FileNotFoundError(
            f"gold set não encontrado: {gold_path} — o degrau léxico avalia "
            "o gold congelado (D-27/D-37); nada a re-gerar para avaliar"
        )
    lexicon = carregar_lexicon(carregar_lexicon_origem(lexicon_path, paths))
    gold = pd.read_parquet(gold_path)
    com_classe = gold[gold["label"].isin(LABELS)]
    if com_classe["mention_id"].duplicated().any():
        duplicados = sorted(
            com_classe.loc[com_classe["mention_id"].duplicated(), "mention_id"]
            .astype(str)
            .unique()
        )
        raise ValueError(
            f"degrau lexico: mention_id duplicado no gold com classe "
            f"({duplicados[:5]}…) — 1 linha por menção (D-24); parquet "
            "desalinhado não é gravado (T-03D-03)"
        )
    if len(com_classe) != escopo_esperado:
        raise ValueError(
            f"degrau lexico: escopo do gold com classe mudou — "
            f"{len(com_classe)} != {escopo_esperado} (ESCOPO_GOLD_COM_CLASSE "
            "— gold congelado D-27/D-37; divergência é EMENDA registrada, "
            "nunca silêncio)"
        )
    com_classe = com_classe.sort_values("mention_id", kind="stable")
    y_true: list[str] = []
    y_pred: list[str] = []
    for rec in (_sans_nan(r) for r in com_classe.to_dict("records")):
        mention_id = str(rec["mention_id"])
        pares = _normalizar_spans(rec.get("spans"), mention_id)
        y_true.append(str(rec["label"]))
        y_pred.append(score_span(rec.get("text_original", ""), pares, lexicon))
    fora = {
        p: sum(1 for v in y_pred if v == p) for p in set(y_pred) - set(LABELS)
    }
    distribuicao = {c: y_pred.count(c) for c in LABELS}
    distribuicao.update(fora)
    destino = _gravar_predicoes(
        list(zip(com_classe["mention_id"].astype(str), y_pred)),
        _caminho_parquet(paths),
    )
    flags = (
        com_classe["dificil"].fillna(False).astype(bool).tolist()
        if "dificil" in com_classe.columns
        else [False] * len(y_true)
    )
    n_dificil_gold = (
        int(gold["dificil"].fillna(False).astype(bool).sum())
        if "dificil" in gold.columns
        else None
    )
    try:
        parquet_rel = destino.relative_to(Path(paths.root)).as_posix()
    except ValueError:  # pragma: no cover — paths fora do root (testes)
        parquet_rel = str(destino)
    return {
        "degrau": "lexico",
        "arquivo_lexicon": carregar_lexicon_origem(lexicon_path, paths).name,
        "n_termos_lexicon": len(lexicon),
        "n_pares": len(y_true),
        "distribuicao_pred": distribuicao,
        "parquet": parquet_rel,
        "y_true": y_true,
        "y_pred": y_pred,
        "flags_dificil": flags,
        "n_dificil_gold": n_dificil_gold,
    }


def carregar_lexicon_origem(lexicon_path, paths) -> Path:
    """Caminho REAL do arquivo vendorado — mesma resolução de
    `carregar_lexicon(path=None)` (PROVENANCE.yaml → fallback padrão), para
    o resumo citar o arquivo certo sem re-ler o lexicon."""
    if lexicon_path is not None:
        return Path(lexicon_path)
    base = getattr(paths, "configs", None)
    if base is None:
        return Path(ARQUIVO_LEXICON_PADRAO)
    prov_path = Path(base) / "lexicon" / PROVENANCE_NAME
    if prov_path.exists():
        prov = yaml.safe_load(prov_path.read_text(encoding="utf-8")) or {}
        informado = str(prov.get("arquivo", "")).strip()
        if informado:
            return Path(base) / "lexicon" / informado
    return Path(base) / "lexicon" / ARQUIVO_LEXICON_PADRAO
