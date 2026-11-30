"""Dicionário do elenco: modelos pydantic + loaders validados (PIPE-01, D-20/D-21/D-22/D-23).

Fonte ÚNICA de apelidos e handles do projeto: `configs/aliases.yaml` valida com
pydantic ANTES de qualquer uso — mesmo contrato de `load_matches()`
(COLETA-04, config.py:183-199): `yaml.safe_load` UTF-8 → checagem estrutural
nomeando a chave ausente → `model_validate`. Erro de schema propaga
`pydantic.ValidationError` nomeando o campo; YAML quebrado levanta `ValueError`.

D-23 (governança): o arquivo nasce RASCUNHO proposto pela frequência do corpus
e SÓ congela com passagem pelo usuário (gate D-23) — a frequência NÃO resolve
sozinha ("vitão", 81 ocorrências, só o usuário mapeia; "Deyvinho" tem 0
ocorrências e vem de cabeça).

Proibição pinada (frontmatter do plano): um apelido mapeia para NO MÁXIMO UM
perfil — sobreposição entre jogadores (ou entre jogador e bloco nao_pontuavel)
é ERRO DE CONFIGURAÇÃO nomeando o apelido e os dois slugs, nunca um aviso em
runtime de extração.
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

from pathlib import Path  # noqa: E402  (após o setdefault de PYTHONUTF8)
from typing import Literal  # noqa: E402

import yaml  # noqa: E402
from pydantic import BaseModel, Field, field_validator, model_validator  # noqa: E402

from termometro.config import get_paths  # noqa: E402
from termometro.extract.matching import fold  # noqa: E402


def _alias_key(alias: str) -> str:
    """Chave de comparação de apelido: fold + whitespace normalizado.

    Mesma normalização do matcher e do lookup de menção — "Éverson" e
    "everson  " colidem como deveriam; "guilherme arana" com 2 espaços é a
    mesma chave com 1.
    """
    return " ".join(fold(str(alias)).split())


class PlayerAlias(BaseModel):
    """Um perfil do elenco pontuável (tem nota Sofascore) — D-20/D-21/D-22.

    `slug` é o identificador canônico (join de menções, agregação e score);
    `handles` alimenta a whitelist D-22 do sanitizador (gate D-23 preenche);
    `ambiguous=True` marca perfil cujo apelido colide com sentido alheio
    (Hulk filme-vs-jogador) ou nome próprio genérico (A6) — a resolução é da
    anotação (D-20), NUNCA do extrator.
    """

    slug: str
    name: str
    position: str | None = None
    aliases: list[str]
    handles: list[str] = Field(default_factory=list)  # D-22: vazio até o gate D-23
    ambiguous: bool = False


class NonScorableEntry(BaseModel):
    """Bloco nao_pontuavel (D-21): citado pela torcida, sem nota Sofascore.

    Menções a estas entradas são registradas com flag `nao_pontuavel=True` —
    contam no funil e dão contexto ao relatório, não viram score.
    """

    slug: str
    aliases: list[str]
    # D-23 (freeze 2026-09-17): "ex-jogador" entrou com a decisão do dono —
    # Hulk/Deyverson/Arana saíram do clube (elenco oficial 2026) e as menções a
    # eles continuam registradas, mas não pontuam. Literal FECHADO: kind novo
    # só entra com decisão registrada, nunca por conveniência de config.
    kind: Literal["tecnico", "arbitragem", "idolo", "rival", "ex-jogador", "outro"]


class AliasesFile(BaseModel):
    """Raiz do aliases.yaml: elenco pontuável + bloco nao_pontuavel (D-21)."""

    players: list[PlayerAlias]
    nao_pontuavel: list[NonScorableEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _no_alias_overlap(self) -> "AliasesFile":
        """Um apelido foldado mapeia para NO MÁXIMO 1 perfil — em TODO o arquivo.

        Sobreposição entre 2 jogadores (ou jogador × nao_pontuavel) é erro de
        configuração nomeando o apelido e os dois slugs — NUNCA um aviso em
        runtime (o dicionário silenciosamente ambíguo misatribuiria menções).
        """
        vistos: dict[str, str] = {}
        for perfil in list(self.players) + list(self.nao_pontuavel):
            for apelido in perfil.aliases:
                chave = _alias_key(apelido)
                dono = vistos.get(chave)
                if dono is not None and dono != perfil.slug:
                    raise ValueError(
                        f"aliases.yaml inválido: apelido '{apelido}' mapeia para 2 "
                        f"perfis ('{dono}' e '{perfil.slug}') — um apelido mapeia "
                        "para NO MÁXIMO um perfil (campo players[].aliases ou "
                        "nao_pontuavel[].aliases; erro de configuração)"
                    )
                vistos[chave] = perfil.slug
        return self

    @field_validator("players")
    @classmethod
    def _slug_unico_entre_jogadores(cls, v: list[PlayerAlias]) -> list[PlayerAlias]:
        """`slug` é o join key de menções/scores — duplicado corrompe a agregação."""
        slugs: set[str] = set()
        for perfil in v:
            if perfil.slug in slugs:
                raise ValueError(
                    f"aliases.yaml inválido: slug '{perfil.slug}' repetido no bloco "
                    "players — o slug é o join key de menção e score (campo "
                    "players[].slug)"
                )
            slugs.add(perfil.slug)
        return v


def build_alias_index(aliases: AliasesFile) -> dict[str, dict]:
    """Índice fold(alias) → {slug, ambiguous, nao_pontuavel} para o extrator.

    Inclui o bloco nao_pontuavel (D-21) — as duas populações saem do MESMO
    dicionário; quem distingue a menção é a flag, não uma segunda fonte.
    """
    indice: dict[str, dict] = {}
    for perfil in aliases.players:
        for apelido in perfil.aliases:
            indice[_alias_key(apelido)] = {
                "slug": perfil.slug,
                "ambiguous": perfil.ambiguous,
                "nao_pontuavel": False,
            }
    for entrada in aliases.nao_pontuavel:
        for apelido in entrada.aliases:
            indice[_alias_key(apelido)] = {
                "slug": entrada.slug,
                "ambiguous": False,
                "nao_pontuavel": True,
            }
    return indice


def _load_yaml_config(path: Path | str | None, nome: str, chaves: tuple[str, ...]):
    """Contrato load_matches replicado: safe_load UTF-8 → checagem estrutural.

    `chaves` são obrigatórias no nível raiz — ausência levanta ValueError
    nomeando a chave (erro de configuração legível, não KeyError cru).
    """
    p = Path(path) if path is not None else get_paths().configs / f"{nome}.yaml"
    text = Path(p).read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:  # pragma: no cover — YAML quebrado é erro de edição
        raise ValueError(f"{nome}.yaml inválido (erro de sintaxe YAML): {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{nome}.yaml inválido: raiz deve ser um mapeamento YAML")
    ausentes = [chave for chave in chaves if chave not in data]
    if ausentes:
        raise ValueError(
            f"{nome}.yaml inválido: chave(s) obrigatória(s) {ausentes} ausente(s)"
        )
    return data


def load_aliases(path: Path | str | None = None) -> AliasesFile:
    """Lê e valida o aliases.yaml com pydantic — antes de qualquer uso (PIPE-01/D-23).

    Replicação exata do contrato de `load_matches` (config.py:183-199).
    Default: `get_paths().configs / "aliases.yaml"`.
    """
    data = _load_yaml_config(path, "aliases", ("players",))
    return AliasesFile.model_validate(data)


class SpamPattern(BaseModel):
    """Um padrão promocional do filtro D-17 — regex nomeado e auditável."""

    name: str
    regex: str


class SpamConfig(BaseModel):
    """Raiz do spam.yaml (D-17): padrões + allowlist de campanha orgânica.

    Salvaguarda pinada do usuário: hashtag de campanha da torcida NUNCA é
    sinal de spam — padrões miram FORMATO promocional; a allowlist protege
    campanha orgânica do momento.
    """

    patterns: list[SpamPattern]
    allowlist: list[str] = Field(default_factory=list)


def load_spam_config(path: Path | str | None = None) -> SpamConfig:
    """Lê e valida o spam.yaml (D-17) — mesmo contrato de load_aliases.

    Exige as chaves raiz "patterns" e "allowlist" (contrato do plano; o filtro
    em si entra no plano 02-02 — aqui o config já nasce validável).
    """
    data = _load_yaml_config(path, "spam", ("patterns", "allowlist"))
    return SpamConfig.model_validate(data)


class SlangLexicon(BaseModel):
    """Raiz do slang.yaml (D-15): gíria → significado, DOCUMENTO DE APOIO.

    NUNCA aplicado como transformação de texto (D-15: substituição léxica
    injetaria interpretação antes da anotação) — alimenta as diretrizes de
    anotação (D-26) e a tabela de casos difíceis do relatório (D-26/02-04).
    """

    slang: dict[str, str]


def load_slang_lexicon(path: Path | str | None = None) -> SlangLexicon:
    """Lê e valida o slang.yaml (D-15) — exige a chave raiz "slang".

    O dicionário é gíria → significado; consumo é leitura pura (documento de
    apoio), jamais reescrita de `text_norm`.
    """
    data = _load_yaml_config(path, "slang", ("slang",))
    return SlangLexicon.model_validate(data)
