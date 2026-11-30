"""Config central: paths, modelos pydantic do registro de partidas e settings.

Contratos estabelecidos aqui (herdados por todas as fases seguintes):
- `load_matches()` valida `configs/matches.yaml` com pydantic ANTES de qualquer uso
  (COLETA-04) — erro claro nomeando o campo inválido.
- `Paths` é a fonte única de todos os caminhos de dados — nunca re-derivar.
- `Settings` lê o `.env` gitignored (APIFY_TOKEN, AUTHOR_HASH_SALT) e NUNCA é
  repr()'ado nem logado (T-01-01: vazamento do token = comprometimento da conta).
"""
import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import hashlib  # noqa: E402  (após o setdefault de PYTHONUTF8)
import re  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Literal  # noqa: E402

import yaml  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402
from pydantic_settings import BaseSettings, SettingsConfigDict  # noqa: E402

# --- validações de identidade -------------------------------------------------

# Slug minúsculo: também é mitigação de path traversal (T-01-06) — match_id
# vira componente de caminho em data/raw/<source>/<match_id>/<cache_key>/.
SLUG_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
# fixture_id no padrão namespace:id (ex.: "sofascore:12758391").
FIXTURE_ID_RE = re.compile(r"^[a-z][a-z0-9_-]*:[^\s]+$")

Source = Literal["x", "instagram"]
PostKind = Literal["escalacao", "pos_jogo"]


# --- modelos do registro de partidas (COLETA-04, Pattern 6) -------------------


class MatchPost(BaseModel):
    """Um post do clube fornecido pelo usuário (D-02) — unidade de cache/coleta."""

    url: str
    kind: PostKind


class MatchLimits(BaseModel):
    """Tetos de custo (D-06): max_items_total é por plataforma por partida."""

    max_items_total: int = Field(default=1000, ge=1)


class CollectionWindow(BaseModel):
    """Janela 24h pós-jogo: metadado de auditoria (D-05) — NUNCA filtro."""

    start: str
    end: str


class MatchRecord(BaseModel):
    """Uma partida fixada — o `match_id` é o join key carimbado em cada item."""

    match_id: str
    date: str
    opponent: str
    venue: Literal["casa", "fora"]
    result: Literal["V", "E", "D"]
    # Placar final opcional (pedido pelo usuário em 2026-09-14, ex.: "3x1") —
    # string livre para não travar formatos; ausente vira None.
    score: str | None = None
    competition: str
    # Emenda COLETA-04 (decisão do usuário, 2026-09-15): fixture_id é OPCIONAL —
    # null é aceito enquanto os IDs pendentes não chegam (4 partidas registradas
    # com null); rastreio em .planning/WINDOWS.md e preenchimento OBRIGATÓRIO
    # antes da Fase 6 (VALID-01 faz o join de notas externas por fixture_id).
    fixture_id: str | None = None
    kickoff_local: str
    collection_window: CollectionWindow
    posts: dict[Source, list[MatchPost]] = Field(
        default_factory=lambda: {"x": [], "instagram": []}
    )
    limits: MatchLimits = Field(default_factory=MatchLimits)
    collection: dict[str, list] = Field(default_factory=dict)

    @field_validator("match_id")
    @classmethod
    def _match_id_is_slug(cls, v: str) -> str:
        if not SLUG_RE.fullmatch(v):
            raise ValueError(
                f"match_id '{v}' viola o formato de slug ^[a-z0-9]+(-[a-z0-9]+)*$ "
                "(ex.: 2026-08-30-brasileirao-cruzeiro-fora); minúsculas, sem espaços — "
                "o match_id vira caminho de arquivo (mitigação T-01-06)"
            )
        return v

    @field_validator("fixture_id")
    @classmethod
    def _fixture_id_namespaced(cls, v: str | None) -> str | None:
        if v is None:
            # Emenda COLETA-04: null é aceito (ID pendente do usuário — rastro
            # em .planning/WINDOWS.md; preencher antes da Fase 6/VALID-01).
            return v
        if not FIXTURE_ID_RE.fullmatch(v):
            raise ValueError(
                f"fixture_id '{v}' deve seguir o padrão namespace:id "
                "(ex.: sofascore:12758391) — ou ser null (Emenda COLETA-04, "
                "ID pendente rastreado em .planning/WINDOWS.md)"
            )
        return v


class MatchesFile(BaseModel):
    """Raiz do matches.yaml."""

    matches: list[MatchRecord]


# --- settings (.env gitignored) ----------------------------------------------


class Settings(BaseSettings):
    """Segredos do projeto. NUNCA dar repr() ou log desta classe (T-01-01)."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    apify_token: str = ""
    author_hash_salt: str = ""
    # D-33 (Phase 3): rota única do LLM anotador silver — vive SOMENTE no .env
    # gitignored; o __repr__ redigido abaixo cobre o campo novo (nenhum log
    # ecoa o valor; build_client recusa chave vazia sem ecoar conteúdo).
    openrouter_api_key: str = ""

    def __repr__(self) -> str:  # pragma: no cover — defesa estrutural (T-01-01)
        return "Settings(***redacted***)"

    def __str__(self) -> str:  # pragma: no cover
        return self.__repr__()


_settings: Settings | None = None


def get_settings() -> Settings:
    """Settings singleton — lê o .env da raiz do repo (independe do cwd)."""
    global _settings
    if _settings is None:
        _settings = Settings(_env_file=get_paths().root / ".env")
    return _settings


# --- paths centrais -----------------------------------------------------------


@dataclass(frozen=True)
class Paths:
    """Fonte única dos caminhos de dados — injetável em testes (tmp_path)."""

    root: Path
    configs: Path
    data_raw: Path
    data_interim: Path
    data_processed: Path
    data_raw_sanitized: Path
    # Staged dir do gold set / cache silver (Phase 3) — mesma política de
    # data/raw: dados FORA do git (.gitkeep não-rastreado).
    data_gold: Path
    logs_cost: Path
    # Artefato versionado do modelo (04-04: pesos + tokenizer + config.yaml +
    # metrics.json em data/models/<model_version>/) e predições do ladder por
    # degrau (data/predictions/ladder-<degrau>.parquet, 04-04/04-05) — mesma
    # política de data/gold: dados FORA do git (04-02).
    data_models: Path
    data_predictions: Path


def get_paths(root: Path | None = None) -> Paths:
    """Constrói Paths a partir da raiz do repo (default) ou de `root` (testes)."""
    base = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    return Paths(
        root=base,
        configs=base / "configs",
        data_raw=base / "data" / "raw",
        data_interim=base / "data" / "interim",
        data_processed=base / "data" / "processed",
        data_raw_sanitized=base / "data" / "raw-sanitized",
        data_gold=base / "data" / "gold",
        logs_cost=base / "logs" / "cost",
        data_models=base / "data" / "models",
        data_predictions=base / "data" / "predictions",
    )


# --- load do backbone de join --------------------------------------------------


def load_matches(path: Path | str | None = None) -> MatchesFile:
    """Lê e valida o matches.yaml com pydantic — antes de qualquer uso (COLETA-04).

    Erros de schema propagam `pydantic.ValidationError` nomeando o campo
    inválido; erros estruturais/YAML levantam `ValueError` com mensagem clara.
    """
    p = Path(path) if path is not None else get_paths().configs / "matches.yaml"
    text = Path(p).read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:  # pragma: no cover — YAML quebrado é erro de edição
        raise ValueError(f"matches.yaml inválido (erro de sintaxe YAML): {e}") from e
    if not isinstance(data, dict) or "matches" not in data:
        raise ValueError(
            "matches.yaml inválido: chave obrigatória 'matches' (lista de partidas) ausente"
        )
    return MatchesFile.model_validate(data)


# Hash utilitário local (nenhum uso de criptografia caseira — stdlib sha256).
def stable_digest(payload: str | bytes) -> str:
    """SHA-256 hex de `payload` — utilitário genérico de rastreabilidade.

    Aceita str (hash do conteúdo textual) OU bytes (hash de ARQUIVO — o
    builder do dataset de treino carrega o sha256 dos parquets gravados no
    spec, 04-02; mesmo utilitário, nenhuma crypto caseira)."""
    data = payload if isinstance(payload, bytes) else payload.encode("utf-8")
    return hashlib.sha256(data).hexdigest()
