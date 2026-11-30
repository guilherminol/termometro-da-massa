"""COLETA-04: matches.yaml valida com pydantic — campos travados e erros nomeados."""

import pytest
import yaml
from pydantic import ValidationError

from termometro.config import MatchLimits, MatchRecord, load_matches


def _valid_match_dict(**overrides):
    base = {
        "match_id": "2026-08-30-brasileirao-cruzeiro-fora",
        "date": "2026-08-30",
        "opponent": "Cruzeiro",
        "venue": "fora",
        "result": "V",
        "competition": "Brasileirão",
        "fixture_id": "sofascore:12758391",
        "kickoff_local": "2026-08-30T16:00:00-03:00",
        "collection_window": {
            "start": "2026-08-30T14:00:00-03:00",
            "end": "2026-08-31T14:00:00-03:00",
        },
        "posts": {
            "x": [
                {
                    "url": "https://x.com/Atletico/status/1829000000000000000",
                    "kind": "pos_jogo",
                }
            ],
            "instagram": [],
        },
        "limits": {"max_items_total": 1000},
        "collection": {"x": []},
    }
    base.update(overrides)
    return base


def _write_yaml(tmp_path, data):
    p = tmp_path / "matches.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def test_yaml_valido_carrega(tmp_path):
    m = load_matches(_write_yaml(tmp_path, {"matches": [_valid_match_dict()]}))
    assert len(m.matches) == 1
    rec = m.matches[0]
    assert rec.venue == "fora" and rec.result == "V"
    assert rec.posts["x"][0].kind == "pos_jogo"
    assert rec.fixture_id == "sofascore:12758391"


def test_matches_yaml_versionado_valida():
    """O matches.yaml do repo (placeholder de exemplo) carrega com >= 1 partida."""
    m = load_matches()
    assert len(m.matches) >= 1


def test_venue_invalido_levanta_validation_error_citando_campo(tmp_path):
    data = {"matches": [_valid_match_dict(venue="casa de fora")]}
    with pytest.raises(ValidationError) as exc:
        load_matches(_write_yaml(tmp_path, data))
    assert "venue" in str(exc.value)


def test_result_invalido_levanta_validation_error_citando_campo(tmp_path):
    data = {"matches": [_valid_match_dict(result="X")]}
    with pytest.raises(ValidationError) as exc:
        load_matches(_write_yaml(tmp_path, data))
    assert "result" in str(exc.value)


def test_match_id_fora_do_slug_falha(tmp_path):
    data = {"matches": [_valid_match_dict(match_id="2026 08 30 Cruzeiro FORA")]}
    with pytest.raises(ValidationError) as exc:
        load_matches(_write_yaml(tmp_path, data))
    assert "match_id" in str(exc.value)


def test_max_items_total_default_1000():
    assert MatchLimits().max_items_total == 1000


def test_max_items_total_deve_ser_positivo():
    with pytest.raises(ValidationError):
        MatchLimits(max_items_total=0)


def test_score_e_campo_opcional_livre():
    """score é opcional (pedido do usuário em 2026-09-14): presente é carregado,
    ausente vira None — o registro nunca rejeita partida sem placar."""
    com_score = MatchRecord.model_validate(_valid_match_dict(score="3x1"))
    assert com_score.score == "3x1"
    sem_score = MatchRecord.model_validate(_valid_match_dict())
    assert sem_score.score is None


def test_fixture_id_nulo_e_aceito_emenda_coleta_04():
    """Emenda COLETA-04 (decisão do usuário, 2026-09-15): fixture_id é OPCIONAL
    — null é aceito enquanto os IDs pendentes não chegam (rastro em
    .planning/WINDOWS.md; preenchimento obrigatório antes da Fase 6/VALID-01)."""
    sem_fixture = MatchRecord.model_validate(_valid_match_dict(fixture_id=None))
    assert sem_fixture.fixture_id is None


def test_fixture_id_invalido_continua_falhando():
    """A emenda afrouxa só para null — valor PRESENTE continua exigindo o
    padrão namespace:id (ex.: 'sofascore:15235474')."""
    with pytest.raises(ValidationError) as exc:
        MatchRecord.model_validate(_valid_match_dict(fixture_id="15235474"))
    assert "fixture_id" in str(exc.value)


def test_collection_window_e_metadado_nunca_filtro():
    """D-05: collection_window é apenas carregado — MatchRecord não expõe filtragem."""
    rec = MatchRecord.model_validate(_valid_match_dict())
    assert rec.collection_window is not None
    comportamento_de_filtro = [
        n for n in dir(MatchRecord) if "filter" in n.lower() or "in_window" in n.lower()
    ]
    assert comportamento_de_filtro == []
