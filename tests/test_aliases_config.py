"""PIPE-01/D-20/D-21/D-22/D-23: aliases.yaml (e spam/slang) validam ANTES do uso.

Mesmo estilo de tests/test_matches_config.py: helpers _valid_*_dict +
_write_yaml, pytest.raises afirmando o NOME do campo na mensagem. A sobreposição
de apelido é rejeitada NA CARGA (erro de configuração), não em runtime de
extração — o dicionário silenciosamente ambíguo misatribuiria menções.
"""

import pytest
import yaml
from pydantic import ValidationError

from termometro.aliases import (
    AliasesFile,
    load_aliases,
    load_slang_lexicon,
    load_spam_config,
)


def _valid_player_dict(**overrides):
    base = {
        "slug": "hulk",
        "name": "Givanildo Vieira de Sousa",
        "position": "atacante",
        "aliases": ["Hulk", "Givanildo"],
        "handles": ["hulk"],
        "ambiguous": True,
    }
    base.update(overrides)
    return base


def _valid_nao_pontuavel_dict(**overrides):
    base = {"slug": "ronaldinho", "aliases": ["Ronaldinho"], "kind": "idolo"}
    base.update(overrides)
    return base


def _write_yaml(tmp_path, data, nome="aliases.yaml"):
    p = tmp_path / nome
    p.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return p


class TestLoadAliasesValido:
    def test_arquivo_valido_carrega(self, tmp_path):
        data = {
            "players": [_valid_player_dict()],
            "nao_pontuavel": [_valid_nao_pontuavel_dict()],
        }
        aliases = load_aliases(_write_yaml(tmp_path, data))
        assert aliases.players[0].slug == "hulk"
        assert aliases.players[0].handles == ["hulk"]  # D-22: whitelist nasce aqui
        assert aliases.players[0].ambiguous is True  # D-20
        assert aliases.nao_pontuavel[0].kind == "idolo"  # D-21

    def test_handles_ausente_vira_default_vazio_sem_erro(self, tmp_path):
        data = {"players": [_valid_player_dict(handles=None)]}
        data["players"][0].pop("handles")
        aliases = load_aliases(_write_yaml(tmp_path, data))
        assert aliases.players[0].handles == []

    def test_ambiguous_e_position_opcionais(self, tmp_path):
        perfil = _valid_player_dict()
        perfil.pop("ambiguous")
        perfil.pop("position")
        aliases = load_aliases(_write_yaml(tmp_path, {"players": [perfil]}))
        assert aliases.players[0].ambiguous is False
        assert aliases.players[0].position is None

    def test_nao_pontuavel_ausente_vira_default_vazio(self, tmp_path):
        aliases = load_aliases(
            _write_yaml(tmp_path, {"players": [_valid_player_dict()]})
        )
        assert aliases.nao_pontuavel == []

    def test_aliases_yaml_do_repo_congelado_valida(self):
        """O dicionário real CONGELADO (pós-gate D-23) carrega: elenco 2026
        completo e a whitelist D-22 nascendo dos 3 handles verificados."""
        aliases = load_aliases()
        assert len(aliases.players) >= 20
        com_handle = {p.slug: p.handles for p in aliases.players if p.handles}
        assert com_handle == {
            "everson": ["@goleiroeverson"],
            "scarpa": ["@gustavoscarpa10"],
            "bernard": ["@bernard"],
        }
        assert aliases.nao_pontuavel


class TestErrosEstruturaisNomeiamAChave:
    def test_sem_players_levanta_valueerror_nomeando(self, tmp_path):
        with pytest.raises(ValueError, match="players"):
            load_aliases(_write_yaml(tmp_path, {"nao_pontuavel": []}))

    def test_yaml_quebrado_levanta_valueerror(self, tmp_path):
        p = tmp_path / "aliases.yaml"
        p.write_text("players: [quebrado", encoding="utf-8")
        with pytest.raises(ValueError, match="sintaxe YAML"):
            load_aliases(p)


class TestSobreposicaoDeApelidoErroNaCarga:
    def test_apelido_em_2_jogadores_erro_nomeando_os_dois_slugs(self, tmp_path):
        data = {
            "players": [
                _valid_player_dict(),
                _valid_player_dict(slug="falso", aliases=["hulk"]),
            ]
        }
        with pytest.raises(ValidationError) as exc:
            load_aliases(_write_yaml(tmp_path, data))
        mensagem = str(exc.value)
        assert "hulk" in mensagem.lower()
        assert "hulk" in mensagem and "falso" in mensagem  # os DOIS slugs

    def test_colisao_so_por_fold_caida_e_diferenca_de_caixa(self, tmp_path):
        data = {
            "players": [
                _valid_player_dict(),
                _valid_player_dict(slug="outro", aliases=["HULK"]),
            ]
        }
        with pytest.raises(ValidationError, match="HULK"):
            load_aliases(_write_yaml(tmp_path, data))

    def test_colisao_com_acento_foldado(self, tmp_path):
        data = {
            "players": [
                _valid_player_dict(slug="everson", aliases=["Éverson"]),
                _valid_player_dict(slug="clon", aliases=["Everson"]),
            ]
        }
        with pytest.raises(ValidationError):
            load_aliases(_write_yaml(tmp_path, data))

    def test_jogador_x_nao_pontuavel_tambem_colide(self, tmp_path):
        """A proibição vale em TODO o arquivo — jogador × nao_pontuavel incluído."""
        data = {
            "players": [_valid_player_dict()],
            "nao_pontuavel": [_valid_nao_pontuavel_dict(aliases=["Hulk"])],
        }
        with pytest.raises(ValidationError):
            load_aliases(_write_yaml(tmp_path, data))

    def test_apelido_repetido_no_mesmo_perfil_nao_e_erro(self, tmp_path):
        data = {"players": [_valid_player_dict(aliases=["Hulk", "Hulk"])]}
        aliases = load_aliases(_write_yaml(tmp_path, data))
        assert aliases.players[0].aliases == ["Hulk", "Hulk"]


class TestSlugEKindValidados:
    def test_slug_repetido_entre_jogadores_erro(self, tmp_path):
        data = {"players": [_valid_player_dict(), _valid_player_dict()]}
        with pytest.raises(ValidationError, match="slug"):
            load_aliases(_write_yaml(tmp_path, data))

    def test_kind_fora_do_literal_erro_nomeando_campo(self, tmp_path):
        data = {
            "players": [_valid_player_dict()],
            "nao_pontuavel": [_valid_nao_pontuavel_dict(kind="presidente")],
        }
        with pytest.raises(ValidationError) as exc:
            load_aliases(_write_yaml(tmp_path, data))
        assert "kind" in str(exc.value)


class TestSpamConfigD17:
    def test_spam_yaml_do_repo_valida(self):
        spam = load_spam_config()
        assert spam.patterns
        assert spam.allowlist == []  # exemplo de campanha está comentado

    def test_sem_patterns_erro_nomeando(self, tmp_path):
        with pytest.raises(ValueError, match="patterns"):
            load_spam_config(_write_yaml(tmp_path, {"allowlist": []}, "spam.yaml"))

    def test_sem_allowlist_erro_nomeando(self, tmp_path):
        with pytest.raises(ValueError, match="allowlist"):
            load_spam_config(
                _write_yaml(tmp_path, {"patterns": [{"name": "x", "regex": "y"}]}, "spam.yaml")
            )

    def test_padrao_sem_regex_erro_nomeando(self, tmp_path):
        data = {"patterns": [{"name": "sorteio"}], "allowlist": []}
        with pytest.raises(ValidationError, match="regex"):
            load_spam_config(_write_yaml(tmp_path, data, "spam.yaml"))


class TestSlangLexiconD15:
    def test_slang_yaml_do_repo_valida(self):
        slang = load_slang_lexicon()
        assert slang.slang["bagre"]  # gíria → significado

    def test_sem_slang_erro_nomeando(self, tmp_path):
        with pytest.raises(ValueError, match="slang"):
            load_slang_lexicon(_write_yaml(tmp_path, {"outra": {}}, "slang.yaml"))

    def test_valor_nao_string_erro(self, tmp_path):
        with pytest.raises(ValidationError):
            load_slang_lexicon(
                _write_yaml(tmp_path, {"slang": {"bagre": 42}}, "slang.yaml")
            )


class TestBuildAliasIndex:
    def test_indice_cobre_os_dois_blocos_com_flags(self):
        from termometro.aliases import build_alias_index

        aliases = AliasesFile.model_validate(
            {
                "players": [_valid_player_dict()],
                "nao_pontuavel": [_valid_nao_pontuavel_dict()],
            }
        )
        indice = build_alias_index(aliases)
        assert indice["hulk"] == {
            "slug": "hulk",
            "ambiguous": True,
            "nao_pontuavel": False,
        }
        assert indice["ronaldinho"]["nao_pontuavel"] is True
        assert "everson" not in indice  # só os perfis presentes entram no índice
