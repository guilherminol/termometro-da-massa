"""D-10/D-11: pseudonimização determinística — nenhum handle de AUTOR sobrevive.

Emenda D-22 (02-02): o handle de JOGADOR (figura pública, dado público) sobrevive
à sanitização nas 4 superfícies (texto livre, chave de identidade, lista
mentions, segmento de URL) — a máscara canônica continua sendo de AUTORES.
"""

import json

import pytest

from termometro.sanitize import HANDLE, author_hash, sanitize_text

SALT = "0123456789abcdef"

# Whitelist D-22 de teste (formas normalizadas: lower-case, sem @).
KEEP = frozenset({"gustavoscarpa10", "goleiroeverson", "bernard"})


def test_sanitize_text_mascara_todos_os_handles():
    texto = "o Hulk foi bem, mas o @scarpaoficial sumiu — @galo_doido discorda"
    sanitizado = sanitize_text(texto)
    # nenhum handle original sobrevive
    assert "@scarpaoficial" not in sanitizado
    assert "@galo_doido" not in sanitizado
    # a única ocorrência do padrão de handle no sanitizado é a máscara canônica @_anon
    assert all(h == "@_anon" for h in HANDLE.findall(sanitizado))


def test_author_hash_deterministico():
    assert author_hash("x", "999888777", SALT) == author_hash("x", "999888777", SALT)
    assert len(author_hash("x", "999888777", SALT)) == 16


def test_author_hash_separado_por_plataforma():
    """Prefixo de plataforma: mesma pessoa em X e IG → hashes diferentes."""
    assert author_hash("x", "A", SALT) != author_hash("instagram", "A", SALT)


def test_author_hash_sem_salt_levanta_erro():
    """Nunca hashear sem salt (D-10): salt vazio ou None é erro, não hash silencioso."""
    with pytest.raises(ValueError):
        author_hash("x", "999888777", "")
    with pytest.raises(ValueError):
        author_hash("x", "999888777", None)


# ==================== D-22: whitelist de handles de jogadores ====================
# Matriz de regressão 4 superfícies (texto livre, chave de identidade, lista
# mentions, segmento de URL) x 2 classes (whitelisted sobrevive, terceiro é
# mascarado) — Pitfall 3 (whitelist pela metade = re-mascarado silenciosamente).


# ---- superfície 1: texto livre (sanitize_text) ---------------------------------


class TestSanitizeTextKeepSet:
    def test_whitelisted_sobrevive_e_terceiro_mascarado(self):
        texto = "@gustavoscarpa10 jogou bem hoje, já o @neymarjr não"
        out = sanitize_text(texto, keep=KEEP)
        assert "@gustavoscarpa10" in out  # D-22: menção a jogador sobrevive
        assert "@neymarjr" not in out  # terceiro continua indo para a máscara
        assert "@_anon" in out

    def test_dois_whitelisted_e_um_terceiro(self):
        texto = "@bernard e @goleiroeverson salvaram, @galo_doido discorda"
        out = sanitize_text(texto, keep=KEEP)
        assert "@bernard" in out and "@goleiroeverson" in out
        assert "@galo_doido" not in out

    def test_case_insensitive_nos_dois_sentidos(self):
        """Handles são case-insensitive-únicos: 'BERNARD', 'Bernard' e 'bernard'
        são a mesma conta — todos preservados (mesmo padrão do clube, D-01a)."""
        out = sanitize_text("@BERNARD @Bernard @bernard", keep=KEEP)
        assert out == "@BERNARD @Bernard @bernard"

    def test_handle_prefixo_de_outro_nao_vaza_preservacao(self):
        """'bernard' na keep-set NÃO preserva '@bernardinho10' — o lookahead
        exige fronteira de handle (o corpo [\w.] tem que terminar ali)."""
        out = sanitize_text("@bernardinho10 arbitragem ladrão", keep=KEEP)
        assert "@bernardinho10" not in out
        assert "@_anon" in out

    def test_sem_keep_comporta_se_exatamente_como_hoje(self):
        """Retrocompatibilidade: sem keep-set, TODOS os handles são mascarados —
        nenhum chamador pré-existente muda de comportamento."""
        texto = "@bernard e @neymarjr conversando 🙏🏻"
        assert sanitize_text(texto) == HANDLE.sub("@_anon", texto)

    def test_keep_vazio_iguala_chamada_sem_keep(self):
        texto = "@bernard e @neymarjr"
        assert sanitize_text(texto, keep=frozenset()) == sanitize_text(texto)

    def test_none_e_vazio_seguem_o_caminho_atual(self):
        assert sanitize_text(None) is None
        assert sanitize_text("") == ""
        assert sanitize_text(None, keep=KEEP) is None
        assert sanitize_text("", keep=KEEP) == ""

    def test_acento_e_emoji_intactos_fora_do_handle(self):
        out = sanitize_text("Éverson @bernard pegou 🙏🏻", keep=KEEP)
        assert "Éverson" in out and "🙏🏻" in out and "@bernard" in out


# ---- superfícies 2-4 no espelho (chave de identidade, mentions, URL) -----------


def _escreve_raw_x(payload, paths, cache="d22x00000001"):
    raw_dir = paths.data_raw / "x" / "m1" / cache
    raw_dir.mkdir(parents=True)
    raw_file = raw_dir / "raw.jsonl"
    raw_file.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    return raw_file


def _payload_x_d22():
    """Payload X cru com o jogador citado nas 4 superfícies e um terceiro idem."""
    return {
        "id": "2093805879443314000",
        "text": "@bernard monstro! ignora o @neymarjr",
        "author": {"id": "999888777", "userName": "galo_fan_10"},
        "inReplyToUsername": "bernard",
        "entities": {
            "user_mentions": [{"screen_name": "neymarjr", "name": "Neymar"}],
            "urls": [
                {"expanded_url": "https://x.com/bernard/status/111"},
                {"expanded_url": "https://x.com/neymarjr/status/222"},
            ],
        },
    }


class TestEspelhoD22QuatroSuperficies:
    def _espelho(self, paths, keep_handles):
        from termometro.cli import run_sanitized_mirror

        raw_file = _escreve_raw_x(_payload_x_d22(), paths)
        return run_sanitized_mirror(
            raw_file, "x", "m1", SALT, paths.data_raw_sanitized,
            keep_handles=keep_handles,
        )

    def test_com_whitelist_jogador_sobrevive_nas_quatro_superficies(self, paths):
        conteudo = self._espelho(paths, KEEP).read_text(encoding="utf-8")
        # 1. texto livre
        assert "@bernard monstro" in conteudo
        assert "@neymarjr" not in conteudo and "ignora o @_anon" in conteudo
        # 2. chave de identidade (inReplyToUsername)
        assert '"inReplyToUsername": "bernard"' in conteudo
        # 3. lista mentions (o terceiro citado vira anon)
        assert '"anon"' in conteudo and '"neymarjr"' not in conteudo
        # 4. segmento de URL do jogador sobrevive; o do terceiro vira anon
        assert "x.com/bernard/status/111" in conteudo
        assert "x.com/neymarjr/status/222" not in conteudo
        assert "x.com/anon/status/222" in conteudo
        # author_hash e salt intocados pela emenda (D-10)
        assert author_hash("x", "999888777", SALT) in conteudo

    def test_sem_whitelist_comportamento_atual_de_mascara_total(self, paths):
        """Whitelist vazia = exatamente o contrato pré-D-22: nenhum handle sobrevive."""
        conteudo = self._espelho(paths, frozenset()).read_text(encoding="utf-8")
        assert "@bernard" not in conteudo
        assert "@_anon monstro" in conteudo
        assert '"inReplyToUsername": "anon"' in conteudo
        assert "x.com/bernard/status/111" not in conteudo
        assert "x.com/anon/status/111" in conteudo

    def test_mentions_whitelisted_preserva_a_string_original(self, paths):
        """Lista mentions do actor IG dedicado: whitelisted preserva a STRING
        (sem @, formato real da lista), terceiro vira anon como hoje."""
        from termometro.cli import run_sanitized_mirror

        raw_dir = paths.data_raw / "instagram" / "m1" / "d22ig0000001"
        raw_dir.mkdir(parents=True)
        payload = {
            "id": "18115065526977699",
            "text": "patriota demais",
            "mentions": ["bernard", "neymarjr"],
            "hashtags": [],
            "replies": [],
            "postUrl": "https://www.instagram.com/p/abc/",
            "owner": {"id": "999888777", "username": "galo_fan_10"},
        }
        raw_file = raw_dir / "raw.jsonl"
        raw_file.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        espelho = run_sanitized_mirror(
            raw_file, "instagram", "m1", SALT, paths.data_raw_sanitized,
            keep_handles=KEEP,
        )
        conteudo = espelho.read_text(encoding="utf-8")
        assert '"mentions"' in conteudo
        assert "bernard" in conteudo  # a string original preservada
        assert '"neymarjr"' not in conteudo  # terceiro → anon (valor do passe)
        assert author_hash("instagram", "999888777", SALT) in conteudo

    def test_bios_texto_livre_respeitam_a_whitelist(self, paths):
        """Bios (texto livre de identidade, passe 01-04) também ficam
        whitelist-aware — @bernard sobrevive, @patrocinador não."""
        from termometro.cli import run_sanitized_mirror

        raw_dir = paths.data_raw / "x" / "m1" / "d22bio0000001"
        raw_dir.mkdir(parents=True)
        payload = {
            "id": "2093805879443314001",
            "text": "comentário normal",
            "author": {"id": "999888777", "userName": "galo_fan_10"},
            "quoted_tweet": {
                "author": {
                    "profile_bio": {"description": "sigo @bernard e @patrocinador"},
                }
            },
        }
        raw_file = raw_dir / "raw.jsonl"
        raw_file.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        espelho = run_sanitized_mirror(
            raw_file, "x", "m1", SALT, paths.data_raw_sanitized,
            keep_handles=KEEP,
        )
        conteudo = espelho.read_text(encoding="utf-8")
        assert "@bernard e" in conteudo  # jogador sobrevive na bio
        assert "@patrocinador" not in conteudo  # terceiro mascarado
        assert "@_anon" in conteudo


# ---- whitelist derivada do dicionário congelado (fonte ÚNICA, D-22/D-23) -------


class TestWhitelistDoAliasesYaml:
    def test_derivada_do_campo_handles_dos_players(self, paths, tmp_path):
        """A whitelist nasce EXCLUSIVAMENTE de configs/aliases.yaml (campo
        handles dos players) — normalizada (lower-case, sem @)."""
        import yaml as _yaml

        from termometro.cli import whitelist_from_aliases

        yaml_path = tmp_path / "aliases.yaml"
        yaml_path.write_text(
            _yaml.safe_dump(
                {
                    "players": [
                        {"slug": "bernard", "name": "Bernard", "aliases": ["Bernard"],
                         "handles": ["@Bernard"]},
                        {"slug": "everson", "name": "Everson", "aliases": ["Everson"],
                         "handles": ["goleiroeverson"]},
                        {"slug": "robert", "name": "Robert", "aliases": ["Robert"],
                         "handles": []},
                    ],
                    "nao_pontuavel": [],
                },
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        assert whitelist_from_aliases(yaml_path) == frozenset(
            {"bernard", "goleiroeverson"}
        )

    def test_nenhum_handles_preenchido_whitelist_vazia_com_warning(self, paths, tmp_path, caplog):
        """Schema-tolerante (D-22): nenhum handles no dicionário → whitelist
        vazia (comportamento atual de máscara total) + logger.warning, sem crash."""
        import logging

        import yaml as _yaml

        from termometro.cli import whitelist_from_aliases

        yaml_path = tmp_path / "aliases.yaml"
        yaml_path.write_text(
            _yaml.safe_dump(
                {"players": [
                    {"slug": "robert", "name": "Robert", "aliases": ["Robert"],
                     "handles": []},
                ]},
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        with caplog.at_level(logging.WARNING):
            assert whitelist_from_aliases(yaml_path) == frozenset()
        assert any("whitelist" in r.message.lower() for r in caplog.records)

    def test_yaml_ausente_ou_invalido_whitelist_vazia_sem_crash(self, tmp_path):
        """aliases.yaml ausente/quebrado nunca derruba a geração do espelho —
        o lado seguro da emenda é a máscara total (over-masking)."""
        from termometro.cli import whitelist_from_aliases

        assert whitelist_from_aliases(tmp_path / "inexistente.yaml") == frozenset()

    def test_run_sanitized_mirror_sem_keep_deriva_do_aliases_do_repo(self, paths, salt, monkeypatch):
        """Sem keep_handles explícito, o espelho deriva a whitelist do
        aliases.yaml do repositório (fonte única) — injetável para teste."""
        import termometro.cli as cli_mod

        monkeypatch.setattr(
            cli_mod, "whitelist_from_aliases", lambda path=None: frozenset({"bernard"})
        )
        raw_file = _escreve_raw_x(_payload_x_d22(), paths, cache="d22repo000001")
        espelho = cli_mod.run_sanitized_mirror(
            raw_file, "x", "m1", SALT, paths.data_raw_sanitized
        )
        conteudo = espelho.read_text(encoding="utf-8")
        assert "@bernard monstro" in conteudo  # veio do aliases.yaml (monkeypatched)
        assert "@neymarjr" not in conteudo

