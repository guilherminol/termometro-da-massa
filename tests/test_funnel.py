r"""Funil de cobertura COLETA-05 (02-03): espelhos → contadores na ordem A8 →
extração sobre sobreviventes → relatório JSON com a identidade AFIRMADA.

O funil RE-DERIVA os contadores a partir dos ESPELHOS sanitizados usando AS
MESMAS funções de filtro do 02-02 e o extrator do 02-01 — uma única lógica de
contagem, re-derivável (nunca recontagem à mão). Fixtures de espelho copiam as
formas REAIS sondadas (test_build_corpus): payload X com `author` já colapsado
em {"author_hash"}; payload IG dedicado com `owner` em author_hash e sem campo
lang (D-16 → lang_ausente).

Contratos pinados aqui: identidade `coletados == relevantes + Σ descartes`
AFIRMADA antes de gravar (T-02C-01 — violação → ValueError/exit 1 e NENHUM
arquivo); relatório QUALIFICADO por fonte (precedente anti-clobber do 01-04);
`pontuados` null na Fase 2; agregado por partida com o resultado V/E/D lido do
matches.yaml (T-02C-05 — o backbone, nunca digitado à mão) para a decisão
D-27 da partida held-out.
"""

import json

import pytest
import yaml

from termometro.aliases import SpamConfig, SpamPattern

MATCH = "2026-09-12-brasileirao-fluminense-casa"
MATCH2 = "2026-09-09-sulamericana-santos-fora"


# ==================== fixtures: formas reais dos espelhos ======================


def _x_item(comment_id="2093800000000000001", text="que jogo galinha", lang="pt",
            author_hash="aaaa0000aaaa0000"):
    return {
        "id": comment_id,
        "text": text,
        "createdAt": "Sat Sep 12 21:07:15 +0000 2026",
        "likeCount": 2,
        "isReply": True,
        "conversationId": "2098878053413769631",
        "lang": lang,
        "author": {"author_hash": author_hash},
    }


def _ig_item(comment_id="18115065526977698", text="Vitão titular quarta em?",
             author_hash="bbbb0000bbbb0000"):
    return {
        "id": comment_id,
        "text": text,
        "timestamp": "2026-09-12T20:57:57.000Z",
        "likesCount": 203,
        "repliesCount": 0,
        "mentions": [],
        "hashtags": [],
        "depth": 0,
        "parentCommentId": None,
        "replies": [],
        "commentUrl": f"https://www.instagram.com/p/abc123XYZ_/c/{comment_id}/",
        "postUrl": "https://www.instagram.com/p/abc123XYZ_/",
        "owner": {"author_hash": author_hash},
    }


def _write_mirror(paths, source, match, cache, items):
    d = paths.data_raw_sanitized / source / match / cache
    d.mkdir(parents=True, exist_ok=True)
    with (d / "raw-sanitized.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return d / "raw-sanitized.jsonl"


def _spam_cfg():
    return SpamConfig(
        patterns=[SpamPattern(name="siga_de_volta", regex=r"(?i)siga\s+de\s+volta")],
        allowlist=[],
    )


def _write_spam_yaml(paths):
    paths.configs.mkdir(parents=True, exist_ok=True)
    (paths.configs / "spam.yaml").write_text(
        yaml.safe_dump(
            {
                "patterns": [
                    {"name": "siga_de_volta", "regex": r"(?i)siga\s+de\s+volta"},
                ],
                "allowlist": [],
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )


def _match_dict(match_id, result="V"):
    """Registro MÍNIMO válido do backbone matches.yaml (schema do COLETA-04)."""
    return {
        "match_id": match_id,
        "date": "2026-09-12",
        "opponent": "Fluminense",
        "venue": "casa",
        "result": result,
        "competition": "Brasileirão",
        "kickoff_local": "2026-09-12T16:00:00-03:00",
        "collection_window": {
            "start": "2026-09-12T14:00:00-03:00",
            "end": "2026-09-13T14:00:00-03:00",
        },
    }


def _write_matches_yaml(paths, matches):
    paths.configs.mkdir(parents=True, exist_ok=True)
    (paths.configs / "matches.yaml").write_text(
        yaml.safe_dump({"matches": matches}, allow_unicode=True),
        encoding="utf-8",
    )


# ==================== compute_funnel: contadores na ordem A8 ===================


class TestComputeFunnel:
    def test_contadores_na_ordem_a8_e_extracao_sobre_sobreviventes(self, paths):
        from termometro.audit.funnel import compute_funnel

        _write_mirror(paths, "x", MATCH, "c1", [
            _x_item(comment_id="1", text="o Everson salvou o jogo", lang="pt"),
            # near-dup (mesmo autor + mesma frase) — reivindicado ANTES do lang
            _x_item(comment_id="2", text="o Everson salvou o jogo", lang="es"),
            _x_item(comment_id="3", text="🙏🏻🐔🙏🏻", lang="pt"),  # só emoji (D-19)
            _x_item(comment_id="4", text="hola amigo", lang="es"),  # lang≠pt (D-16)
            _x_item(comment_id="5", text="siga de volta pra ganhar", lang="pt"),  # spam D-17
            _x_item(comment_id="6", text="que jogo galinha", lang="pt"),  # limpo, sem menção
        ])
        stages = compute_funnel(MATCH, "x", paths, spam_config=_spam_cfg())
        assert stages["coletados"] == 6
        assert stages["relevantes"] == 2
        d = stages["descartes"]
        assert d["dedupe_comment_id"] == 0  # assembly é upstream do funil
        assert d["near_dup_autor_texto"] == 1
        assert d["sem_texto_utilizavel"] == 1
        assert d["lang_nao_pt"] == 1
        assert d["spam_siga_de_volta"] == 1
        # identidade fecha (T-02C-01)
        assert stages["coletados"] == stages["relevantes"] + sum(d.values())
        # extração sobre os SOBREVIVENTES: só "o Everson salvou o jogo" tem menção
        assert stages["com_mencao"] == 1
        assert stages["mencoes"] == 1
        assert stages["mencoes_ambiguas"] == 0
        assert stages["mencoes_nao_pontuaveis"] == 0
        assert stages["pontuados"] is None  # Fase 2 nunca popula (ROADMAP crit. 3)

    def test_lang_ausente_fora_do_dict_descartes(self, paths):
        """D-16: IG sem campo lang MANTÉM o registro — lang_ausente é
        sub-contagem de MANTIDOS, FORA da soma de descartes (mesmo contrato do
        counters.json do 02-02)."""
        from termometro.audit.funnel import compute_funnel

        _write_mirror(paths, "instagram", MATCH, "c1", [
            _ig_item(comment_id="1", text="que jogo galinha"),
            _ig_item(comment_id="2", text="o Vitão jogou demais"),
        ])
        stages = compute_funnel(MATCH, "instagram", paths, spam_config=_spam_cfg())
        assert stages["relevantes"] == 2
        assert stages["lang_ausente"] == 2
        assert "lang_ausente" not in stages["descartes"]
        assert stages["coletados"] == stages["relevantes"] + sum(
            stages["descartes"].values()
        )
        # o Vitão é perfil ambiguous=true do dicionário congelado (D-20)
        assert stages["mencoes"] == 1
        assert stages["mencoes_ambiguas"] == 1

    def test_mencoes_nao_pontuaveis_contam_com_flag(self, paths):
        """D-21: menção ao bloco nao_pontuavel (Hulk = ex-jogador congelado)
        é registrada e contada, não descartada."""
        from termometro.audit.funnel import compute_funnel

        _write_mirror(paths, "x", MATCH, "c1",
                      [_x_item(comment_id="1", text="o Hulk decisivo de novo")])
        stages = compute_funnel(MATCH, "x", paths, spam_config=_spam_cfg())
        assert stages["relevantes"] == 1
        assert stages["com_mencao"] == 1
        assert stages["mencoes"] == 1
        assert stages["mencoes_nao_pontuaveis"] == 1
        assert stages["mencoes_ambiguas"] == 0

    def test_espelho_ausente_levanta_filenotfound_nomeando_o_caminho(self, paths):
        from termometro.audit.funnel import compute_funnel

        with pytest.raises(FileNotFoundError, match="raw-sanitized"):
            compute_funnel(MATCH, "x", paths, spam_config=_spam_cfg())


# ==================== funnel_report: identidade afirmada + arquivo ==============


class TestFunnelReport:
    def test_relatorio_qualificado_por_fonte_nao_clobbera(self, paths):
        """Mesma partida, fontes diferentes → DOIS JSONs (precedente do fix
        anti-clobber do 01-04: o caminho sem sufixo fazia fontes colidirem)."""
        from termometro.audit.funnel import compute_funnel, funnel_report

        _write_mirror(paths, "x", MATCH, "c1",
                      [_x_item(comment_id="1", text="o Everson salvou")])
        _write_mirror(paths, "instagram", MATCH, "c2", [_ig_item()])
        for source in ("x", "instagram"):
            stages = compute_funnel(MATCH, source, paths, spam_config=_spam_cfg())
            funnel_report(MATCH, source, paths, stages=stages)
        audit = paths.logs_cost.parent / "audit"
        px = audit / f"funnel-{MATCH}-x.json"
        pi = audit / f"funnel-{MATCH}-instagram.json"
        assert px.exists() and pi.exists()
        rx = json.loads(px.read_text(encoding="utf-8"))
        assert rx["match_id"] == MATCH and rx["source"] == "x"
        assert rx["stages"]["coletados"] == 1
        ri = json.loads(pi.read_text(encoding="utf-8"))
        assert ri["source"] == "instagram"
        assert ri["stages"]["lang_ausente"] == 1  # IG não colidiu com o X

    def test_pontuados_null_no_json_gravado(self, paths):
        from termometro.audit.funnel import compute_funnel, funnel_report

        _write_mirror(paths, "x", MATCH, "c1",
                      [_x_item(comment_id="1", text="o Everson salvou")])
        stages = compute_funnel(MATCH, "x", paths, spam_config=_spam_cfg())
        rep = funnel_report(MATCH, "x", paths, stages=stages)
        assert rep["stages"]["pontuados"] is None
        on_disk = json.loads(
            (paths.logs_cost.parent / "audit" / f"funnel-{MATCH}-x.json")
            .read_text(encoding="utf-8")
        )
        assert on_disk["stages"]["pontuados"] is None  # gravado null, não 0

    def test_identidade_violada_levanta_e_nao_grava_arquivo(self, paths, monkeypatch):
        """T-02C-01: a identidade é AFIRMADA ANTES de gravar — relatório que
        não fecha NÃO é gravado (ValueError, não assert sumido com -O)."""
        import termometro.audit.funnel as funnel_mod
        from termometro.audit.funnel import funnel_report

        _write_mirror(paths, "x", MATCH, "c1", [_x_item(comment_id="1")])

        def _mentiroso(*a, **k):
            return {
                "coletados": 10, "descartes": {"near_dup_autor_texto": 0},
                "lang_ausente": 0, "relevantes": 9, "com_mencao": 0,
                "mencoes": 0, "mencoes_ambiguas": 0,
                "mencoes_nao_pontuaveis": 0, "pontuados": None,
            }

        monkeypatch.setattr(funnel_mod, "compute_funnel", _mentiroso)
        audit = paths.logs_cost.parent / "audit"
        with pytest.raises(ValueError, match="identidade"):
            funnel_report(MATCH, "x", paths)
        assert not (audit / f"funnel-{MATCH}-x.json").exists()  # NENHUM arquivo


# ==================== agregado por partida (insumo D-27) ========================


class TestAgregadoD27:
    def _dois_pares_e_um(self, paths):
        _write_mirror(paths, "x", MATCH, "c1",
                      [_x_item(comment_id="1", text="o Everson salvou")])
        _write_mirror(paths, "instagram", MATCH, "c2",
                      [_ig_item(comment_id="10", text="o Everson gigante hoje")])
        _write_mirror(paths, "x", MATCH2, "c3",
                      [_x_item(comment_id="20", text="o Hulk decisivo")])
        return [(MATCH, "x"), (MATCH, "instagram"), (MATCH2, "x")]

    def test_soma_por_partida_com_ved_do_matches_yaml(self, paths):
        from termometro.audit.funnel import (
            aggregate_reports,
            compute_funnel,
            funnel_report,
        )

        pares = self._dois_pares_e_um(paths)
        reports = [
            funnel_report(
                m, s, paths,
                stages=compute_funnel(m, s, paths, spam_config=_spam_cfg()),
            )
            for m, s in pares
        ]
        _write_matches_yaml(paths, [_match_dict(MATCH, "V"), _match_dict(MATCH2, "D")])
        agg = aggregate_reports(reports, paths.configs / "matches.yaml")
        por = agg["por_partida"]
        assert por[MATCH]["coletados"] == 2  # x + instagram somados
        assert por[MATCH]["relevantes"] == 2
        assert por[MATCH]["com_mencao"] == 2
        assert por[MATCH]["mencoes"] == 2
        assert por[MATCH]["mencoes_pontuaveis"] == 2
        assert set(por[MATCH]["fontes"]) == {"x", "instagram"}
        assert por[MATCH]["resultado"] == "V"  # lido do matches.yaml (T-02C-05)
        assert por[MATCH2]["mencoes"] == 1
        assert por[MATCH2]["mencoes_pontuaveis"] == 0  # Hulk é nao_pontuavel (D-21)
        assert por[MATCH2]["resultado"] == "D"

    def test_matches_yaml_ausente_result_none_sem_crash(self, paths):
        from termometro.audit.funnel import (
            aggregate_reports,
            compute_funnel,
            funnel_report,
        )

        _write_mirror(paths, "x", MATCH, "c1",
                      [_x_item(comment_id="1", text="o Everson salvou")])
        reports = [funnel_report(
            MATCH, "x", paths,
            stages=compute_funnel(MATCH, "x", paths, spam_config=_spam_cfg()),
        )]
        agg = aggregate_reports(reports, paths.configs / "matches.yaml")  # inexistente
        assert agg["por_partida"][MATCH]["resultado"] is None  # schema-tolerante


# ==================== CLI termometro-funnel =====================================


class TestCliFunnel:
    def test_help_documenta_as_tres_flags(self, paths, capsys):
        from termometro.cli import funnel

        with pytest.raises(SystemExit) as e:
            funnel(["--help"], paths=paths)
        assert e.value.code == 0
        saida = capsys.readouterr().out
        assert "--match" in saida and "--source" in saida and "--all" in saida

    def test_par_sem_espelho_exit_2(self, paths, capsys):
        from termometro.cli import funnel

        _write_spam_yaml(paths)
        rc = funnel(["--match", MATCH, "--source", "x"], paths=paths)
        assert rc == 2
        assert "ERRO" in capsys.readouterr().err

    def test_all_grava_relatorios_e_agregado(self, paths, capsys):
        from termometro.cli import funnel

        _write_mirror(paths, "x", MATCH, "c1",
                      [_x_item(comment_id="1", text="o Everson salvou")])
        _write_mirror(paths, "instagram", MATCH, "c2", [_ig_item()])
        _write_spam_yaml(paths)
        _write_matches_yaml(paths, [_match_dict(MATCH, "V")])
        rc = funnel(["--all"], paths=paths)
        assert rc == 0
        audit = paths.logs_cost.parent / "audit"
        assert (audit / f"funnel-{MATCH}-x.json").exists()
        assert (audit / f"funnel-{MATCH}-instagram.json").exists()
        agg_path = audit / "funnel-aggregate.json"
        assert agg_path.exists()
        agg = json.loads(agg_path.read_text(encoding="utf-8"))
        assert agg["por_partida"][MATCH]["resultado"] == "V"
        saida = capsys.readouterr().out
        assert "coletados" in saida and "agregado" in saida

    def test_match_sem_source_e_recusado(self, paths):
        from termometro.cli import funnel

        with pytest.raises(SystemExit) as e:
            funnel(["--match", MATCH], paths=paths)
        assert e.value.code == 2

    def test_identidade_violada_exit_1_sem_arquivo(self, paths, capsys, monkeypatch):
        """Gate do funil: contadores que não fecham → exit 1 (não 2) e nenhum
        relatório gravado (Pitfall 6 — credibilidade na decisão D-27)."""
        import termometro.cli as cli_mod
        from termometro.cli import funnel

        def _mentiroso(*a, **k):
            return {
                "coletados": 7, "descartes": {}, "lang_ausente": 0,
                "relevantes": 5, "com_mencao": 0, "mencoes": 0,
                "mencoes_ambiguas": 0, "mencoes_nao_pontuaveis": 0,
                "pontuados": None,
            }

        # o cli importa compute_funnel DIRETO (from ... import) — o patch é no
        # namespace do cli, que é o caminho real do comando
        monkeypatch.setattr(cli_mod, "compute_funnel", _mentiroso)
        _write_mirror(paths, "x", MATCH, "c1", [_x_item(comment_id="1")])
        _write_spam_yaml(paths)
        rc = funnel(["--all"], paths=paths)
        assert rc == 1
        assert "ERRO" in capsys.readouterr().err
        audit = paths.logs_cost.parent / "audit"
        assert not (audit / f"funnel-{MATCH}-x.json").exists()
