"""Testes da auditoria de yield do piloto (critério de sucesso 4).

Gate automatizado: taxa de comentários com menção >= 5% → exit 0;
taxa < 5% → exit não-zero (a pivô de estratégia documentada é condição
de saída da fase). A prova é por teste, não por convenção.
"""

import json

import pytest

from termometro.audit.pilot_yield import (
    MIN_MENTION_RATE,
    PROVISIONAL_ALIASES,
    audit_match,
    compute_mention_rate,
)
from termometro.cli import audit_yield, write_canonical_parquet

MATCH_ID = "2026-08-30-brasileirao-cruzeiro-fora"


def _record(text):
    """Registro canônico mínimo — só text_original importa para a taxa."""
    return {"text_original": text}


class TestComputeMentionRate:
    def test_alias_bate_case_insensitive(self):
        n, total, rate = compute_mention_rate([_record("O HULK foi monstro hoje")])
        assert (n, total) == (1, 1)
        assert rate == 1.0

    def test_comentario_com_dois_aliases_conta_uma_vez(self):
        n, total, _ = compute_mention_rate([_record("hulk bem, scarpa sumiu")])
        assert (n, total) == (1, 1)

    def test_comentario_sem_mencao_nao_conta(self):
        n, total, _ = compute_mention_rate([_record("que jogo ruim, time sem alma")])
        assert (n, total) == (0, 1)

    def test_texto_none_nao_quebra(self):
        """Schema-tolerante: text_original None (payload quebrado) não é menção nem crash."""
        n, total, _ = compute_mention_rate([_record(None), _record("o hulk decidiu")])
        assert (n, total) == (1, 2)

    def test_corpus_vazio_taxa_zero(self):
        assert compute_mention_rate([]) == (0, 0, 0.0)

    def test_lista_provisional_tem_8_entradas_e_e_descartavel(self):
        assert len(PROVISIONAL_ALIASES) >= 8
        import termometro.audit.pilot_yield as mod

        assert "descart" in (mod.__doc__ or "").lower()


class TestAuditMatchAndCli:
    @pytest.fixture
    def paths(self, tmp_path):
        from termometro.config import Paths

        return Paths(
            root=tmp_path,
            configs=tmp_path / "configs",
            data_raw=tmp_path / "data" / "raw",
            data_interim=tmp_path / "data" / "interim",
            data_processed=tmp_path / "data" / "processed",
            data_raw_sanitized=tmp_path / "data" / "raw-sanitized",
            data_gold=tmp_path / "data" / "gold",
            logs_cost=tmp_path / "logs" / "cost",
            data_models=tmp_path / "data" / "models",
            data_predictions=tmp_path / "data" / "predictions",
        )

    def _write_parquet(self, paths, texts):
        records = [_record(t) for t in texts]
        parquet = paths.data_interim / f"comments_{MATCH_ID}_x.parquet"
        write_canonical_parquet(records, parquet)
        return parquet

    def test_taxa_acima_do_limiar_exit_0_e_taxa_reportada(self, paths):
        # 2 de 3 comentários com menção (≈66.7%) → exit 0
        self._write_parquet(paths, ["o hulk decidiu", "o arana cruzou pro gol", "jogo sem graça"])
        report_path = paths.logs_cost.parent / "audit" / f"yield-{MATCH_ID}-x.json"

        code = audit_yield(["--match", MATCH_ID, "--source", "x"], paths=paths)

        assert code == 0
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["n_total"] == 3
        assert report["n_com_mencao"] == 2
        assert report["taxa"] == pytest.approx(2 / 3, abs=1e-3)
        assert report["passou"] is True

    def test_taxa_abaixo_do_limiar_exit_1(self, paths):
        # 0 de 4 (0% < 5%) → exit 1
        self._write_parquet(paths, ["time sem alma", "que jogo ruim", "péssimo", "que isso"])
        code = audit_yield(["--match", MATCH_ID, "--source", "x"], paths=paths)
        assert code == 1

    def test_taxa_exatamente_no_limiar_passa(self, paths):
        # 1 de 20 = exatamente 5% → >= limiar → exit 0
        texts = ["o hulk fez o gol"] + [f"comentário neutro {i}" for i in range(19)]
        self._write_parquet(paths, texts)
        code = audit_yield(["--match", MATCH_ID, "--source", "x"], paths=paths)
        assert code == 0

    def test_parquet_ausente_exit_2_com_erro_claro(self, paths):
        code = audit_yield(["--match", MATCH_ID, "--source", "x"], paths=paths)
        assert code == 2

    def test_audit_match_retorna_resumo_completo(self, paths):
        self._write_parquet(paths, ["o hulk foi bem demais", "nada a ver aqui"])
        summary = audit_match(MATCH_ID, "x", paths)
        assert summary["match_id"] == MATCH_ID
        assert summary["source"] == "x"
        assert summary["n_com_mencao"] == 1
        assert summary["n_total"] == 2
        assert summary["taxa"] == pytest.approx(0.5, abs=1e-3)
        assert summary["limiar"] == MIN_MENTION_RATE == 0.05
        assert summary["passou"] is True
