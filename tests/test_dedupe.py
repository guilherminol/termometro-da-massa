"""Condição do G-1 (resposta 5, 2026-09-14): a coleta em escala SÓ prossegue
com o dedupe de comentários distintos PROVADO.

Prova exigida pelo usuário: a pipeline produz IDs de plataforma DISTINTOS —
teste no fixture misto (duplicatas dentro de um post E entre posts) e, na
produção, asserção sobre o corpus coletado (distinct_ids == total_rows).

Dedupe/higiene leve por ID de plataforma é sanção do CONTEXT.md
(Claude's Discretion); a chave canônica de dedupe é `comment_id` (Pattern 2).
"""

import pandas as pd

from termometro.cli import write_canonical_parquet
from termometro.collect.x_twitter import CANONICAL_COLUMNS
from termometro.collect.dedupe import dedupe_by_comment_id


def _rec(cid, texto="comentário"):
    return {"comment_id": cid, "text_original": texto}


class _MesmoComentarioClient:
    """Cliente simulado que devolve O MESMO comentário para qualquer post —
    reproduz a colisão entre posts que a condição do G-1 manda provar."""

    def __init__(self, item):
        self._item = item
        self.call_count = 0

    def actor(self, actor_id):
        client = self

        class _Actor:
            def call(self, run_input):
                client.call_count += 1
                return {"id": f"fake-run-{client.call_count}", "defaultDatasetId": "ds"}

        return _Actor()

    def dataset(self, dataset_id):
        client = self

        class _Dataset:
            def iterate_items(self):
                return iter([client._item])

        return _Dataset()


def test_dedupe_fixture_misto_ids_distintos_apos_dedupe():
    """Fixture MISTO: duplicata dentro do mesmo post (A duas vezes) e entre
    posts (B vindo de dois runs diferentes). Após o dedupe, TODOS os IDs
    são distintos — a prova da condição do G-1."""
    misto = [
        _rec("2099000000000000001", "hulk monstro"),        # post A
        _rec("2099000000000000002", "scarpa sumiu"),        # post A
        _rec("2099000000000000001", "hulk monstro (dup)"),  # post A — duplicata
        _rec("2099000000000000003", "arana cruza"),         # post B
        _rec("2099000000000000002", "scarpa sumiu (dup)"),  # post B — mesmo id do post A
        _rec("2099000000000000004", "everson segura"),      # post B
    ]
    dedupe = dedupe_by_comment_id(misto)

    ids = [r["comment_id"] for r in dedupe]
    assert len(ids) == len(set(ids))  # distinct_ids == total_rows (invariante)
    assert len(dedupe) == 4  # 6 linhas → 4 comentários distintos
    assert ids == [  # primeira ocorrência vence; ordem preservada
        "2099000000000000001",
        "2099000000000000002",
        "2099000000000000003",
        "2099000000000000004",
    ]


def test_dedupe_registro_sem_comment_id_nao_crasha_e_e_mantido():
    """Schema-tolerante: item sem id de plataforma não participa do dedupe
    (não pode colidir com outro None nem derrubar o run)."""
    records = [_rec(None), _rec("1"), _rec(None), _rec("1")]
    dedupe = dedupe_by_comment_id(records)
    assert len(dedupe) == 3  # None, "1", None — só o "1" duplicado cai
    assert [r["comment_id"] for r in dedupe] == [None, "1", None]


def test_dedupe_lista_vazia_e_registro_unico():
    assert dedupe_by_comment_id([]) == []
    unicos = [_rec("1"), _rec("2")]
    assert dedupe_by_comment_id(unicos) == unicos  # nada a fazer, lista intacta


def test_cli_corpus_multipost_fica_dedupicado(
    paths, monkeypatch, tweet_payload, salt
):
    """Prova NO NÍVEL DA PIPELINE (o que o G-1 exige): dois posts da mesma
    partida cujos runs devolvem o MESMO comentário → o Parquet canônico da
    partida sai com distinct_ids == total_rows (1 comentário distinto)."""
    from termometro import cli
    from termometro.config import (
        CollectionWindow,
        MatchLimits,
        MatchPost,
        MatchRecord,
        MatchesFile,
        Settings,
    )

    partida = MatchRecord(
        match_id="m1",
        date="2026-09-12",
        opponent="Fluminense",
        venue="casa",
        result="V",
        competition="Brasileirão",
        fixture_id="sofascore:15235474",
        kickoff_local="2026-09-12T16:00:00-03:00",
        collection_window=CollectionWindow(
            start="2026-09-12T14:00:00-03:00", end="2026-09-13T14:00:00-03:00"
        ),
        posts={
            "x": [
                MatchPost(url="https://x.com/Atletico/status/111", kind="escalacao"),
                MatchPost(url="https://x.com/Atletico/status/222", kind="pos_jogo"),
            ],
            "instagram": [],
        },
        limits=MatchLimits(max_items_total=100),
    )
    client = _MesmoComentarioClient(tweet_payload)
    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: Settings(apify_token="token-de-teste", author_hash_salt=salt, _env_file=None),
    )
    # O audit trail (`collection:`) é lido/gravado no matches.yaml de disco.
    import yaml

    paths.configs.mkdir(parents=True)
    (paths.configs / "matches.yaml").write_text(
        yaml.safe_dump(MatchesFile(matches=[partida]).model_dump(), allow_unicode=True),
        encoding="utf-8",
    )

    rc = cli.collect(
        ["--match", "m1", "--source", "x"],
        client=client,
        paths=paths,
        matches_file=MatchesFile(matches=[partida]),
    )
    assert rc == 0
    assert client.call_count == 2  # 2 posts → 2 runs (post é a unidade de cache)

    df = pd.read_parquet(paths.data_interim / "comments_m1_x.parquet")
    assert len(df) == 1  # 2 runs × 1 item = 1 comentário DISTINTO (dedupe entre posts)
    assert df["comment_id"].nunique() == len(df)  # distinct_ids == total_rows
    assert list(df.columns) == list(CANONICAL_COLUMNS)  # 15 colunas pinadas


def test_dedupe_sobrevive_ao_roundtrip_parquet(paths):
    """O corpus real vive em Parquet: registros dedupados gravados e relidos
    continuam com distinct_ids == total_rows."""
    colunas_extras = {
        c: None
        for c in CANONICAL_COLUMNS
        if c not in ("comment_id", "text_original")
    }
    registros = [
        {**_rec("a"), **colunas_extras},
        {**_rec("b"), **colunas_extras},
        {**_rec("a"), **colunas_extras},  # duplicata
    ]
    parquet = write_canonical_parquet(
        dedupe_by_comment_id(registros),
        paths.data_interim / "comments_m1_x.parquet",
    )
    df = pd.read_parquet(parquet)
    assert df["comment_id"].nunique() == len(df) == 2
