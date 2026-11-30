"""Rebalanceamento do treino: cap da classe dominante + pesos de classe
balanced (04-01, PIPE-05 — princípio congelado no fecho da 03-06: "cap da
classe dominante (negativo ~60%) + class-weighted loss").

Análogo (mold 04-PATTERNS): `src/termometro/annotation_app/sampling.py` —
`build_audit_sample` (:326-509): amostragem determinística com seed, sort
estável canônico e COTA NÃO-ATINGÍVEL registrada honestamente (:417-432) —
classe escassa entra INTEIRA, nunca inflada.

ORDEM CONTRATUAL (RESEARCH Pattern 2 / Pitfall 3): dividir POR PARTIDA
(`train.split.dividir_por_partida`) → cap SÓ na partição de TREINO → pesos
balanced SOBRE O TREINO JÁ CAPADO. Cap ANTES do split (ou sobre
validação/gold) contamina a distribuição da validação interna e do relatório
— o early stopping selecionaria hparams para uma distribuição que não existe
mais. A assinatura torna o erro estruturalmente difícil: `aplicar_cap`
RECEBE o df de treino (quem chama com outra coisa é bug de caller); este
módulo NÃO conhece partidas — a guarda de held-out é do split/builder.

Contratos:
- `FATOR_CAP_PADRAO = 1.3` — constante de módulo; o config de treino do
  04-02 pode sobrescrever na faixa [1.2, 1.5] da pesquisa (constraint
  validada em [1.0, 2.0]); o teste pina o COMPORTAMENTO (dominante reduzido
  ao teto, escassas inteiras, determinismo por seed), não o número.
- `aplicar_cap(df_treino, ...) -> (df_capado, resumo)`: dominante = classe
  mais frequente; teto = max(outras classes) × fator; dominante <= teto → df
  INTACTO com resumo marcando cap não aplicado; senão downsample da
  dominante para floor(teto) com sort estável por mention_id +
  `sample(random_state=seed)` (mold sampling.py:417-432). Classes escassas
  entram INTEIRAS; o resumo {classe: {antes, depois, teto, atingida}} é
  honesto — cota não atingível é registrada, nunca inflada.
- NUNCA muta o df de entrada (padrão de funções puras do repo — mold
  "funções puras que devolvem (manteve, contador)").
- `pesos_de_classe(y_labels) -> list[float]` NA ORDEM LABELS (import de
  train.ladder — UMA ordem canônica no projeto; nunca ordem alfabética
  inferida, RESEARCH Pitfall 2): `compute_class_weight("balanced",
  classes=np.arange(3), y=ids)` — os pesos são calculados SOBRE O TREINO JÁ
  CAPADO (chamada pós-cap é responsabilidade do CALLER — o builder do 04-02
  fixa a ordem; a docstring é o contrato).

Este módulo é Puro cálculo: NENHUMA chamada de rede, NENHUMA leitura de
parquet, NENHUM import de torch (D-42/D-43).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import numpy as np  # noqa: E402  (após o setdefault de PYTHONUTF8)
import pandas as pd  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

from termometro.train.ladder import LABELS  # noqa: E402
from termometro.train.split import SEED_TREINO  # noqa: E402

# Fator prescritivo do cap (RESEARCH Pattern 2): dominante <= max(outras
# classes) × fator — 1.3 é o centro da faixa [1.2, 1.5] da pesquisa; o config
# de treino do 04-02 sobrescreve com constraint [1.0, 2.0]. O teste pina o
# COMPORTAMENTO (dominante ao teto, escassas inteiras, determinismo).
FATOR_CAP_PADRAO = 1.3

# Faixa honesta do fator: < 1.0 poderia reduzir a dominante abaixo das
# escassas (cap que inventa escassez); > 2.0 não reduz nada relevante.
FATOR_CAP_MIN = 1.0
FATOR_CAP_MAX = 2.0


def _validar_fator(fator_cap: float) -> float:
    """Faixa do fator validada com mensagem nomeada (constraint honesta da
    pesquisa — nunca um cap que zera ou não reduz)."""
    try:
        fator = float(fator_cap)
    except (TypeError, ValueError):
        raise ValueError(
            f"fator_cap inválido: {fator_cap!r} — deve ser número em "
            f"[{FATOR_CAP_MIN}, {FATOR_CAP_MAX}] (faixa da pesquisa, "
            "RESEARCH Pattern 2)"
        )
    if not (FATOR_CAP_MIN <= fator <= FATOR_CAP_MAX):
        raise ValueError(
            f"fator_cap {fator} fora da faixa [{FATOR_CAP_MIN}, "
            f"{FATOR_CAP_MAX}] — faixa da pesquisa (RESEARCH Pattern 2); o "
            "default é FATOR_CAP_PADRAO=1.3 e o config do 04-02 sobrescreve "
            "dentro da faixa"
        )
    return fator


def aplicar_cap(
    df_treino,
    coluna: str = "label",
    fator_cap: float = FATOR_CAP_PADRAO,
    seed: int = SEED_TREINO,
) -> tuple:
    """Cap da classe dominante NO df de TREINO (a ordem contratual — split
    POR PARTIDA primeiro, cap SÓ no treino — está na docstring do módulo).

    Conta por classe (somente LABELS — rótulo fora das 3 classes é RECUSADO:
    sem_classe/nao_pontuável nunca chegam aqui, D-20/D-21, o builder dropa
    antes); dominante = a mais frequente (empate resolvido pela ordem LABELS
    — determinístico); teto = max(outras) × fator. Dominante <= teto → df
    intacto com cap_aplicado False (cota honesta). Senão downsample da
    dominante para floor(teto): pool ordenado canonicamente por mention_id
    (sort estável) → UM sample com random_state=seed (mold sampling.py:417-432
    — mesma disciplina determinística; classes escassas entram INTEIRAS).

    Devolve (df_capado, resumo) SEM mutar a entrada; resumo = {"cap_aplicado",
    "dominante", "teto", "por_classe": {classe: {"antes", "depois", "teto",
    "atingida"}}} — atingida é True só para a classe efetivamente reduzida ao
    teto; a cota não-atingível é registrada como está (nunca inflada).
    """
    fator = _validar_fator(fator_cap)
    if df_treino is None or len(df_treino) == 0:
        raise ValueError(
            "aplicar_cap: df de treino vazio — não há classes para capar; "
            "o cap roda SÓ na partição de treino PÓS-split (ordem "
            "contratual na docstring do módulo)"
        )
    if coluna not in df_treino.columns:
        raise ValueError(
            f"aplicar_cap: coluna '{coluna}' ausente no df de treino — o cap "
            "conta classes por rótulo; sem a coluna não há o que capar"
        )
    df = df_treino.copy(deep=True)  # NUNCA muta a entrada (função pura)
    rotulos = df[coluna].astype(str)
    fora = sorted(set(rotulos.unique()) - set(LABELS))
    if fora:
        raise ValueError(
            f"aplicar_cap: rótulo(s) fora das 3 classes: {fora} — sem_classe/"
            "nao_pontuável NUNCA chegam ao cap (D-20/D-21; o builder dropa "
            "antes do rebalance); contagem com rótulo estranho seria cota "
            "silenciosamente errada"
        )
    contagens = {c: int((rotulos == c).sum()) for c in LABELS}
    if "mention_id" not in df.columns:
        raise ValueError(
            "aplicar_cap: coluna 'mention_id' ausente — o downsample "
            "determinístico ordena canonicamente por mention_id (D-24; mold "
            "sampling.py:417-432); sem a chave não há determinismo auditável"
        )
    # dominante determinística: maior contagem; empate resolve pela ordem
    # LABELS (nunca ordem de inserção do df)
    dominante = max(LABELS, key=lambda c: (contagens[c], -LABELS.index(c)))
    teto = max(n for c, n in contagens.items() if c != dominante) * fator
    por_classe = {
        c: {
            "antes": contagens[c],
            "depois": contagens[c],
            "teto": teto,
            "atingida": False,
        }
        for c in LABELS
    }
    resumo = {
        "cap_aplicado": False,
        "dominante": dominante,
        "teto": teto,
        "por_classe": por_classe,
    }
    if contagens[dominante] <= teto:
        return df, resumo  # cap não necessário — df intacto, cota honesta
    alvo = int(np.floor(teto))
    pool = (
        df[rotulos == dominante]
        .sort_values("mention_id", kind="stable")
        .sample(n=alvo, random_state=seed)
    )
    escassas = df[rotulos != dominante]
    df_capado = (
        pd.concat([escassas, df.loc[pool.index]])
        .sort_values("mention_id", kind="stable")
        .reset_index(drop=True)
    )
    por_classe[dominante]["depois"] = alvo
    por_classe[dominante]["atingida"] = True
    resumo["cap_aplicado"] = True
    return df_capado, resumo


def pesos_de_classe(y_labels) -> list:
    """Pesos de classe `balanced` NA ORDEM LABELS (sklearn
    compute_class_weight) — SOBRE O TREINO JÁ CAPADO.

    O caller é responsável pela ORDEM CONTRATUAL: cap primeiro
    (`aplicar_cap`), pesos DEPOIS sobre o conjunto capado (o builder do
    04-02 fixa essa ordem; pesos sobre o treino NÃO capado deixariam a
    classe dominante com peso menor do que o cap já corrigiu). Mapeia
    rótulo → índice via LABELS (import de train.ladder — UMA ordem canônica;
    nunca inferência alfabética, RESEARCH Pitfall 2); rótulo fora de LABELS
    é recusa nomeada (D-20/D-21).
    """
    y_labels = list(y_labels)
    if not y_labels:
        raise ValueError(
            "pesos_de_classe: vetor vazio — pesos balanced de nada não "
            "existem; chame sobre o treino JÁ CAPADO (ordem contratual)"
        )
    fora = sorted(set(str(v) for v in y_labels) - set(LABELS))
    if fora:
        raise ValueError(
            f"pesos_de_classe: rótulo(s) fora das 3 classes: {fora} — o map "
            "rótulo→índice usa LABELS (ordem canônica de kappa.CLASSES); "
            "sem_classe/nao_pontuável nunca têm peso (D-20/D-21)"
        )
    ids = np.array([LABELS.index(str(v)) for v in y_labels])
    pesos = compute_class_weight("balanced", classes=np.arange(len(LABELS)), y=ids)
    return [float(w) for w in pesos]
