# -*- coding: utf-8 -*-
"""Degrau 2 do ladder (cardiffnlp zero-shot) — RUN LOCAL (continuação 04-05).

O run local do 04-04 (decisão do dono: "roda isso local logo") cobriu o
treino + inferir_gold; o degrau 2 ficou fora do escopo aprovado e ficou
PENDENTE para o 04-05 (pré-requisito do `termometro-ladder --degrau todos`).
Este runner executa a MESMA função testada do driver (`inferir_zeroshot_pre_treinado`
— o notebook Colab chama ISTO, D-42) na máquina local, CPU, com
torch/transformers em venv EFÊMERO (`uv run --with ...`) — o lock do projeto
continua limpo (D-43 intacto).

Modelo: cardiffnlp/twitter-xlm-roberta-base-sentiment — o ESCOLHIDO pelo dono
no gate D-44 (§DECIDIDO de docs/evidence/fase4-gate-d44-ladder.md, 2026-11-04;
id2label 0=negative/1=neutral/2=positive verificado ao vivo no §7). Texto CRU
(text_original, sem marcadores — degrau independente do span, limitação
declarada no pacote D-44). Saída: data/predictions/ladder-pretrained-zeroshot
.parquet no schema único do ladder (mention_id, pred, prob_<classe> — T-04D-04),
as 687 menções COM classe do gold.

DESVIOS DECLARADOS (mesmo padrão do run local do 04-04):
  1. Runtime LOCAL CPU em vez da sessão Colab (letra do notebook é Colab; o
     driver é o MESMO — D-42 preservado).
  2. Download do cardiffnlp do HuggingFace Hub no primeiro run (cache local
     ~/.cache/huggingface — runs seguintes são offline).

Execução:
    uv run --with torch --with transformers==5.22.1 --with sentencepiece \
        --with protobuf python scripts/d44_zeroshot_local.py

`sentencepiece` + `protobuf` são exigidos pelo tokenizador do XLM-RoBERTa
(o cardiffnlp não publica tokenizer.json rápido — o conversor do transformers
5.x precisa do backend sentencepiece; sem ele o AutoTokenizer cai no fallback
tiktoken e quebra). VIVEM SÓ no venv efêmero — o lock continua limpo (D-43).
"""

import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from termometro.config import get_paths  # noqa: E402

MODELO_D44 = "cardiffnlp/twitter-xlm-roberta-base-sentiment"  # §DECIDIDO D-44


def main() -> int:
    paths = get_paths()
    gold_parquet = paths.data_gold / "gold_set.parquet"
    saida = paths.data_predictions / "ladder-pretrained-zeroshot.parquet"
    if not gold_parquet.exists():
        print(f"ERRO: gold ausente: {gold_parquet}", file=sys.stderr)
        return 2
    # import lazy do driver (o módulo do repo NUNCA traz torch ao topo — D-42)
    from termometro.train.trainer import inferir_zeroshot_pre_treinado

    inicio = time.time()
    resumo = inferir_zeroshot_pre_treinado(
        MODELO_D44,
        str(gold_parquet),
        str(saida),
    )
    minutos = (time.time() - inicio) / 60.0
    print(f"modelo (D-44 §DECIDIDO): {MODELO_D44}")
    print(f"mapa id2label REAL: {resumo['mapa_id2label']}")
    print(f"n={resumo['n']} | device={resumo['device']} | "
          f"taxa_truncamento={resumo['taxa_truncamento']:.4f}")
    print(f"distribuicao: {resumo['distribuicao']}")
    print(f"parquet: {resumo['saida']} ({minutos:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
