"""Driver de treino do BERTimbau (04-04, PIPE-05) — o ÚNICO módulo do repo
que toca torch/transformers, e NENHUM import deles no topo: módulo importável
sem GPU na máquina local (D-42/D-43, mold gate.py:55-59 — imports DENTRO das
funções). O notebook Colab (04-04) CHAMA estas funções — nenhuma lógica de
treino escrita no notebook (o notebook é FINO, D-42; anti-padrão "loop manual
no notebook": a lógica crítica não sai do pytest).

ANTI-PADRÕES DECLARADOS (violam decisões do projeto — nenhum é introduzido
aqui nem pode ser introduzido pelo notebook):
  1. `output_dir` do Trainer FORA do Drive é PROIBIDO (/content morre com a
     sessão — critério 1 do ROADMAP: checkpoints que sobrevivem à perda de
     sessão, Pitfall 6 da pesquisa);
  2. LOOP MANUAL DE TREINO NO NOTEBOOK é PROIBIDO (viol D-42 — o notebook
     chama run_training/inferir_* deste módulo, nunca reimplementa);
  3. LOWERCASE/STEMMING/REMOÇÃO DE ACENTO/EMOJI é PROIBIDO (D-12..14 —
     BERTimbau CASED, do_lower_case=False; anti-padrão #1 do STACK);
  4. NOVA CHAMADA DE LLM é PROIBIDA (D-43 — o degrau LLM zero-shot sai do
     cache v4 em silver_labels.parquet; zero chamada nova, sem segredo aqui).

Contratos (RESEARCH Patterns 2-4 + Pitfall 2, fonte citada nos métodos):
- Pins de label EXPLÍCITOS em todo o caminho: LABELS == kappa.CLASSES (pinado
  por teste), ClassLabel(names=list(LABELS)) com cast explícito (NUNCA ordem
  alfabética inferida — Pitfall 2: permutação silenciosa de pesos/matriz),
  id2label/label2id derivados de LABELS no from_pretrained.
- WeightedLossTrainer: cross_entropy ponderada pelos pesos balanced do treino
  CAPADO (ordem LABELS, spec do 04-02). A classe nasce de FÁBRICA — subclass
  de Trainer exige o transformers importado, e este módulo NUNCA o traz ao
  topo; a assinatura compute_loss(model, inputs, return_outputs,
  num_items_in_batch) é conferida contra o transformers PINADO no smoke do
  notebook (A2 — ajuste trivial se o pin divergir).
- run_training: TrainingArguments no mold Pattern 3 com os renames v5
  (eval_strategy, processing_class, resume_from_checkpoint), output_dir NO
  DRIVE, save a cada save_steps (múltiplo de eval_steps — validado pelo
  schema), load_best_model_at_end + EarlyStoppingCallback, resume idempotente
  (deve_retomar → trainer.train(resume_from_checkpoint=...)).
- Artefato versionado (mold T-02C-01): config.yaml gravado com identidade
  FECHADA — sha256 dos parquets RECALCULADO e conferido contra o spec do
  04-02 (o artefato nunca nasce de dados que não são os do spec; divergência
  → ValueError), partidas exatas, seed, hparams, pesos, pins das libs do
  Colab, git_rev (marcador honesto sem .git — Colab) e reproducibility
  declarada (A7). metrics.json é gravado pelo notebook via
  escrever_metrics_json SÓ com identidade fechada.
- inferir_gold/inferir_zeroshot_pre_treinado: schema mínimo de predição
  (mention_id, pred, prob_<classe>) — NUNCA author_hash/texto cru (T-04D-04);
  o gold é marcado com a MESMA marcar_span do treino; o zero-shot lê
  text_original CRU (degrau independente — limitação declarada no pacote
  D-44).

Este módulo NÃO é chamado pela CLI local: torch/transformers não estão no
lock (D-43) — ele roda na sessão Colab do dono (checkpoint humano).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import json  # noqa: E402  (após o setdefault de PYTHONUTF8)
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from termometro.config import stable_digest  # noqa: E402
from termometro.train.dataset import marcar_span  # noqa: E402
from termometro.train.ladder import LABELS  # noqa: E402

# Marcador honesto para o git_rev do artefato quando .git não existe (Colab —
# o pacote foi UPADO manualmente; a linhagem do código fica declarada, nunca
# inventada).
GIT_REV_INDISPONIVEL = "unavailable-upload-manual"

# reproducibility declarada no config.yaml do artefato (A7 da pesquisa):
# seed fixa, cudnn pode variar em ±ruído entre re-runs.
REPRODUCIBILITY = "seed-fixed-cudnn-nondeterministic"

# Campos mínimos do metrics.json do artefato (identidade do run — o relatório
# incompleto não fecha, mold kappa_report/T-02C-01).
CAMPOS_MINIMOS_METRICS = (
    "model_version",
    "n_treino",
    "n_valid",
    "f1_macro_validacao",
    "epochs_executadas",
    "taxa_truncamento",
    "tempo_treino",
)

# Mapa EN→PT dos rótulos do modelo pré-treinado escolhido no D-44
# (§DECIDIDO do fase4-gate-d44-ladder.md: cardiffnlp id2label 0=negative/
# 1=neutral/2=positive). O mapa do modelo REAL é lido do config do modelo no
# momento e registrado no retorno (o log da célula imprime).
MAPA_ZEROSHOT_EN_PT = {
    "negative": "negativo",
    "neutral": "neutro",
    "positive": "positivo",
}


def _agora() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def label2id() -> dict:
    """label2id EXPLÍCITO derivado de LABELS (ordem canônica D-26) — nunca
    ordem alfabética inferida (Pitfall 2)."""
    return {c: i for i, c in enumerate(LABELS)}


def id2label() -> dict:
    """id2label EXPLÍCITO derivado de LABELS — o espelho de label2id()."""
    return {i: c for i, c in enumerate(LABELS)}


def git_rev_atual() -> str:
    """`git rev-parse HEAD` do repo — a linhagem código→artefato no
    config.yaml. Sem .git (o pacote foi upado manualmente para o Colab),
    devolve o marcador honesto GIT_REV_INDISPONIVEL — nunca crash nem hash
    inventado."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        return out.stdout.strip()
    except Exception:
        return GIT_REV_INDISPONIVEL


def deve_retomar(ckpt_dir) -> bool:
    """Resume idempotente (RESEARCH Pattern 3/célula de resume): True se já
    existe checkpoint-* em `ckpt_dir` — o re-run da célula do notebook retoma
    do último checkpoint do Drive (critério 1 do ROADMAP). Dir vazio ou
    inexistente → False (nunca explode no Colab)."""
    return bool(sorted(Path(ckpt_dir).glob("checkpoint-*")))


def montar_config_artefato(cfg, spec, pin_libs, git_rev, parquets) -> dict:
    """config.yaml do artefato versionado — identidade FECHADA antes de
    nascer (mold T-02C-01: o artefato nunca nasce de dados que não são os do
    spec).

    `cfg`: TrainConfig validado (termometro.train.schema); `spec`: o spec
    JSON do 04-02 (train-spec-<model_version>.json); `pin_libs`: dict com as
    versões pipadas na sessão Colab (célula de install — registrado no
    artefato, T-04D-SC); `git_rev`: saída de git_rev_atual(); `parquets`:
    {nome_arquivo: bytes} com os DOIS parquets do treino — o sha256 é
    RECALCULADO aqui e CONFERIDO contra spec['sha256']; divergência ou parquet
    ausente → ValueError (o treino está prestes a rodar sobre dados trocados —
    falha ALTA, nunca silêncio).
    """
    esperados = [
        f"train-{cfg.model_version}.parquet",
        f"valid-{cfg.model_version}.parquet",
    ]
    ausentes = [n for n in esperados if n not in parquets]
    if ausentes:
        raise ValueError(
            f"montar_config_artefato: parquet(s) ausente(s) do recálculo de "
            f"sha256: {ausentes} — a conferência exige os DOIS parquets do "
            "spec (treino + validação); identidade parcial não é identidade "
            "(T-02C-01)"
        )
    spec_sha = spec.get("sha256") or {}
    for nome in esperados:
        recalculado = stable_digest(parquets[nome])
        if spec_sha.get(nome) != recalculado:
            raise ValueError(
                f"sha256 divergente para {nome}: recalculado={recalculado} "
                f"≠ spec={spec_sha.get(nome)} — o artefato NUNCA nasce de "
                "dados que não são os do spec do 04-02 (upload trocado ou "
                "parquet re-gerado com outro seed/cap); re-derivar o dataset "
                "(`uv run termometro-train-build`) e re-subir ANTES de treinar"
            )
    return {
        "model_version": cfg.model_version,
        "base_model": cfg.base_model,
        "gerado_em": _agora(),
        "label2id": label2id(),
        "id2label": id2label(),
        "seed_treino": int(cfg.seed_treino),
        "hparams": cfg.hparams.model_dump(),
        "max_len": int(cfg.max_len),
        "sha256": spec_sha,  # conferido acima — os do spec, recalculados
        "partidas_treino": list(spec["partidas_treino"]),
        "partidas_validacao": list(spec["partidas_validacao"]),
        "fator_cap": float(cfg.fator_cap),
        "cap": spec.get("cap"),
        "resumo_cap": spec.get("resumo_cap"),
        "pesos": {c: float(spec["pesos"][c]) for c in LABELS},
        "pin_libs": dict(pin_libs),
        "git_rev": git_rev,
        "reproducibility": REPRODUCIBILITY,
    }


def escrever_metrics_json(diretorio_artefato, metrics: dict, identidade_ok: bool) -> Path:
    """metrics.json do artefato — gravado SÓ com identidade fechada (mold
    T-02C-01/kappa_report: `identidade_ok=False` → ValueError e NENHUM
    arquivo). Campos mínimos exigidos do caller (CAMPOS_MINIMOS_METRICS);
    `gerado_em` é carimbado aqui se ausente. Devolve o caminho gravado."""
    if not identidade_ok:
        raise ValueError(
            "escrever_metrics_json: identidade do treino aberta — metrics.json "
            "NÃO é gravado (mold T-02C-01: relatório que não fecha não é "
            "gravado; feche a identidade no notebook antes do fechamento)"
        )
    ausentes = [c for c in CAMPOS_MINIMOS_METRICS if c not in metrics]
    if ausentes:
        raise ValueError(
            f"escrever_metrics_json: campo(s) mínimo(s) ausente(s) no "
            f"metrics: {ausentes} — o relatório incompleto não fecha "
            "(T-02C-01); nada é gravado"
        )
    payload = {"gerado_em": _agora(), **metrics}
    diretorio_artefato = Path(diretorio_artefato)
    diretorio_artefato.mkdir(parents=True, exist_ok=True)
    destino = diretorio_artefato / "metrics.json"
    destino.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return destino


def criar_weighted_loss_trainer():
    """Fábrica do Trainer com loss ponderada (imports LAZY — subclass de
    Trainer exige o transformers importado, e este módulo NUNCA o traz ao
    topo: D-42/D-43, mold gate.py:55-59). A classe devolvida sobrescreve
    compute_loss com cross_entropy ponderada pelos pesos do treino capado
    (ordem LABELS). A assinatura compute_loss(model, inputs, return_outputs,
    num_items_in_batch) segue o transformers 5.x e é CONFERIDA contra o
    transformers pinado no smoke do notebook (A2 — divergência aparece barato
    no smoke, não no run de 1h)."""
    from transformers import Trainer

    class WeightedLossTrainer(Trainer):
        """Trainer com CrossEntropyLoss(weight=class_weights) — RESEARCH
        Pattern 2. `class_weights` é tensor na ordem LABELS (positivo,
        neutro, negativo) calculado sobre o treino JÁ CAPADO (04-01/04-02).
        """

        def __init__(self, class_weights=None, **kw):
            super().__init__(**kw)
            self.class_weights = class_weights

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            import torch  # lazy — só no caminho de treino/inferência (Colab)

            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(
                outputs.logits,
                labels,
                weight=self.class_weights.to(outputs.logits.device),  # A2 GPU: pesos criados na CPU — mover para o device do modelo
            )
            return (loss, outputs) if return_outputs else loss

    return WeightedLossTrainer


def _ler_spec_do_dataset(cfg, train_parquet: Path) -> dict:
    """Spec JSON do 04-02 ao lado do train parquet (fonte da identidade do
    artefato: sha256, partidas, pesos, cap). Ausente → FileNotFoundError
    nomeando o comando que o gera (mold sampling.py:174-189)."""
    spec_path = train_parquet.parent / f"train-spec-{cfg.model_version}.json"
    if not spec_path.exists():
        raise FileNotFoundError(
            f"Spec do dataset não encontrado: {spec_path} — rode "
            "`uv run termometro-train-build` e suba o spec JUNTO com os "
            "parquets para o Drive (a identidade do artefato fecha por "
            "sha256 contra ESTE spec; T-02C-01)"
        )
    return json.loads(spec_path.read_text(encoding="utf-8"))


def _dataset_de_parquet(parquet: Path, max_len: int, tok, ClassLabel, Dataset):
    """Dataset HF do parquet do 04-02 com pins de label EXPLÍCITOS (Pitfall
    2): colunas texto_marcado/label_id → rename label → cast_column com
    ClassLabel(names=list(LABELS)) → ASSERT features['label'].names ==
    list(LABELS) ANTES do treino — ordem alfabética inferida é o bug
    silencioso que permuta pesos e matriz. Tokenização com truncation no
    max_len do config (marcadores [ENT]/[/ENT] já são tokens especiais do
    tokenizer)."""
    df = pd.read_parquet(parquet)
    if df.empty:
        raise ValueError(f"parquet de treino vazio: {parquet} — nada a treinar")
    ds = Dataset.from_pandas(df[["texto_marcado", "label_id"]].reset_index(drop=True))
    ds = ds.rename_column("label_id", "label")
    ds = ds.cast_column("label", ClassLabel(names=list(LABELS)))
    if ds.features["label"].names != list(LABELS):
        raise ValueError(
            f"pin de labels violado: ClassLabel ordenou "
            f"{ds.features['label'].names} != {list(LABELS)} (Pitfall 2 — "
            "permutação silenciosa de pesos/matriz; NUNCA inferir a ordem)"
        )
    return ds.map(
        lambda batch: tok(
            batch["texto_marcado"], truncation=True, max_length=int(max_len)
        ),
        batched=True,
        remove_columns=["texto_marcado"],
    )


def run_training(
    cfg,
    train_parquet,
    val_parquet,
    ckpt_dir_no_drive,
    artefato_dir_no_drive,
    pin_libs: dict | None = None,
    git_rev: str | None = None,
    fator_peso_positivo: float = 1.0,
) -> dict:
    """Run completo do treino no Colab (única função de treino — o notebook
    chama ISTO, nunca reimplementa; D-42).

    `cfg`: TrainConfig (load_train_config, configs/train.yaml). Os parquets
    são os do 04-02 UPADOS para o Drive; o spec JSON deve estar AO LADO do
    train parquet. `ckpt_dir_no_drive` é o output_dir do Trainer — NO DRIVE
    (checkpoints sobrevivem à perda de sessão, Pitfall 6/critério 1 do
    ROADMAP); passar um caminho em /content é a violação declarada na
    docstring do módulo. `pin_libs`: versões pipadas na sessão (célula de
    install) — registradas no config.yaml do artefato.

    Fluxo (RESEARCH Patterns 2-4): set_seed → tokenizer cased +
    [ENT]/[/ENT] especiais → modelo com id2label/label2id explícitos +
    resize → datasets com ClassLabel pinado + assert → WeightedLossTrainer
    (processing_class=tok, renames v5) + EarlyStopping → train com resume
    idempotente → save_model + tokenizer + config.yaml (identidade fechada
    por sha256 recalculado) no artefato_dir_no_drive. Devolve o dict de
    metrics para a célula de fechamento (escrever_metrics_json com a
    taxa_truncamento das inferências).
    """
    import torch  # lazy — Colab (D-43)
    from datasets import ClassLabel, Dataset  # noqa: F401 (Dataset p/ doc)
    from sklearn.metrics import f1_score
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        EarlyStoppingCallback,
        TrainingArguments,
        set_seed,
    )

    train_parquet = Path(train_parquet)
    val_parquet = Path(val_parquet)
    if not train_parquet.exists():
        raise FileNotFoundError(
            f"train parquet não encontrado: {train_parquet} — rode "
            "`uv run termometro-train-build` e suba para "
            "MyDrive/termometro/input/ (o treino nunca re-deriva o dataset)"
        )
    if not val_parquet.exists():
        raise FileNotFoundError(
            f"valid parquet não encontrado: {val_parquet} — suba o parquet "
            "de validação do 04-02 junto com o de treino"
        )
    spec = _ler_spec_do_dataset(cfg, train_parquet)
    pin_libs = dict(pin_libs or {})
    git_rev = git_rev or git_rev_atual()

    set_seed(cfg.seed_treino)

    tok = AutoTokenizer.from_pretrained(cfg.base_model, do_lower_case=False)
    tok.add_special_tokens({"additional_special_tokens": ["[ENT]", "[/ENT]"]})
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.base_model,
        num_labels=3,
        id2label=id2label(),
        label2id=label2id(),
    )
    model.resize_token_embeddings(len(tok))

    ds_tr = _dataset_de_parquet(train_parquet, cfg.max_len, tok, ClassLabel, Dataset)
    ds_va = _dataset_de_parquet(val_parquet, cfg.max_len, tok, ClassLabel, Dataset)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(-1)
        return {
            "f1_macro": float(
                f1_score(
                    labels,
                    preds,
                    labels=list(range(len(LABELS))),
                    average="macro",
                    zero_division=0,
                )
            )
        }

    # pesos do treino CAPADO na ordem LABELS (spec do 04-02 — os MESMOS que
    # o builder calculou com compute_class_weight balanced)
    class_weights = torch.tensor(
        [float(spec["pesos"][c]) for c in LABELS], dtype=torch.float32
    )
    if fator_peso_positivo != 1.0:
        # Experimento pre-registrado (dono, 2026-11-04): o gold mostrou recall
        # 0,18 na classe positivo — o fator multiplica APENAS o peso do
        # positivo (LABELS[0]) e fica anotado no config.yaml do artefato.
        class_weights[0] = class_weights[0] * float(fator_peso_positivo)

    args = TrainingArguments(
        output_dir=str(ckpt_dir_no_drive),  # NO DRIVE — /content é proibido
        eval_strategy="steps",  # rename v5 (era evaluation_strategy)
        eval_steps=int(cfg.hparams.eval_steps),
        save_strategy="steps",
        save_steps=int(cfg.hparams.save_steps),  # múltiplo de eval_steps (schema)
        save_total_limit=int(cfg.hparams.save_total_limit),
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        learning_rate=float(cfg.hparams.learning_rate),
        per_device_train_batch_size=int(cfg.hparams.per_device_train_batch_size),
        per_device_eval_batch_size=int(cfg.hparams.per_device_eval_batch_size),
        num_train_epochs=int(cfg.hparams.num_train_epochs),
        weight_decay=float(cfg.hparams.weight_decay),
        warmup_steps=float(cfg.hparams.warmup_ratio),  # rename 5.22.1: warmup_ratio unificado em warmup_steps (float em [0,1) = mesma semântica de proporção — fix A2 visto ao vivo no Colab)
        fp16=bool(cfg.hparams.fp16),
        seed=int(cfg.seed_treino),
        logging_steps=20,
        report_to=[],  # sem wandb/tensorboard — logs viram JSON no artefato
    )

    WeightedLossTrainer = criar_weighted_loss_trainer()
    trainer = WeightedLossTrainer(
        class_weights=class_weights,
        model=model,
        args=args,
        train_dataset=ds_tr,
        eval_dataset=ds_va,
        processing_class=tok,  # rename v5 (era tokenizer=)
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=int(cfg.hparams.early_stopping_patience)
            )
        ],
    )

    inicio = time.time()
    trainer.train(resume_from_checkpoint=deve_retomar(ckpt_dir_no_drive))
    tempo_treino = time.time() - inicio

    artefato = Path(artefato_dir_no_drive)
    trainer.save_model(str(artefato))
    tok.save_pretrained(str(artefato))

    # config.yaml do artefato — identidade FECHADA: sha256 dos parquets
    # RECALCULADO aqui contra o spec; divergência aborta ANTES de gravar
    # (o artefato nunca nasce de dados trocados, T-02C-01).
    cfg_artefato = montar_config_artefato(
        cfg,
        spec,
        pin_libs=pin_libs,
        git_rev=git_rev,
        parquets={
            f"train-{cfg.model_version}.parquet": train_parquet.read_bytes(),
            f"valid-{cfg.model_version}.parquet": val_parquet.read_bytes(),
        },
    )
    artefato.mkdir(parents=True, exist_ok=True)
    if fator_peso_positivo != 1.0:
        cfg_artefato["fator_peso_positivo"] = float(fator_peso_positivo)
    (artefato / "config.yaml").write_text(
        # A2 GPU ao vivo: torch.__version__ é TorchVersion (subclasse de str) e o
        # SafeDumper do yaml não a representa — round-trip json(default=str) limpa
        # TODOS os tipos exóticos do pin_libs/cfg antes do dump.
        yaml.safe_dump(
            json.loads(json.dumps(cfg_artefato, default=str, ensure_ascii=False)),
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    aval = trainer.evaluate()  # load_best_model_at_end → métrica do BEST
    return {
        "model_version": cfg.model_version,
        "n_treino": int(len(ds_tr)),
        "n_valid": int(len(ds_va)),
        "f1_macro_validacao": float(aval.get("eval_f1_macro", float("nan"))),
        "epochs_executadas": float(trainer.state.epoch or 0.0),
        "tempo_treino": tempo_treino,
    }


def _gravar_parquet_predicao(df: pd.DataFrame, destino: Path) -> Path:
    """Gravação ATÔMICA do parquet de predição (tmp .part + os.replace com
    retry PermissionError Windows — mold _gravar_cache silver.py:248-272/
    dataset._gravar_parquet_atomico; parquet via pyarrow nas duas pontas é
    seguro no round-trip Windows↔Colab, Pitfall 8/T-04D-05)."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.parent / (destino.name + ".part")
    df.to_parquet(tmp)
    for attempt in range(1, 6):
        try:
            os.replace(tmp, destino)
            return destino
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(min(0.2 * 2 ** (attempt - 1), 1.6))
    return destino  # pragma: no cover


def _prever_em_batches(textos: list, tok, model, max_len: int, batch_size: int):
    """Logits softmaxed por texto (batches com padding dinâmico; device CUDA
    quando disponível). Devolve (probs Nx3-alinhado-ao-modelo, device)."""
    import torch  # lazy — Colab (D-43)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(textos), batch_size):
            lote = textos[i : i + batch_size]
            enc = tok(
                lote,
                truncation=True,
                max_length=int(max_len),
                padding=True,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            probs.append(torch.softmax(logits, dim=-1).cpu())
    return torch.cat(probs), device


def _taxa_truncamento(textos: list, tok, max_len: int) -> float:
    """Taxa REAL de truncamento em tokens (A6): tokeniza SEM truncation e
    conta as sequências acima do teto — o número honesto que vai para o
    metrics.json (o p99 de PALAVRAS do spec era o proxy local)."""
    if not textos:
        return 0.0
    enc = tok(list(textos), add_special_tokens=True)
    acima = sum(1 for ids in enc["input_ids"] if len(ids) > int(max_len))
    return float(acima) / float(len(textos))


def _probs_para_colunas(probs_modelo, id2label_modelo: dict) -> list:
    """Reordena as colunas de probabilidade do modelo para a ordem LABELS —
    mapeando o id2label REAL do modelo (lido do config) para as classes pt.
    Rótulo do modelo fora do mapa EN→PT → ValueError LOUD (nunca coluna
    trocada em silêncio)."""
    indices = {}
    for idx, nome_en in id2label_modelo.items():
        alvo = MAPA_ZEROSHOT_EN_PT.get(str(nome_en).lower())
        if alvo is None:
            raise ValueError(
                f"rótulo '{nome_en}' do modelo pré-treinado fora do mapa "
                f"{MAPA_ZEROSHOT_EN_PT} — registre o mapa real do modelo no "
                "log da célula e estenda MAPA_ZEROSHOT_EN_PT; nunca alinhar "
                "por posição sem conferir (Pitfall 2)"
            )
        indices[alvo] = int(idx)
    colunas = []
    for c in LABELS:
        colunas.append(probs_modelo[:, indices[c]])
    return colunas


def _escopo_com_classe(gold: pd.DataFrame, nome: str) -> pd.DataFrame:
    """Escopo do degrau sobre o gold: SOMENTE as linhas COM classe
    (`label ∈ LABELS` — sem_classe/nao_pontuável nunca pontuam, D-20/D-21);
    o parquet de predição sai com o MESMO escopo do ladder (as 687 com
    classe do gold congelado — contrato de comparabilidade, RESEARCH
    Pattern 5). Vazio após o filtro → ValueError (nunca parquet de 0 linhas
    em silêncio)."""
    if "label" in gold.columns:
        gold = gold[gold["label"].isin(LABELS)]
    if gold.empty:
        raise ValueError(
            f"{nome}: nenhuma linha com classe no gold de entrada — sem_classe "
            "nunca pontua (D-20/D-21) e o escopo do ladder é o gold COM "
            "classe; confira o parquet (coluna 'label' presente e preenchida)"
        )
    return gold


def inferir_gold(
    artefato_dir,
    gold_parquet_in_colab,
    saida_parquet,
    batch_size: int = 32,
) -> dict:
    """Inferência do FINE-TUNADO sobre o gold (Colab, D-43): tokeniza o
    texto MARCADO do gold com a MESMA marcar_span do treino (dataset.py —
    o mesmo mecanismo de resolução por menção do PIPE-06), truncation no
    max_len do artefato, softmax → argmax. Grava o schema mínimo do ladder
    (mention_id, pred, prob_<classe>) — NUNCA author_hash/texto cru
    (T-04D-04). Devolve contagens + taxa_truncamento para o metrics.json.

    O id2label do artefato é CONFERIDO contra LABELS antes de predizer —
    permutação de config é o bug silencioso que inverte a matriz (Pitfall 2).
    """
    import torch  # noqa: F401 — lazy (Colab); device resolvido nos batches
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    artefato_dir = Path(artefato_dir)
    cfg_art = yaml.safe_load(
        (artefato_dir / "config.yaml").read_text(encoding="utf-8")
    )
    max_len = int(cfg_art["max_len"])
    id2label_artefato = {
        int(k): str(v) for k, v in (cfg_art.get("id2label") or {}).items()
    }
    if id2label_artefato and id2label_artefato != {
        int(k): str(v) for k, v in id2label().items()
    }:
        raise ValueError(
            f"id2label do artefato diverge de LABELS: "
            f"{cfg_art.get('id2label')} != {id2label()} — artefato fora do "
            "pin do projeto (Pitfall 2); não predizer"
        )

    gold = pd.read_parquet(gold_parquet_in_colab)
    ausentes = [
        c for c in ("mention_id", "text_original", "spans") if c not in gold.columns
    ]
    if ausentes:
        raise ValueError(
            f"gold parquet sem colunas obrigatórias {ausentes}: "
            f"{gold_parquet_in_colab} — o fine-tunado consome o MESMO formato "
            "span-marcado do treino (marcar_span)"
        )
    gold = _escopo_com_classe(gold, "inferir_gold")
    textos = [
        marcar_span(t, s)
        for t, s in zip(gold["text_original"], gold["spans"])
    ]
    tok = AutoTokenizer.from_pretrained(str(artefato_dir), do_lower_case=False)
    model = AutoModelForSequenceClassification.from_pretrained(str(artefato_dir))
    id2label_modelo = {
        int(k): str(v) for k, v in model.config.id2label.items()
    }
    if id2label_modelo != {int(k): str(v) for k, v in id2label().items()}:
        raise ValueError(
            f"id2label do modelo diverge de LABELS: {id2label_modelo} != "
            f"{id2label()} — permutação silenciosa de matriz (Pitfall 2); "
            "não predizer"
        )

    taxa = _taxa_truncamento(textos, tok, max_len)
    probs, device = _prever_em_batches(textos, tok, model, max_len, batch_size)
    argmax = probs.argmax(dim=-1).tolist()
    preds = [LABELS[i] for i in argmax]

    saida = pd.DataFrame(
        {
            "mention_id": gold["mention_id"].astype(str),
            "pred": preds,
            **{
                f"prob_{c}": probs[:, i].numpy()
                for i, c in enumerate(LABELS)
            },
        }
    )
    destino = _gravar_parquet_predicao(saida, Path(saida_parquet))
    return {
        "n": int(len(saida)),
        "taxa_truncamento": taxa,
        "distribuicao": {c: preds.count(c) for c in LABELS},
        "device": device,
        "saida": str(destino),
    }


def inferir_zeroshot_pre_treinado(
    nome_modelo_escolhido,
    gold_parquet_in_colab,
    saida_parquet,
    max_len: int = 128,
    batch_size: int = 32,
) -> dict:
    """Degrau 2 do ladder (RIGOR-07) — o pré-treinado ESCOLHIDO no gate
    D-44 (§DECIDIDO do fase4-gate-d44-ladder.md: cardiffnlp) sobre o gold,
    na MESMA sessão Colab do treino (D-43 — torch/transformers não entram no
    lock; leitura registrada no pacote D-44, Pitfall 9).

    Texto CRU (text_original, SEM marcadores — o degrau é independente do
    span; limitação declarada no pacote). O id2label REAL do modelo é lido
    do config NO MOMENTO e mapeado EN→PT (0=negative→negativo, 1=neutral→
    neutro, 2=positive→positivo; para o lxyuan o mapa equivalente é lido da
    mesma forma) — o mapeamento é devolvido para o log da célula. MESMO
    schema de saída do inferir_gold (mention_id, pred, prob_<classe>;
    T-04D-04).
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    gold = pd.read_parquet(gold_parquet_in_colab)
    if "text_original" not in gold.columns or "mention_id" not in gold.columns:
        raise ValueError(
            f"gold parquet sem mention_id/text_original: "
            f"{gold_parquet_in_colab} — o degrau zero-shot consome texto CRU "
            "(sem marcadores — degrau independente, limitação declarada)"
        )
    gold = _escopo_com_classe(gold, "inferir_zeroshot_pre_treinado")
    textos = [str(t) for t in gold["text_original"]]
    tok = AutoTokenizer.from_pretrained(nome_modelo_escolhido)
    model = AutoModelForSequenceClassification.from_pretrained(
        nome_modelo_escolhido
    )
    id2label_modelo = {
        int(k): str(v) for k, v in model.config.id2label.items()
    }

    taxa = _taxa_truncamento(textos, tok, max_len)
    probs_modelo, device = _prever_em_batches(
        textos, tok, model, max_len, batch_size
    )
    # probs_modelo segue TENSOR — _probs_para_colunas só fatia colunas
    # [:, idx] (funciona igual em numpy/torch); converter p/ numpy AQUI
    # quebrava o torch.stack abaixo com numpy.ndarray (bug A3 ao vivo — o
    # degrau 2 rodou pela primeira vez no 04-05, run local; nunca exercitado
    # pelo smoke do 04-04, que cobriu só run_training+inferir_gold)
    colunas = _probs_para_colunas(probs_modelo, id2label_modelo)
    import torch  # lazy — stacking das colunas reordenadas (Colab)

    probs = torch.stack(colunas, dim=-1)
    preds = [LABELS[i] for i in probs.argmax(dim=-1).tolist()]

    saida = pd.DataFrame(
        {
            "mention_id": gold["mention_id"].astype(str),
            "pred": preds,
            **{f"prob_{c}": probs[:, i].numpy() for i, c in enumerate(LABELS)},
        }
    )
    destino = _gravar_parquet_predicao(saida, Path(saida_parquet))
    return {
        "n": int(len(saida)),
        "taxa_truncamento": taxa,
        "distribuicao": {c: preds.count(c) for c in LABELS},
        "mapa_id2label": id2label_modelo,  # registrado no log da célula
        "device": device,
        "saida": str(destino),
    }
