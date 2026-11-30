"""Métricas de concordância κ + gate do anotador (RIGOR-04 — 03-04).

Análogos (mold 03-PATTERNS): `src/termometro/audit/funnel.py` (relatório JSON
auditável com identidade AFIRMADA antes de gravar — T-02C-01: relatório que
não fecha não é gravado) + `audit/pilot_yield.py` (gate de limiar com
veredito embutido no relatório — mold pilot_yield).

Contratos:
- κ global = `sklearn.cohen_kappa_score(y1, y2)` UNWEIGHTED (classes
  nominais, não ordinais — D-26: positivo/neutro/negativo não têm ordem de
  severidade; coerência com a escolha do AI-SPEC §3).
- κ POR CLASSE = binarização EXPLÍCITA one-vs-rest (RESEARCH Pattern 3):
  `[a == c for a in y1]` vs `[b == c for b in y2]` — inequívoca e testável
  com vetores sintéticos de κ conhecido; devolve dict na ordem FIXA
  (positivo, neutro, negativo) — estável entre re-execuções e auditável.
  κ só global esconde a classe que falha (RIGOR-04: o gate é POR CLASSE).
- Gate NaN-safe POR CONSTRUÇÃO (RESEARCH Pitfall 3 / AI-SPEC §3 Pitfall 5):
  `cohen_kappa_score` devolve NaN (com UndefinedMetricWarning) quando uma
  classe está ausente num dos lados — caso real: LLM que nunca diz
  "negativo" em amostra pequena. O veredito usa `not (kappa >= GATE_KAPPA)`
  — NUNCA `kappa < GATE_KAPPA`, que com NaN é False e passaria
  silenciosamente. κ NaN é FALHA por definição (RIGOR-04).
- `kappa_report` alinha os pares por mention_id ANTES da métrica (κ é
  independente da ordem das linhas, mas `cohen_kappa_score` compara posição
  a posição — o alinhamento é quem garante que os dois lados comparam a
  MESMA menção, T-03D-03), AFIRMA n(lado A) == n(lado B) == n pares
  (violação → ValueError e NENHUM arquivo gravado) e grava
  `logs/audit/kappa-<nome>-<model_id>@<prompt_version>.json` — anti-clobber
  por tupla qualificada: tentativas de re-piloto nunca se sobrescrevem e o
  κ antigo fica como comparação (T-03D-02). O relatório carrega κ global,
  κ por classe, n por classe AO LADO de cada valor, limiar, veredito, a
  tupla (model_id + prompt_version — o κ mede o anotador de produção) e o
  hash SHA-256 do template do prompt (D-30 para o intra, que passa tupla
  None e grava `kappa-intra.json`).

Este módulo é Puro cálculo + I/O de relatório: NENHUMA chamada de rede,
NENHUM segredo (nada do Settings passa por aqui).
"""

import os

# Pitfall 6 (Windows cp1252 corrompe emoji/acento): garantir UTF-8 no processo
# inteiro, no import do módulo — antes de qualquer open()/print() downstream.
os.environ.setdefault("PYTHONUTF8", "1")

import json  # noqa: E402  (após o setdefault de PYTHONUTF8)
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from sklearn.metrics import cohen_kappa_score  # noqa: E402

# Limiar do gate RIGOR-04 (D-35): κ por classe >= 0.75 aprova o anotador —
# NaN reprova (ver gate_aprovado). A constante vive NO MÓDULO (mold
# pilot_yield.MIN_MENTION_RATE) — quem decide a partir dela é o DONO (D-35),
# nunca o gate sozinho.
GATE_KAPPA = 0.75

# Ordem FIXA das classes (D-26, congelada dentro do prompt_version) — a
# MESMA do prompt do anotador; mudar a ordem aqui desalinha o relatório.
CLASSES = ("positivo", "neutro", "negativo")

# Limitação DÉCLARADA do κ intra-rater (D-30 — RIGOR-03, 03-06): projeto com
# UM anotador; o κ honesto é o intra (test-retest), nunca o inter-anotador
# textbook. Fontes: McHugh (2012), Int J Nurs Stud — referência padrão do κ;
# Abercrombie et al. (2023) — κ intra-anotador em projetos de anotação
# individual de NLP. Gravada em kappa-intra.json e citada no relatório da fase.
LIMITACAO_INTRA = (
    "projeto individual; κ intra-anotador (test-retest) — "
    "McHugh 2012; Abercrombie et al. 2023"
)


def kappa_global(y1, y2) -> float:
    """κ de Cohen global entre os dois lados — unweighted (classes nominais).

    Unweighted POR CONTRATO: as 3 classes de D-26 são nominais; penalizar
    mais "positivo vs negativo" que "positivo vs neutro" seria inventar
    ordinação que as diretrizes não têm.
    """
    return float(cohen_kappa_score(list(y1), list(y2)))


def kappa_por_classe(y1, y2, classes=CLASSES) -> dict:
    """κ one-vs-rest POR CLASSE com binarização EXPLÍCITA (RESEARCH Pattern 3).

    Para cada classe c: `cohen_kappa_score([a == c ...], [b == c ...])` —
    binarização inequívoca e testável, sem depender da semântica implícita
    de `labels=` (RESEARCH A6). Devolve dict na ordem FIXA de `classes`.

    Classe ausente num dos lados → NaN EXPLÍCITO: a presença de `c` nos dois
    lados é checada ANTES da chamada (o sklearn 1.9.1 devolveria 0.0 — "sem
    discriminação" — com UndefinedMetricWarning, um número que parece
    definido mas não mede nada de útil quando o lado nem usa a classe; NaN
    é a representação honesta de "indefinido" e o gate REPROVA — RESEARCH
    Pitfall 3 / AI-SPEC §3 Pitfall 5). O caso de κ indefinido do próprio
    sklearn (concordância perfeita com um único rótulo comum) segue NaN do
    sklearn — também reprova. Nunca silenciar nem preencher.
    """
    y1, y2 = list(y1), list(y2)
    out = {}
    for c in classes:
        if not any(a == c for a in y1) or not any(b == c for b in y2):
            out[c] = float("nan")
            continue
        out[c] = float(
            cohen_kappa_score([a == c for a in y1], [b == c for b in y2])
        )
    return out


def n_por_classe(y1, y2, classes=CLASSES) -> dict:
    """Suporte de cada classe em CADA lado — todo κ impresso/carregado no
    JSON carrega seu n ao lado (AI-SPEC D1: relatório sem n por classe
    reprova). Chaves: lado_a / lado_b (no piloto: gold / silver)."""
    y1, y2 = list(y1), list(y2)
    return {
        c: {
            "lado_a": sum(1 for a in y1 if a == c),
            "lado_b": sum(1 for b in y2 if b == c),
        }
        for c in classes
    }


def gate_aprovado(kappa_por_classe_dict: dict) -> bool:
    """Veredito do gate RIGOR-04 — NaN-safe POR CONSTRUÇÃO.

    Escrito como `not (kappa >= GATE_KAPPA)` (nunca `kappa < GATE_KAPPA`):
    `nan >= 0.75` é False → `not False` → REPROVA. O padrão proibido
    (`nan < 0.75` → False → passaria) aprovaria um anotador com classe
    colapsada silenciosamente — exatamente a ameaça T-03D-01. Testado com
    o caso NaN pinado em tests/test_kappa.py.
    """
    for _classe, k in kappa_por_classe_dict.items():
        if not (k >= GATE_KAPPA):  # NaN cai aqui — reprova (nunca k < limiar)
            return False
    return True


def kappa_report(
    nome: str,
    pares: list,
    tupla: dict | None,
    hash_template: str,
    paths,
    alinhamento: dict | None = None,
    extras: dict | None = None,
) -> dict:
    """Relatório κ auditável com identidade AFIRMADA antes de gravar (T-02C-01).

    `pares`: lista de dicts {"mention_id", "lado_a", "lado_b"} — alinhada
    por mention_id (ordem estável entre re-execuções) antes de qualquer
    métrica. AFIRMAÇÕES antes de gravar (violação → ValueError e NENHUM
    arquivo no disco): pares não vazio; mention_id sem duplicata (join
    desalinhado fabricaria concordância — T-03D-03); NENHUM lado sem
    rótulo (n(lado A) == n(lado B) == n pares).

    `extras`: campos ADICIONAIS do relatório (03-06: o intra carrega
    `intervalo_dias`, `limitacao` e `avisos` no topo do JSON — RIGOR-03),
    mesclados ANTES da gravação para o arquivo ser a única verdade. O caller
    é responsável pelo conteúdo; chaves do relatório base não são sobrescritas
    aqui por acidente — extras com chave de base é bug de caller.

    Grava `logs/audit/kappa-<nome>-<model_id>@<prompt_version>.json`
    (tupla presente — piloto) ou `kappa-<nome>.json` (tupla None — intra).
    O nome do arquivo qualifica a TENTATIVA: re-piloto com tupla nova nunca
    sobrescreve o κ antigo, que fica como comparação no pacote D-35
    (T-03D-02). Devolve o relatório gravado (com o caminho em "relatorio").
    """
    if not pares:
        raise ValueError(
            "kappa_report: nenhum par avaliável (join vazio) — κ de vetor "
            "vazio não existe; verifique o alinhamento gold×silver antes "
            "de reportar"
        )
    alinhados = sorted(pares, key=lambda p: str(p.get("mention_id")))
    ids = [str(p.get("mention_id")) for p in alinhados]
    if len(ids) != len(set(ids)):
        duplicados = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(
            f"kappa_report: mention_id duplicado no join ({duplicados[:5]}…) "
            "— alinhamento por mention_id violado: comparar posição a "
            "posição exigiria pares 1:1; relatório que não alinha não é "
            "gravado (T-03D-03)"
        )
    faltando = [
        str(p.get("mention_id"))
        for p in alinhados
        if not p.get("lado_a") or not p.get("lado_b")
    ]
    if faltando:
        raise ValueError(
            f"kappa_report: alinhamento de pares incompleto — n(lado A) != "
            f"n(lado B): {len(faltando)} par(es) sem rótulo num dos lados "
            f"({faltando[:5]}…); menção sem os dois lados é contada e "
            "reportada, nunca descartada silenciosamente"
        )
    y1 = [str(p["lado_a"]) for p in alinhados]
    y2 = [str(p["lado_b"]) for p in alinhados]
    kc = kappa_por_classe(y1, y2)
    report = {
        "nome": nome,
        "gerado_em": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tupla": tupla,
        "template_sha256": hash_template,
        "n_pares": len(alinhados),
        "kappa_global": kappa_global(y1, y2),
        "kappa_por_classe": kc,  # NaN é gravado como NaN — honesto, nunca 0
        "n_por_classe": n_por_classe(y1, y2),
        "limiar": GATE_KAPPA,
        "passou": gate_aprovado(kc),
    }
    if alinhamento is not None:
        report["alinhamento"] = alinhamento
    if extras:
        for chave in extras:
            if chave in report:
                raise ValueError(
                    f"kappa_report: extra '{chave}' colide com campo base do "
                    "relatório — extras é para campos ADICIONAIS do caller "
                    "(03-06: intervalo_dias/limitacao/avisos), nunca override"
                )
        report.update(extras)
    report_dir = Path(paths.logs_cost).parent / "audit"
    report_dir.mkdir(parents=True, exist_ok=True)
    if tupla:
        sufixo = (
            f"{str(tupla.get('model_id', '')).replace('/', '-')}"
            f"@{tupla.get('prompt_version', '')}"
        )
        report_path = report_dir / f"kappa-{nome}-{sufixo}.json"
    else:
        report_path = report_dir / f"kappa-{nome}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    try:
        report["relatorio"] = report_path.relative_to(Path(paths.root)).as_posix()
    except ValueError:  # pragma: no cover — paths fora do root (testes)
        report["relatorio"] = str(report_path)
    return report
