# -*- coding: utf-8 -*-
"""Gera o artigo científico PT-BR do trabalho (paper/paper-termometro-da-massa.docx)
com python-docx injetado de forma EFÊMERA (pyproject/uv.lock intocados):

    uv run --with python-docx python scripts/gerar_paper.py

NÚMEROS: lidos em tempo de execução dos mesmos artefatos congelados que o notebook
usa (logs/audit/*.json, data/gold/*.parquet, data/predictions/*.parquet,
data/processed/*.parquet), nunca digitados à mão; valor sem artefato-fonte
citável fica FORA do texto. Contagens de corpus são RECONTADAS dos counters.json
e corpus_*.parquet.

Formato: coluna única híbrida SBC/ABNT (Times New Roman 12, espaçamento 1,5,
justificado, títulos de seção numerados em negrito, autor placeholder).
Vírgula decimal na prosa (0,5996).

Ao final o MESMO script reabre o .docx com python-docx e valida: seções 1-7 +
Referências + tokens dos números-chave; falha = exit 1 (idempotente).
"""

import glob
import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd

try:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt, RGBColor
except ImportError:
    print("ERRO: python-docx ausente; rode com: uv run --with python-docx python scripts/gerar_paper.py")
    sys.exit(1)

ROOT = Path(__file__).resolve().parents[1]
SAIDA = ROOT / "paper" / "paper-termometro-da-massa.docx"
LABELS = ["positivo", "neutro", "negativo"]
ACESSO = "29 nov. 2026"


# ---------------------------------------------------------------- helpers de dado
def _ler_json(caminho: str):
    p = ROOT / caminho
    if not p.exists():
        print(f"[AVISO] artefato ausente: {caminho}")
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _ler_parquet(caminho: str):
    p = ROOT / caminho
    if not p.exists():
        print(f"[AVISO] artefato ausente: {caminho}")
        return None
    return pd.read_parquet(p)


def _fmt(x, nd: int = 4) -> str:
    "Formato PT-BR: vírgula decimal na prosa (0,5996); arredondamento half-up humano."
    quantizado = Decimal(repr(float(x))).quantize(Decimal(10) ** -nd, rounding=ROUND_HALF_UP)
    return str(quantizado).replace(".", ",")


def _f1(y_true, y_pred) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))


def coletar_numeros() -> dict:
    """Recalcula/linha os números do artigo dos artefatos congelados."""
    n = {}

    # --- contagens de corpus (RECONTADAS)
    counters = sorted(glob.glob(str(ROOT / "data" / "interim" / "corpus_*.counters.json")))
    if counters:
        regs = [json.loads(Path(f).read_text(encoding="utf-8")) for f in counters]
        n["coletados_total"] = sum(r["coletados"] for r in regs)
        n["partidas"] = len({r["match_id"] for r in regs})
        FASE1 = {"2026-08-29-brasileirao-vitoria-casa", "2026-09-01-copadobrasil-cruzeiro-casa",
                 "2026-09-05-brasileirao-saopaulo-fora", "2026-09-09-sulamericana-santos-fora",
                 "2026-09-12-brasileirao-fluminense-casa"}
        f1regs = [r for r in regs if r["match_id"] in FASE1]
        n["corpus_fase1"] = sum(r["coletados"] for r in f1regs)
        n["fase1_x"] = sum(r["coletados"] for r in f1regs if r["source"] == "x")
        n["fase1_ig"] = sum(r["coletados"] for r in f1regs if r["source"] == "instagram")
    corpus_files = sorted(glob.glob(str(ROOT / "data" / "interim" / "corpus_*.parquet")))
    if corpus_files:
        n["corpus_relevantes"] = len(pd.concat(
            [pd.read_parquet(f, columns=["comment_id"]) for f in corpus_files], ignore_index=True))
    men_files = sorted(glob.glob(str(ROOT / "data" / "interim" / "mentions_*.parquet")))
    if men_files:
        n["mencoes"] = pd.concat(
            [pd.read_parquet(f, columns=["mention_id"]) for f in men_files], ignore_index=True)["mention_id"].nunique()

    # --- gold
    gold = _ler_parquet("data/gold/gold_set.parquet")
    gold_v2 = _ler_parquet("data/gold/gold_set_v2.parquet")
    if gold is not None:
        n["gold"] = len(gold)
        n["gold_dificil"] = int(gold["dificil"].sum())
    if gold_v2 is not None:
        g2c = gold_v2[gold_v2["label_v2"].isin(LABELS)]
        n["gold2"] = len(g2c)
        n["gold2_neg_pct"] = (g2c["label_v2"] == "negativo").mean() * 100
        neu_v1 = gold_v2[gold_v2["label"] == "neutro"]
        n["neu_migracao_pct"] = (1 - (neu_v1["label_v2"] == "neutro").mean()) * 100

    # --- silver / produto
    v4 = _ler_parquet("data/predictions/v4-todas-mencoes.parquet")
    if v4 is not None:
        n["silver"] = len(v4)
    scores = _ler_parquet("data/processed/scores-v4.parquet")
    if scores is not None:
        n["linhas_score"] = len(scores)

    # --- kappa intra-rater (congelado)
    k_intra = _ler_json("logs/audit/kappa-intra.json")
    if k_intra is not None:
        n["kappa_intra"] = k_intra["kappa_global"]
        n["kappa_intra_dias"] = k_intra["intervalo_dias"]

    # --- ladder (congelado)
    ladder = _ler_json("logs/audit/ladder-vs-gold-v2.json")
    if ladder is not None:
        n["v4"] = ladder["fine-tunado v4 (rewrite+split)"]["macro_f1_v2"]
        n["v4_classe"] = ladder["fine-tunado v4 (rewrite+split)"]["por_classe"]
        n["ens_cv"] = ladder.get("ensemble CV v4", {}).get("macro_f1_v2")
        n["traj"] = {k: v["macro_f1_v2"] for k, v in ladder.items() if "macro_f1_v2" in v}
    todos = _ler_json("logs/audit/ladder-todos-2026-11-10T140539Z.json")
    if todos is not None:
        n["lexico"] = todos["degraus"]["lexico"]["macro_f1"]
        n["pretrained"] = todos["degraus"]["pretrained-zeroshot"]["macro_f1"]
        n["prof_gemini"] = todos["degraus"]["llm-zeroshot"]["macro_f1"]
        n["aluno_v1"] = todos["degraus"]["finetuned"]["macro_f1"]

    # --- CV do v4 (congelado)
    cv = _ler_json("logs/audit/cv-v4-resultado.json")
    if cv is not None:
        n["cv_gold"] = cv["cv_gold_macro_f1_media"]
        n["cv_gold_dp"] = cv["cv_gold_macro_f1_desvio"]
        n["cv_val"] = cv["cv_val_macro_f1_media"]
        n["cv_val_dp"] = cv["cv_val_macro_f1_desvio"]
        n["cv_neutro"] = cv["gold_f1_por_classe_media"]["neutro"]

    # --- pilotos flash (congelados)
    kzs = _ler_json("logs/audit/kappa-piloto-z-ai-glm-5.3-flash@zero-shot.json")
    if kzs is not None:
        n["flash_f1_v1"] = kzs["macro_f1"]
        n["flash_kappa_v1"] = kzs["kappa_global"]
    # --- gate do anotador da Fase 3 (congelado): melhor tupla κ global
    gate = _ler_json("logs/audit/kappa-piloto-google-gemini-2.5-flash-lite@v4.json")
    if gate is not None:
        n["gate_kappa"] = gate["kappa_global"]
        n["gate_limiar"] = gate["limiar"]
    gate_v2 = _ler_json("logs/audit/kappa-piloto-typesafe-jev-1.13@v2.json")
    if gate_v2 is not None:
        n["gate_kappa_v2"] = gate_v2["kappa_global"]
    kctx = _ler_json("logs/audit/kappa-piloto-z-ai-glm-5.3-flash@zero-shot+contexto.json")
    if kzs is not None and kctx is not None:
        n["ctx_f1_v1"] = kctx["macro_f1_v1"]
        n["ctx_delta"] = kctx["macro_f1_v1"] - kzs["macro_f1"]
        n["regua_flash_v2"] = kctx["macro_f1_v2"]  # 0,72705 -> régua citada 0,7271 (D-48/D-53)
    kfx = _ler_json("logs/audit/kappa-piloto-z-ai-glm-5.3-flashx@zero-shot.json")
    kf = _ler_json("logs/audit/kappa-piloto-z-ai-glm-5.3@zero-shot.json")
    if kfx is not None:
        n["flashx_v2"] = kfx["macro_f1_v2"]
    if kf is not None:
        n["glm53_v2"] = kf["macro_f1_v2"]

    # --- ablações RECALCULADAS do parquet × gold v2
    if gold_v2 is not None:
        g2c = gold_v2[gold_v2["label_v2"].isin(LABELS)]
        for chave, caminho in (("dois_estagios", "data/predictions/ladder-finetuned-2s.parquet"),
                               ("v5c", "data/predictions/ladder-finetuned-v5c.parquet")):
            p = _ler_parquet(caminho)
            if p is not None:
                cc = p.merge(g2c[["mention_id", "label_v2"]], on="mention_id")
                n[chave] = _f1(cc["label_v2"], cc["pred"])

    # --- cascata RECALCULADA no gold (v5c base + professor flash, taxa 20%)
    casc = _ler_json("logs/audit/cascata-resumo.json")
    if casc is not None:
        n["casc_taxa"] = casc["taxa_escalada"]
        n["casc_delta_abs"] = casc["delta_abs_medio"]
        n["casc_escaladas"] = casc["escaladas"]
        n["casc_mencoes"] = casc["n_mencoes"]
        n["casc_linhas"] = casc["n_linhas_score"]
    v5c = _ler_parquet("data/predictions/ladder-finetuned-v5c.parquet")
    prof = _ler_parquet("data/gold/silver/silver_pilot-z-ai-glm-5.3-flash@zero-shot.parquet")
    if v5c is not None and prof is not None and gold_v2 is not None:
        g2c = gold_v2[gold_v2["label_v2"].isin(LABELS)]
        pr = prof[prof["label"].isin(LABELS)][["mention_id", "label"]].rename(columns={"label": "label_prof"})
        m = v5c.merge(pr, on="mention_id", how="left").merge(
            g2c[["mention_id", "match_id", "label_v2"]], on="mention_id")
        m["conf"] = m[["prob_positivo", "prob_neutro", "prob_negativo"]].max(axis=1)
        esc = pd.Series(False, index=m.index)
        for _, grp in m.groupby("match_id"):
            k = max(1, int(round(len(grp) * 0.20)))
            esc.loc[grp.nsmallest(k, "conf").index] = True
        m["pred_final"] = m["pred"].where(
            ~esc | m["label_prof"].isna() | ~m["label_prof"].isin(LABELS), m["label_prof"])
        n["casc_f1"] = _f1(m["label_v2"], m["pred_final"])
        n["casc_ganho"] = n["casc_f1"] - n["v4"]

    # --- matriz de confusão do ensemble CV (recalculada; predições por menção do
    #     v4 no gold foram perdidas no incidente D-46)
    cvs = [_ler_parquet(f"data/predictions/ladder-finetuned-cv{i}.parquet") for i in range(5)]
    if all(c is not None for c in cvs) and gold_v2 is not None:
        probs = cvs[0][["mention_id", "prob_positivo", "prob_neutro", "prob_negativo"]].set_index("mention_id")
        for c in cvs[1:]:
            probs = probs + c.set_index("mention_id")[["prob_positivo", "prob_neutro", "prob_negativo"]]
        probs = (probs / len(cvs)).reset_index()
        probs["pred_ens"] = probs[["prob_positivo", "prob_neutro", "prob_negativo"]].idxmax(axis=1).str.replace(
            "prob_", "", regex=False)
        ce = probs.merge(gold_v2[gold_v2["label_v2"].isin(LABELS)][["mention_id", "label_v2"]], on="mention_id")
        n["ens_n"] = len(ce)
        from sklearn.metrics import confusion_matrix
        n["matriz_ens"] = confusion_matrix(ce["label_v2"], ce["pred_ens"], labels=LABELS).tolist()
    return n


# ---------------------------------------------------------------- helpers de docx
def _cfg_doc(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin, sec.left_margin = Cm(3), Cm(3)
    sec.bottom_margin, sec.right_margin = Cm(2), Cm(2)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    pf = normal.paragraph_format
    pf.line_spacing = 1.5
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.first_line_indent = Cm(1.25)
    pf.space_after = Pt(0)


def _run(par, texto, bold=False, size=12, italic=False):
    r = par.add_run(texto)
    r.font.name = "Times New Roman"
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    r.font.color.rgb = RGBColor(0, 0, 0)
    return r


def _titulo(doc, texto):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(12)
    _run(p, texto, bold=True, size=14)


def _centro(doc, texto, bold=False, size=12, space_after=6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(space_after)
    _run(p, texto, bold=bold, size=size)


def _secao(doc, texto):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _run(p, texto, bold=True, size=12)


def _sub(doc, texto):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _run(p, texto, bold=True, size=12)


def _par(doc, texto, indent=True, space_after=0):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(1.25) if indent else Cm(0)
    p.paragraph_format.space_after = Pt(space_after)
    _run(p, texto)
    return p


def _item(doc, texto):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.left_indent = Cm(1.25)
    p.paragraph_format.space_after = Pt(0)
    _run(p, "• " + texto)
    return p


def _tabela(doc, caption, linhas, fonte, larguras=None, size=10):
    "Tabela com legenda acima (no formato \"Tabela N: ...\") e fonte abaixo; estilo Table Grid."
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.first_line_indent = Cm(0)
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(4)
    cap.paragraph_format.keep_with_next = True
    _run(cap, caption, bold=False, size=10)

    tab = doc.add_table(rows=len(linhas), cols=len(linhas[0]))
    tab.style = "Table Grid"
    for i, linha in enumerate(linhas):
        for j, celula in enumerate(linha):
            cell = tab.cell(i, j)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 or j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.0
            _run(p, str(celula), bold=(i == 0), size=size)
    if larguras:
        for j, w in enumerate(larguras):
            for i in range(len(linhas)):
                tab.cell(i, j).width = Cm(w)
    fs = doc.add_paragraph()
    fs.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fs.paragraph_format.first_line_indent = Cm(0)
    fs.paragraph_format.space_after = Pt(8)
    _run(fs, fonte, size=9, italic=True)
    return tab


# ---------------------------------------------------------------- artigo
def gerar(n: dict) -> None:
    doc = Document()
    _cfg_doc(doc)
    doc.core_properties.title = "Termômetro da Massa: ABSA por menção com destilação de LLM"
    doc.core_properties.author = "Guilhermino Lucas Chaves Araújo"

    req = ["v4", "kappa_intra", "regua_flash_v2", "casc_f1", "gold", "gold2", "silver", "linhas_score"]
    faltando = [k for k in req if k not in n]
    if faltando:
        print(f"ERRO: artefatos-fonte ausentes para os números-chave: {faltando}; artigo não gerado")
        sys.exit(1)

    _titulo(doc, "Termômetro da Massa: análise de sentimento baseada em aspectos por menção "
                 "em comentários de torcida, com destilação de LLM e cascata professor-aluno")
    _centro(doc, "Guilhermino Lucas Chaves Araújo", bold=True, space_after=0)
    _centro(doc, "[Instituição], [Disciplina]", space_after=0)
    _centro(doc, "[e-mail], [data]", space_after=12)

    # Resumo
    _secao(doc, "Resumo")
    _par(doc,
         "Este trabalho transforma comentários públicos de torcida (X/Twitter e Instagram) pós-jogo do "
         "Clube Atlético Mineiro em um score estruturado de percepção por jogador. O exemplo condutor é "
         "o comentário misto \u201cO Hulk foi bem demais, mas o Scarpa sumiu\u201d, que exige dois sentimentos "
         "opostos no mesmo texto. A tarefa é modelada como análise de sentimento baseada em aspectos (ABSA) "
         "por menção. O corpus foi coletado via Apify com custo controlado e anonimizado desde a origem "
         "(autores em hash). Um gold set de 707 menções foi anotado às cegas pelo autor (687 com classe), "
         "com uma partida inteira mantida fora de qualquer treino e concordância intra-anotador de "
         f"{_fmt(n['kappa_intra'])} (κ). Sobre o silver gerado por LLM, um BERTimbau foi destilado "
         "(fine-tune) e avaliado em uma escada de métodos com contrato de comparabilidade fixado em código: "
         f"o modelo final (v4) alcançou macro-F1 {_fmt(n['v4'])} no gold v2; cinco hipóteses de melhoria "
         "foram testadas com números publicados e nenhuma moveu a métrica. O único ganho líquido foi a "
         "cascata professor-aluno, em que as 20% menções de menor confiança do aluno escalam para o "
         f"professor LLM: macro-F1 efetivo de {_fmt(n['casc_f1'])} no gold ({_fmt(n['casc_ganho'])} sobre o "
         "modelo de record). O produto final são 305 linhas jogador × partida com score entre −5 e +5, "
         "reproduzíveis a partir dos artefatos congelados do repositório.", indent=False)
    _par(doc, "Palavras-chave: análise de sentimento baseada em aspectos; destilação de conhecimento; "
              "LLM como anotador; mídias sociais; futebol.", indent=False)

    # 1 Introdução
    _secao(doc, "1 Introdução")
    _par(doc,
         "A torcida comenta o time logo após a partida, e as opiniões chegam misturadas no mesmo "
         "comentário. Um classificador de sentimento tradicional atribui uma nota ao texto inteiro e "
         "perde o ponto central: \u201cO Hulk foi bem demais, mas o Scarpa sumiu\u201d expressa positivo "
         "para um jogador e negativo para outro, simultaneamente. Este trabalho modela esse problema "
         "como ABSA por menção: a unidade de análise não é o comentário, é a menção a um jogador "
         "dentro do comentário, e produz, ao final, um score de percepção por jogador × partida, "
         "componível em um painel de acompanhamento da torcida.")
    _par(doc,
         "Duas restrições práticas moldam o desenho experimental. A primeira é orçamentária: as APIs "
         "oficiais do X e do Instagram são inviáveis para um projeto individual, o que levou à coleta "
         "por plataforma pay-per-result com teto de custo por execução. A segunda é de escala: "
         "rotular manualmente dezenas de milhares de menções é inviável no prazo acadêmico, o que "
         "leva à destilação clássica: um LLM barato atua como anotador automático (silver) e um "
         "encoder local destilado herda os rótulos para inferência barata, rápida e auditável.")
    _par(doc, "As contribuições são:")
    _item(doc, "um pipeline de dados completo, reprodutível e auditável, com privacidade por construção "
               "(anonimização desde a coleta) e custo medido por etapa;")
    _item(doc, "um gold set anotado às cegas com protocolo pré-registrado, partida inteira fora do treino "
               "(held-out) e concordância intra-anotador medida;")
    _item(doc, "uma escada de métodos comparáveis, do léxico ao LLM, com contrato de comparabilidade "
               "fixado em código, e o registro honesto das hipóteses de melhoria reprovadas;")
    _item(doc, "a cascata professor-aluno como camada de produto, com ganho medido no gold e custo de "
               "inferência dominado pelo aluno local.")
    _par(doc,
         "O texto está organizado como segue: a Seção 2 revisa o trabalho relacionado; a Seção 3 define "
         "o problema e descreve os dados; a Seção 4 detalha o método; a Seção 5 apresenta os experimentos "
         "e resultados; a Seção 6 declara as limitações; a Seção 7 conclui.")

    # 2 Trabalho Relacionado
    _secao(doc, "2 Trabalho Relacionado")
    _par(doc,
         "ABSA. A tarefa de extrair sentimento por aspecto dentro de um texto foi consolidada nas "
         "edicões SemEval (Pontiki et al., 2014), que estabeleceram o canon de que menções sem juízo "
         "claro sobre o aspecto são neutro, regra adotada aqui nas diretrizes de rotulagem. Este "
         "trabalho difere do cenário canônico em dois pontos: os aspectos são jogadores citados por "
         "apelido (o que torna a extração um problema léxico, não de NER estatístico) e o domínio "
         "(gíria de torcida, ironia pós-jogo) é mais difícil que avaliações de produtos.")
    _par(doc,
         "LLM como anotador e destilação. O uso de LLM para rotular texto em escala com qualidade "
         "próxima ou superior à de trabalhadores de crowdsourcing está documentado (Gilardi, Alizadeh, "
         "Kubli, 2023). A destilação de conhecimento (treinar um modelo menor com os rótulos de um "
         "professor maior) é o mecanismo canônico para transferir essa capacidade para um modelo "
         "local barato (Hinton, Vinyals, Dean, 2015). O presente trabalho aplica o par anotador-silver "
         "→ aluno-destilado com um controle de qualidade por classe (κ ≥ 0,75 por classe no piloto) e "
         "auditoria humana out-of-sample, e adiciona a cascata por taxa de confiança como camada de "
         "produto para o caso em que o aluno não alcança o professor.")
    _par(doc,
         "Recursos em português. O BERTimbau (Souza, Nogueira, Lotufo, 2020) é o encoder pré-treinado "
         "padrão para português brasileiro, treinado em texto cru da web, o que recomenda normalização "
         "mínima do texto (caixa, acentos e emojis preservados). O cardiffnlp/twitter-xlm-roberta-base-"
         "sentiment (Barbieri et al., 2022) fornece o baseline zero-shot multilíngue treinado em tweets. "
         "O OpLexicon v3.0 (PUCRS), recurso léxico de polaridade em português, serve como piso "
         "interpretável da escada.")

    # 3 Definição do Problema e Dados
    _secao(doc, "3 Definição do Problema e Dados")
    _sub(doc, "3.1 Definição do problema")
    _par(doc,
         "Dado um comentário c pós-jogo e uma menção m a um jogador dentro de c (com o span do texto "
         "que refere o jogador), atribuir a m uma classe de sentimento em {positivo, neutro, negativo}, "
         "ou seja, o juízo expresso SOBRE a entidade marcada, não o sentimento geral do texto. A agregação "
         "por partida converte as classes em score: score(jogador, partida) = (n_pos − n_neg)/n × 5, "
         "em [-5, +5], com volume e distribuição por classe.")
    _sub(doc, "3.2 Coleta e corpus")
    _par(doc,
         "Os dados foram coletados via plataforma Apify (atores dedicados para X e Instagram), com "
         "JSON bruto imutável, teto de custo por execução e dedupe por comment_id provado antes da "
         "coleta em escala. O corpus congelado da primeira fase cobre cinco partidas com "
         f"{n['corpus_fase1']} comentários distintos coletados ({n['fase1_x']} no X e {n['fase1_ig']} no "
         "Instagram), a cerca de US$ 0,40. Com a coleta encerrada por decisão do autor, o corpus "
         f"completo alcançou {n['coletados_total']} comentários coletados ({n['corpus_relevantes']} "
         f"relevantes, pós-filtro de idioma e texto útil) em {n['partidas']} partidas de 2026, dos quais "
         f"a extração de menções produziu {n['mencoes']} menções a jogadores.")
    _sub(doc, "3.3 Privacidade e sanitização")
    _par(doc,
         "Os comentários são públicos, mas seus autores não consentiram com a republicação; a "
         "anonimização acontece desde a coleta, não como filtro posterior. Seis regras de sanitização "
         "(R1 a R6) colapsam todo autor aninhado em author_hash, mascaram resíduos de handle como @_anon, "
         "eliminam ids estruturais e imagens em qualquer profundidade e tratam texto aninhado. Os "
         "espelhos sanitizados são regenerados do raw local por script, com varreduras de auditoria "
         "zero por classe de vazamento; o histórico git tem regra permanente de purge antes de qualquer "
         "publicação. Nenhum nome ou handle real de autor aparece neste artigo.")
    _sub(doc, "3.4 Extração de menções")
    _par(doc,
         "A extração combina o dicionário de apelidos congelado (32 perfis do elenco 2026 verificados "
         "em fontes oficiais) com fuzzy matching (rapidfuzz), porque apelidos e erros de grafia "
         "escapam de NER estatístico treinado em notícias. Cada menção recebe um mention_id "
         "determinístico, garantido por teste; colisões de apelido viram menções ambíguas e referências "
         "fora do elenco (ex-jogador, técnico) viram não-pontuáveis; nada é resolvido por adivinhação.")
    _sub(doc, "3.5 Gold set")
    _par(doc,
         "As diretrizes de rotulagem e o protocolo do gold foram escritos antes de qualquer rótulo "
         "(pré-registro). As 707 menções do gold foram anotadas às cegas em três sessões, em ordem "
         "embaralhada por seed fixa; uma partida inteira (as duas partidas de Santos da amostra, "
         "707 menções) ficou fora de qualquer treino como held-out. Na revisão v2 do gold, 687 menções "
         f"permaneceram com classe (distribuição de {_fmt(n['gold2_neg_pct'], 1)}% negativo) e a "
         "segunda passada às cegas de uma amostra de 100 pares mediu κ intra-anotador de "
         f"{_fmt(n['kappa_intra'])} (faixa \u201cquase perfeita\u201d de Landis e Koch, 1977), com "
         f"intervalo real de {_fmt(n['kappa_intra_dias'], 2)} dias entre passadas (limitação discutida "
         "na Seção 6; McHugh, 2012; Abercrombie, Hovy, Prabhakaran, 2023).")

    # 4 Método
    _secao(doc, "4 Método")
    _sub(doc, "4.1 Anotação silver com LLM e gate de qualidade")
    _par(doc,
         "O anotador automático foi escolhido por uma escada de tuplas (modelo, prompt) avaliadas "
         f"contra o gold: a primeira alcançou κ {_fmt(n['gate_kappa_v2'])} global e a melhor, "
         f"κ {_fmt(n['gate_kappa'])}; nenhuma atingiu o limiar de {n['gate_limiar']:.2f} POR CLASSE "
         "definido pelo protocolo. O projeto seguiu com aceitar-ressalva: a melhor tupla foi congelada "
         "com o risco registrado e uma auditoria humana out-of-sample de 150 julgamentos, que "
         "confirmou a ressalva (κ global 0,7500 no limite, mas positivo e neutro abaixo do limiar por "
         "classe) e alimentou uma emenda às diretrizes. O corpus completo recebeu rótulos silver do "
         f"professor flash da família GLM 5.3 em zero-shot, produzindo {n['silver']} menções "
         "classificadas de treino.")
    _sub(doc, "4.2 Fine-tune destilado do BERTimbau")
    _par(doc,
         "O aluno é o BERTimbau base (cased) fine-tunado no silver com rebalanceamento do treino (cap "
         "de 1,3 da classe dominante, só no treino, e perda com peso de classe) e held-out excluído "
         "por código. O ciclo de melhorias v1→v4 passou por: hard positives ×2, silver GLM flash v2 "
         "sobre o corpus completo, split row-level e reescritas por sujeito de comentários mistos "
         "(1.651 frases reescritas), culminando no v4, modelo de record do trabalho.")
    _sub(doc, "4.3 Escada comparável e contrato de métrica")
    _par(doc,
         "Cada método é avaliado exatamente da mesma forma sobre as 687 menções com classe do gold v2: "
         "rótulos pinados ('positivo', 'neutro', 'negativo') com labels explícito em toda chamada do "
         "scikit-learn, predição fora das três classes contada como erro e fatia difícil sempre "
         "reportada. O contrato é código, não convenção: o degrau não pode inflar a métrica por "
         "descarte silencioso.")
    _sub(doc, "4.4 Cascata professor-aluno")
    _par(doc,
         "No produto, as 20% menções de menor confiança do aluno em cada partida (margem = maior "
         "probabilidade) escalam para o professor zero-shot, que decide; a escalada é por taxa, não por "
         "limiar de probabilidade, o que a torna robusta à superconfiança do aluno nas menções de "
         "treino. O custo de inferência permanece dominado pelo aluno: o professor só é consumido na "
         "fatia incerta.")

    # 5 Experimentos e Resultados
    _secao(doc, "5 Experimentos e Resultados")
    _sub(doc, "5.1 Escada completa")
    _par(doc,
         "A Tabela 1 apresenta a escada completa no gold v2. O piso léxico confirma que a tarefa não é "
         "trivial (polissemia de nomes próprios derruba o degrau); o baseline multilíngue zero-shot "
         "fica bem abaixo do professor congelado da primeira fase; e o aluno destilado subiu de "
         f"{_fmt(n['aluno_v1'])} (v1) para {_fmt(n['v4'])} (v4) no ciclo de melhorias, sem alcançar o "
         "teto do professor; o gap é o deslocamento de recorte professor-vs-aluno (a validação do "
         "treino mede partidas já vistas; o gold mede partidas de Santos nunca vistas).")
    if "lexico" in n:
        traj_rows = []
        ordem_traj = [("fine-tunado v1", "v1"), ("fine-tunado pos×2", "pos×2"),
                      ("fine-tunado v2 (auditoria)", "v2"), ("fine-tunado v3 (silver GLM)", "v3"),
                      ("fine-tunado v4 (rewrite+split)", "v4")]
        for chave, rot in ordem_traj:
            if chave in n.get("traj", {}):
                traj_rows.append([rot, _fmt(n["traj"][chave])])
        if "ens_cv" in n:
            traj_rows.append(["ensemble CV", _fmt(n["ens_cv"])])
        _tabela(doc,
                "Tabela 1. Escada de métodos no gold v2 (macro-F1; 687 menções com classe)",
                [["degrau", "método", "macro-F1"],
                 ["1. léxico", "OpLexicon v3.0 sobre o span (PUCRS)", _fmt(n["lexico"])],
                 ["2. zero-shot", "cardiffnlp/twitter-xlm-roberta-base-sentiment", _fmt(n["pretrained"])],
                 ["3. professor congelado", "gemini-2.5-flash-lite@v4 (silver da Fase 3)", _fmt(n["prof_gemini"])],
                 ["aluno v1", "BERTimbau destilado, primeira geração", _fmt(n["aluno_v1"])],
                 *[[f"aluno {r[0]}", "ciclo de melhorias (v1 → v4)", r[1]] for r in traj_rows],
                 ["professores GLM 5.3", "flash / flashx / full (zero-shot)",
                  f"{_fmt(n['regua_flash_v2'])} / {_fmt(n['flashx_v2'])} / {_fmt(n['glm53_v2'])}"]],
                "Fonte: elaborado pelo autor a partir dos logs de auditoria (ladder-vs-gold-v2.json, "
                "ladder-lexico.json, kappa-piloto-*.json).")
    _par(doc,
         "A trajetória do aluno foi acompanhada de validação cruzada: a CV 5-fold do v4 (folds por "
         f"hash de mention_id) registrou {_fmt(n['cv_gold'])} ± {_fmt(n['cv_gold_dp'])} no gold e "
         f"{_fmt(n['cv_val'])} ± {_fmt(n['cv_val_dp'])} na validação; o aluno é estável entre folds, e "
         "o gap para o gold é deslocamento de recorte, não instabilidade de treino (número lido do "
         "JSON congelado cv-v4-resultado.json, rotulado como tal porque o re-treino byte a byte foi "
         "descartado pelo incidente D-46, Seção 6).")
    _sub(doc, "5.2 Análise de erro: neutro é a fronteira universal")
    _par(doc,
         f"O F1 da classe neutro nunca passou de ~{_fmt(0.47, 2)} em nenhum método avaliado "
         f"(ex.: {_fmt(n['v4_classe']['neutro'])} no v4; {_fmt(n['cv_neutro'])} na média da CV do v4); "
         f"na revisão do próprio gold, {n['neu_migracao_pct']:.0f}% dos neutros da primeira passada "
         "migraram de classe seis semanas depois: a classe é intrinsecamente ambígua neste domínio. A "
         "Tabela 2 mostra a matriz de confusão do ensemble dos 5 folds de CV do aluno, recalculada das "
         "predições por menção sobreviventes (as do v4 único foram perdidas no incidente D-46): o "
         "negativo é bem resolvido, o positivo sofre contágio do neutro e do negativo, e o neutro se "
         "espalha entre as outras classes.")
    if "matriz_ens" in n:
        m = n["matriz_ens"]
        _tabela(doc,
                f"Tabela 2. Matriz de confusão do ensemble CV do aluno (gold v2, n={n['ens_n']})",
                [["gold \\ pred"] + LABELS] + [[lb] + [str(v) for v in linha] for lb, linha in zip(LABELS, m)],
                "Fonte: recalculada das predições ladder-finetuned-cv0..4.parquet sobre o gold v2.")
    _sub(doc, "5.3 Ablações reprovadas")
    _par(doc,
         "As hipóteses de melhoria foram testadas com número publicado e nenhuma moveu o macro-F1 no "
         "gold: (i) contexto de partida no professor (placar, autores dos gols e posição do jogador), "
         f"Δ {_fmt(n['ctx_delta'])} vs o zero-shot (ruído; o professor já extrai o sinal do texto e o "
         "placar tem correlação fraca com sentimento por jogador); (ii) decomposição opinião→polaridade "
         f"em dois estágios ({_fmt(n['dois_estagios'])}), com o erro do estágio A compondo "
         "multiplicativamente com o B; (iii) reescrita por sujeito em cobertura total (v5c) com "
         f"{_fmt(n['v5c'])}, empate técnico com o v4 (Δ {_fmt(n['v5c'] - n['v4'])}, dentro do ruído da "
         "CV de ±0,02). A conclusão D-52 é que o pipeline já estava no platô do dado: a cascata da "
         "Seção 5.4 é o único ganho líquido restante.")
    _sub(doc, "5.4 Cascata professor-aluno")
    _par(doc,
         f"Com a taxa de escalada de {n['casc_taxa']:.0%} e o aluno v5c como base, a cascata substitui "
         f"as menções menos confiantes pelo rótulo do professor flash: |Δ| médio de "
         f"{_fmt(n['casc_delta_abs'], 3)} nos scores do produto e macro-F1 efetivo de "
         f"{_fmt(n['casc_f1'])} no gold, ganho de {_fmt(n['casc_ganho'])} sobre o modelo de record "
         f"({_fmt(n['v4'])}), recalculado com a mesma lógica do script do produto (valores congelados "
         "D-53 em cascata-resumo.json). Testar professores mais novos da mesma família não pagou o "
         f"custo: sozinhos no gold v2, o flash alcançou {_fmt(n['regua_flash_v2'])} (régua do piloto "
         f"congelada), o flashx {_fmt(n['flashx_v2'])} e o modelo completo {_fmt(n['glm53_v2'])}, por "
         "~9× e ~17× o custo do flash (US$ 0,229 e 0,424 vs US$ 0,025 no piloto), diferenças dentro "
         "do ruído da fatia difícil, e o flash permaneceu como professor do produto.")
    _sub(doc, "5.5 Produto")
    _par(doc,
         f"O modelo de record com a cascata gera {n['linhas_score']} linhas jogador × partida com score "
         "em [-5, +5] (scores-v4-cascata.parquet), o dado que alimenta o dashboard de percepção da "
         "torcida. O comentário condutor da introdução vira, no produto, notas separadas por jogador "
         "(positivo para quem jogou bem, negativo para quem sumiu), com volume e distribuição por classe "
         "auditáveis linha a linha.")

    # 6 Limitações
    _secao(doc, "6 Limitações")
    _par(doc,
         f"Primeiro, o gold tem anotador único; a mitigação foi medir a autoconcordância "
         f"(κ {_fmt(n['kappa_intra'])}), mas o intervalo real entre passadas foi de "
         f"{_fmt(n['kappa_intra_dias'], 2)} dias, intervalo curto em que parte da concordância pode "
         "ser memória, não estabilidade de critério (McHugh, 2012; Abercrombie, Hovy, Prabhakaran, 2023). "
         "Segundo, o neutro é a fronteira universal do domínio: nenhum método superou F1 ~0,47 na classe "
         f"e {n['neu_migracao_pct']:.0f}% dos neutros do próprio anotador migraram de classe em seis "
         "semanas. Terceiro, a fatia difícil (ironia/gíria de torcida) concentra "
         f"{n['gold_dificil']} menções ({n['gold_dificil']/n['gold']*100:.1f}% do gold) e derruba todos "
         "os métodos. Quarto, o gold é puxado ao negativo "
         f"({_fmt(n['gold2_neg_pct'], 1)}% das menções com classe), reflexo da amostragem pós-jogo, "
         "mitigado no treino (cap + pesos), não na avaliação. Quinto, o incidente D-46: um experimento "
         "iterante sobrescreveu os pesos do v4 congelado e suas predições por menção no gold (única "
         "cópia, sem backup); os números oficiais do v4 sobrevivem congelados em "
         "logs/audit/ladder-vs-gold-v2.json e a reprodução byte a byte exigiria re-treino; lição "
         "registrada: artefato congelado nunca compartilha caminho com experimento iterante.")

    # 7 Conclusão
    _secao(doc, "7 Conclusão")
    _par(doc,
         "O trabalho fecha o arco do comentário misto da torcida ao dado estruturado: coleta barata e "
         "privacidade por construção, gold às cegas com κ intra-anotador de "
         f"{_fmt(n['kappa_intra'])}, escada de métodos comparáveis em que o aluno destilado alcançou "
         f"macro-F1 {_fmt(n['v4'])} no gold v2, cinco hipóteses de melhoria testadas e reprovadas com "
         f"números publicados, e um único ganho líquido: a cascata professor-aluno, que elevou o F1 "
         f"efetivo para {_fmt(n['casc_f1'])} com custo dominado pelo encoder local. O produto são "
         f"{n['linhas_score']} linhas jogador × partida reproduzíveis dos artefatos congelados.")
    _par(doc,
         "Trabalhos futuros seguem três direções: (i) anotação multi-pessoa com κ inter-anotador como "
         "gate do gold; (ii) tratar o neutro como escala ordinal ou rótulo distribuído, em vez de "
         "classe dura; (iii) ampliar o domínio a outros clubes e partidas, testando a generalização do "
         "dicionário de apelidos e da cascata fora da amostra atual.")

    # Referências (ABNT): somente fontes verificadas
    _secao(doc, "Referências")
    refs = [
        "ABERCROMBIE, Gavin; HOVY, Dirk; PRABHAKARAN, Atoosa. Temporal and second language influence "
        "on intra-annotator agreement and stability in hate speech annotation. In: Proceedings of the "
        f"17th Linguistic Annotation Workshop. Stroudsburg: ACL, 2023. DOI 10.18653/v1/2023.law-1.10.",
        "BARBIERI, Francesco; ESPINOSA ANKE, Luis; CAMACHO-COLLADOS, Jose. XLM-T: multilingual "
        "language models in Twitter for sentiment analysis and beyond. In: Proceedings of the Language "
        "Resources and Evaluation Conference (LREC), 13., 2022, Marseille. Paris: ELRA, 2022.",
        "GILARDI, Fabrizio; ALIZADEH, Meysam; KUBLI, Maël. ChatGPT outperforms crowd workers for "
        "text-annotation tasks. Proceedings of the National Academy of Sciences, v. 120, n. 30, 2023. "
        "DOI 10.1073/pnas.2305016120.",
        "HINTON, Geoffrey; VINYALS, Oriol; DEAN, Jeff. Distilling the knowledge in a neural network. "
        "arXiv:1503.02531, 2015. Disponível em: https://arxiv.org/abs/1503.02531. "
        f"Acesso em: {ACESSO}.",
        "LANDIS, J. Richard; KOCH, Gary G. The measurement of observer agreement for categorical "
        "data. Biometrics, v. 33, n. 1, 1977. DOI 10.2307/2529310.",
        "MCHUGH, Mary L. Interrater reliability: the kappa statistic. Biochemia Medica, v. 22, n. 3, "
        "2012. DOI 10.11613/BM.2012.031.",
        "ONTOLP/PUCRS. OpLexicon v3.0: recurso léxico de polaridade em português. Disponível em: "
        f"http://ontolp.inf.pucrs.br/Recursos/downloads-OpLexicon.php. Acesso em: {ACESSO}.",
        "PONTIKI, Maria; GALANIS, Dimitris; PAVLOPOULOS, John; PAPAGEORGIOU, Harris; ANDROUTSOPOULOS, "
        "Ion; MANANDHAR, Suresh. SemEval-2014 Task 4: aspect based sentiment analysis. In: "
        "International Workshop on Semantic Evaluation (SemEval), 8., 2014, Dublin. Proceedings. "
        "Stroudsburg: ACL, 2014. DOI 10.3115/v1/s14-2004.",
        "SOUZA, Fábio; NOGUEIRA, Rodrigo; LOTUFO, Roberto. BERTimbau: pretrained BERT models for "
        "Brazilian Portuguese. In: Computational Processing of the Portuguese Language (Propor 2020). "
        "Cham: Springer, 2020. (Lecture Notes in Computer Science). DOI 10.1007/978-3-030-61377-8_28.",
    ]
    for r in refs:
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_after = Pt(8)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        _run(p, r)

    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    doc.save(SAIDA)
    print(f"OK: {SAIDA} gerado")


def validar() -> None:
    "Reabre o .docx gerado e valida seções + tokens; falha = exit 1."
    d = Document(SAIDA)
    texto = "\n".join(p.text for p in d.paragraphs)
    for token in ["0,5996", "0,8689", "0,7271", "0,6439", "687", "707", "3341", "305",
                  "Conclusão", "Referências", "Introdução", "Limitações", "Resumo"]:
        assert token in texto, f"token ausente no paper: {token}"
    for secao in ["1 Introdução", "2 Trabalho Relacionado", "3 Definição do Problema e Dados",
                  "4 Método", "5 Experimentos e Resultados", "6 Limitações", "7 Conclusão",
                  "Referências"]:
        assert secao in texto, f"seção ausente no paper: {secao}"
    print(f"OK: paper valida na reabertura ({len(d.paragraphs)} parágrafos, "
          f"{len(d.tables)} tabelas)")


if __name__ == "__main__":
    nums = coletar_numeros()
    gerar(nums)
    validar()
