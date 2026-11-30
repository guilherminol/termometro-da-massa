# Termômetro da Massa

Do comentário da torcida ao score de percepção por jogador. Trabalho final da disciplina de
Processamento de Linguagem Natural: Aspect-Based Sentiment Analysis (ABSA) por menção em
comentários pós-jogo de X (Twitter) e Instagram sobre o Atlético Mineiro.

O exemplo que define o problema: "O Hulk foi bem demais, mas o Scarpa sumiu" precisa virar
positivo para o Hulk e negativo para o Scarpa, no mesmo comentário.

## Resultado em uma linha

O aluno fine-tunado de BERTimbau (destilado de um professor LLM) alcança macro-F1 de 0,5996
no gold humano, e a cascata professor e aluno no produto eleva o efeito para cerca de 0,64,
escalanando as 20% menções de menor confiança para o professor GLM.

## Como rodar

O notebook de avaliação é o entregável central: `notebooks/trabalho-final-pln.ipynb`.
Ele roda OFFLINE (sem API key, sem GPU, sem rede): recarrega e recalcula as métricas
diretamente dos artefatos congelados do repositório.

### Google Colab

Rode como primeira célula e depois execute o resto em ordem:

```python
!git clone https://github.com/guilherminol/termometro-da-massa.git /content/termometro
%cd /content/termometro/notebooks
```

O Colab já traz pandas, scikit-learn, matplotlib e pyarrow; nada precisa ser instalado.
O `%cd` é obrigatório: o notebook localiza a raiz do projeto subindo até o `pyproject.toml`.

### Local

```bash
uv sync
uv run jupyter nbconvert --to notebook --execute notebooks/trabalho-final-pln.ipynb
```

ou, com pip:

```bash
pip install pandas scikit-learn matplotlib pyarrow jupyter
jupyter nbconvert --to notebook --execute notebooks/trabalho-final-pln.ipynb
```

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `notebooks/trabalho-final-pln.ipynb` | Notebook de submissão: narrativa completa e recálculo das métricas |
| `data/gold/` | Gold humano (707 menções, 687 com classe) e pilotos dos professores GLM |
| `data/predictions/` | Predições congeladas da escada de métodos (léxico, zero-shot, fine-tunes, CV) |
| `data/processed/` | Scores do produto por jogador x partida (305 linhas, base e com cascata) |
| `data/interim/` | Corpus sanitizado e contadores por partida |
| `logs/audit/` | JSONs de auditoria que sustentam os números citados |
| `src/termometro/` | Pipeline completo: coleta, sanitização, extração de menções, rotulagem, treino, auditoria |
| `scripts/` | Drivers dos experimentos (escada, CV, reescrita, cascata, contexto, dois estágios) e gerador do paper |
| `configs/` | Dicionário de apelidos, partidas, gols, elenco, slang, spam, treino |
| `tests/` | Suíte de testes (TDD) do pipeline |
| `paper/` | Artigo científico do trabalho (.docx, regenerável por `scripts/gerar_paper.py`) |

## Privacidade

A anonimização acontece desde a coleta, não como filtro no fim: autores colapsados em hash,
ids estruturais e imagens eliminados em qualquer profundidade, handles de terceiros
mascarados. Este repositório contém somente dado sanitizado e derivado; o dado bruto e o
histórico completo do projeto ficam fora daqui.

## Principais números (congelados, recalculados pelo notebook)

| Método | macro-F1 (gold) |
|---|---|
| OpLexicon (piso léxico) | 0,0893 |
| cardiffnlp zero-shot | 0,4336 |
| BERTimbau fine-tuned v1 | 0,5091 |
| BERTimbau fine-tuned v4 (modelo de record) | 0,5996 |
| Professor GLM 5.3 full (teto) | 0,7507 |
| Cascata professor e aluno (produto) | ~0,64 efetivo |
