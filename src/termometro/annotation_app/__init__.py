"""Mini-app de anotação humana (D-32): sampling do gold, store em Parquet e app Streamlit.

Pacote do plano 03-02 (RIGOR-02): `sampling.py` materializa o build
determinístico do manifest às cegas (D-28/D-29/D-31); `store.py` é a
persistência incremental em arquivo (durabilidade, nunca sessão); `app.py` é a
superfície Streamlit que transforma o protocolo D-27 em código, não em
disciplina. Nenhuma chamada de LLM aqui — o anotador silver é CLI (o app é de
anotação HUMANA).
"""
