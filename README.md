# Detector de trocadilhos (puns)

Classificador binário de trocadilhos treinado do zero com os dados da competição.

## Arquivos

- `modelo_puns.py` — treino, avaliação na validação e geração da submissão.
- `puns_features.py` — extração de features (vocabulário, índice, modelo de caracteres).
- `train.jsonl`, `validation.jsonl`, `test.csv` — dados usados pelo script.

## Como rodar

```bash
pip install -r requirements.txt
python modelo_puns.py
```

O script imprime a acurácia na validação e salva a submissão em
`minha_submissao_final_<dd_mm_aaaa>.csv` na pasta atual.
