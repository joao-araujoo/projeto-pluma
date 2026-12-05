<sub>[🏠 Início](../README.md) › Ferramentas</sub>

<div align="center">

# Ferramentas

![Python](https://img.shields.io/badge/Python-scripts-3776AB?logo=python&logoColor=white)
![semente](https://img.shields.io/badge/semente-42-c2410c)

</div>

Scripts que rodam fora dos notebooks. O `montar_dataset_pretreino.py` junta as bases públicas num dataset YOLO só, tirando as imagens das listas de exclusão, montadas olhando uma a uma. O `numeros_readme.py` lê os arquivos de origem e escreve os números do README. O `figura_validacao_final.py` faz a figura do modelo final na validação, e o `figuras_readme.py` reduz as figuras do 07 para a galeria. Quando o treino muda, rodo os três de novo.

| Arquivo | Descrição |
|---|---|
| [`montar_dataset_pretreino.py`](montar_dataset_pretreino.py) | Monta o dataset do pré-treino a partir dos lotes |
| [`lotes_pretreino_exemplo.csv`](lotes_pretreino_exemplo.csv) | Lotes do IJmond, do Clouds-1000 e do single plan, com licença e autor |
| [`exclusoes_ijmond.txt`](exclusoes_ijmond.txt) | Recortes do IJmond com pluma sem marcação, que não entram |
| [`exclusoes_single_plan.txt`](exclusoes_single_plan.txt) | Imagens do single plan que não entram, com o motivo |
| [`numeros_readme.py`](numeros_readme.py) | Números do topo e dos resultados do README, com a origem de cada um |
| [`figura_validacao_final.py`](figura_validacao_final.py) | Figura do modelo final em três imagens da validação, com a previsão em vermelho e o rótulo em verde |
| [`validacao_final_imagens.csv`](validacao_final_imagens.csv) | As três imagens dessa figura, escolhidas pela mediana de cada grupo |
| [`figuras_readme.py`](figuras_readme.py) | Figuras do 07 reduzidas para a galeria |

---
<sub>[← Modelos](../modelos/README.md) · [🏠 Início](../README.md) · [Próxima: Assets →](../assets/README.md)</sub>
