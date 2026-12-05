<sub>[🏠 Início](../README.md) › Modelos</sub>

<div align="center">

# Modelos

![YOLO26](https://img.shields.io/badge/YOLO26n-seg-111F68)
![classe](https://img.shields.io/badge/classe-pluma-c2410c)
![formato](https://img.shields.io/badge/formato-.pt-7aa2ff)

<img src="../assets/galeria/validacao_final.jpg" width="60%" alt="O modelo final em três imagens da validação">

</div>

Pesos do YOLO de segmentação, com uma classe só, pluma. Para usar, copiar esta pasta para `projeto_pluma/modelos/` no Drive. O 00 valida o `pluma_base.pt` e mostra o sha256 dos dois arquivos, e o 07 usa o `pluma_base.pt`.

Para refazer o `pluma_ajustado.pt` no 00, usar `TREINAR = True` e trocar `MODELO_PARTIDA = "modelos/pluma_base.pt"`, `IMGSZ = 960`, `ESCALA_AUMENTO = 0.5`, `LOTE = 4` e `NOME_MODELO = "pluma_ajustado.pt"`, com os quadros dos vídeos da tabela de licenças do README principal e as máscaras do SAM, que entram na próxima etapa. O sha256 dele é `dcbbc907821cb15655dbb2a4e74b14046268298bade034e01c741eaf442f5851`.

| Arquivo | Descrição |
|---|---|
| [`pluma_base.pt`](pluma_base.pt) | Modelo do pré-treino do notebook 00, com imagens públicas, em 640 px |
| [`pluma_ajustado.pt`](pluma_ajustado.pt) | O `pluma_base.pt` treinado de novo no 00 com mais plumas pequenas do IJmond e com os vídeos de chaminés industriais do Pexels e do Pixabay, em 960 px. É o modelo final |

---
<sub>[← Notebooks](../notebooks/README.md) · [🏠 Início](../README.md) · [Próxima: Ferramentas →](../ferramentas/README.md)</sub>
