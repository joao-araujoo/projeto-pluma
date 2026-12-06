<sub>[🏠 Início](../README.md) › Notebooks</sub>

<div align="center">

# Notebooks

![notebooks](https://img.shields.io/badge/notebooks-00%20a%2007-F37626?logo=jupyter&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-abrir%20direto-F9AB00?logo=googlecolab&logoColor=white)

<img src="../assets/galeria/sam_recorte_R01.gif" width="60%" alt="Contorno do SAM na pluma do meu vídeo">

</div>

Os notebooks rodam em ordem no Colab e leem e gravam tudo na pasta `projeto_pluma` do Drive. O 01 tira os quadros do vídeo, o 02 faz as máscaras com o SAM, o 03 testa o YOLO e mede a pluma, o 04 busca o vento do ERA5, o 05 simula a pluma no OpenFOAM e o 06 compara a simulação com o vídeo. O 00 confere o dataset e valida o modelo. Com `TREINAR = False`, que é o padrão, ele usa os pesos de `modelos/`, e com `True` treina de novo. O 07 só mostra o modelo funcionando.

| Arquivo | Descrição | Abrir |
|---|---|:-:|
| [`00_pretreino_internet.ipynb`](00_pretreino_internet.ipynb) | Treino e validação do YOLO com imagens e vídeos públicos | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/00_pretreino_internet.ipynb) |
| [`01_video_quadros.ipynb`](01_video_quadros.ipynb) | Quadros, horário UTC, estabilização e escala | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/01_video_quadros.ipynb) |
| [`02_sam_mascaras.ipynb`](02_sam_mascaras.ipynb) | Máscaras do SAM, revisão e polígonos | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/02_sam_mascaras.ipynb) |
| [`03_yolo_segmentacao.ipynb`](03_yolo_segmentacao.ipynb) | Teste do YOLO e medidas da pluma no tempo | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/03_yolo_segmentacao.ipynb) |
| [`04_era5_vento.ipynb`](04_era5_vento.ipynb) | Vento e temperatura do ERA5 | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/04_era5_vento.ipynb) |
| [`05_openfoam_paraview.ipynb`](05_openfoam_paraview.ipynb) | Simulação no OpenFOAM e figura no ParaView | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/05_openfoam_paraview.ipynb) |
| [`06_comparacao.ipynb`](06_comparacao.ipynb) | Pluma média do vídeo x pluma simulada | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/06_comparacao.ipynb) |
| [`07_demonstracao.ipynb`](07_demonstracao.ipynb) | O YOLO em imagens públicas e num vídeo do Pexels | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/07_demonstracao.ipynb) |

---
<sub>[🏠 Início](../README.md) · [Próxima: Modelos →](../modelos/README.md)</sub>
