<p align="center">
  <img src="assets/banner.svg" alt="Projeto da Pluma · segmentação de pluma com YOLO · Modelagem Computacional · Unifesp ICT São José dos Campos · João Pedro Araujo Costa" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Google%20Colab-abrir%20direto-F9AB00?logo=googlecolab&logoColor=white" alt="Colab">
  <img src="https://img.shields.io/badge/YOLO26-segmenta%C3%A7%C3%A3o-111F68" alt="YOLO26">
  <img src="https://img.shields.io/badge/Ultralytics-8.4.222-0B23A9" alt="Ultralytics">
  <img src="https://img.shields.io/badge/Unifesp-ICT%20S%C3%A3o%20Jos%C3%A9%20dos%20Campos-0e7c86" alt="Unifesp">
</p>

<p align="center">
  <b>Imagens públicas · treino do YOLO · validação · demonstração</b>
</p>

---

<!-- numeros:inicio -->
<table align="center">
<tr>
<td align="center"><h3>2</h3>notebooks</td>
<td align="center"><h3>28</h3>vídeos públicos</td>
<td align="center"><h3>1.109</h3>imagens de treino</td>
<td align="center"><h3>416</h3>imagens de validação</td>
<td align="center"><h3>0,71</h3>mAP@0,5 da máscara do modelo final</td>
</tr>
</table>
<!-- numeros:fim -->

Nesta etapa eu treino um YOLO de segmentação para marcar a pluma de chaminé em imagens. Treinei primeiro com imagens públicas de fumaça e de nuvens e depois com vídeos públicos de chaminés industriais, de dia, ao entardecer e à noite. As máscaras dos quadros desses vídeos vieram do SAM e foram conferidas quadro a quadro. Os dois notebooks usam os pesos que já estão na pasta `modelos/`. A próxima etapa aplica o modelo a um vídeo real e compara a pluma com uma simulação.

## 🧭 Sumário

1. [Caminho](#-caminho)
2. [Galeria](#-galeria)
3. [Notebooks](#-notebooks)
4. [Resultados](#-resultados)
5. [Como rodar](#-como-rodar)
6. [Pastas](#-pastas)
7. [Dados e licenças](#-dados-e-licenças)
8. [Créditos](#-créditos)

## 🧩 Caminho

```mermaid
flowchart TD
    A[Imagens públicas de fumaça e de nuvens] --> B[Dataset do pré-treino]
    B --> C[Pré-treino do YOLO, pluma_base.pt]
    D[Vídeos públicos de chaminés industriais] --> E[Treino de novo em 960 px, pluma_ajustado.pt]
    C --> E
    E --> F[Validação separada por câmera e por vídeo]
    C --> G[Demonstração num vídeo do Pexels]
```

## 🎬 Galeria

<table>
<tr>
<td align="center"><img src="assets/galeria/validacao_final.jpg" alt="Modelo final em três imagens da validação" width="75%"><br><sub><b>Modelo final</b> · em imagens da validação, o YOLO acerta a pluma de dia (IoU 0,72) e à noite (IoU 0,51) e confunde vapor de torre de resfriamento com pluma</sub></td>
</tr>
<tr>
<td align="center"><img src="assets/galeria/demo_pexels_4783865.png" alt="YOLO num vídeo do Pexels"><br><sub><b>Notebook 07</b> · o modelo do pré-treino num vídeo de chaminé do Pexels</sub></td>
</tr>
</table>

<details>
<summary><b>Mais previsões em dados públicos</b></summary>
<br>

<p align="center"><img src="assets/galeria/validacao_pretreino.jpg" alt="Validação do pré-treino" width="70%"><br><sub><b>Notebook 07</b> · validação do pré-treino, com a previsão em vermelho e o rótulo em verde</sub></p>

</details>

## 📓 Notebooks

| # | Notebook | O que tem dentro | Abrir |
|:-:|---|---|:-:|
| 00 | [**Pré-treino do YOLO**](notebooks/00_pretreino_internet.ipynb) | imagens do IJmond, do Clouds-1000 e do single plan · vídeos de chaminé · YOLO26n-seg · validação por câmera e dia · com `TREINAR = False`, usa os pesos salvos e só valida | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/00_pretreino_internet.ipynb) |
| 07 | [**Demonstração**](notebooks/07_demonstracao.ipynb) | o modelo na validação do pré-treino e num vídeo do Pexels | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/07_demonstracao.ipynb) |

## 📊 Resultados

O modelo final é o `pluma_ajustado.pt`. A validação usa imagens e vídeos que ficaram fora do treino, separados por câmera, por dia e por vídeo.

<!-- resultados:inicio -->
| Medida na validação | Valor |
|---|:-:|
| mAP@0,5 da máscara, pré-treino, na validação do pré-treino | 0,83 |
| mAP@0,5 da máscara, modelo final | 0,71 em 416 imagens |
| mAP@0,5:0,95 da máscara, modelo final | 0,37 |
| Quadros com pluma em que a máscara acertou (IoU ≥ 0,5) | 69% de 215 |
| Plumas pequenas (menos de 0,5% do quadro) acertadas | 80% de 40 |
| Plumas pequenas com alguma parte marcada | 90% |
| Quadros sem pluma com alarme falso | 48 de 201 |

| Grupo da validação | Quadros com pluma | Marcou alguma parte | Acertou (IoU ≥ 0,5) |
|---|:-:|:-:|:-:|
| Câmeras fixas do IJmond | 78 | 91% | 81% |
| Fábrica à noite, vídeos de Cheng no Pexels | 65 | 65% | 51% |
| Fábrica à noite, vídeo de TP Motion no Pexels | 25 | 84% | 68% |
<!-- resultados:fim -->

Os 48 alarmes falsos vêm todos de dois vídeos sem pluma, um deles com vapor de torres de resfriamento. Nos vídeos de fábrica à noite, o modelo erra mais do que nas câmeras do IJmond.

## 🚀 Como rodar

1. Criar a pasta `MyDrive/projeto_pluma/` e copiar para ela a pasta `modelos/`.
2. Montar o dataset do pré-treino em `projeto_pluma/dataset_internet` com o `ferramentas/montar_dataset_pretreino.py`, a partir das bases da tabela de licenças.
3. Rodar o 00. Com `TREINAR = False`, que é o padrão, ele usa o `pluma_base.pt` salvo e só valida. Com `True`, treina de novo do zero.
4. Para o 07, salvar o [vídeo do Pexels](https://www.pexels.com/video/smoke-coming-out-of-chimney-4783865/) em `projeto_pluma/videos_demo/pexels_4783865.mp4`. Sem o dataset, ele pula a parte da validação.

Os quadros dos vídeos e as máscaras do SAM entram na próxima etapa. Por isso, aqui o 00 refaz só a validação do pré-treino, e os números do modelo final vêm da validação dele, com a origem em `assets/numeros_origem.csv`.

Os números do topo e dos resultados saem do `ferramentas/numeros_readme.py`, que também grava a origem de cada um em `assets/numeros_origem.csv`. A figura do modelo final sai do `ferramentas/figura_validacao_final.py`, e as do 07, do `ferramentas/figuras_readme.py`.

## 📂 Pastas

| Pasta | O que tem |
|---|---|
| [**notebooks**](notebooks/README.md) | os notebooks 00 e 07 |
| [**modelos**](modelos/README.md) | os pesos do YOLO, do pré-treino e o final |
| [**ferramentas**](ferramentas/README.md) | dataset do pré-treino, números e figuras do README |
| [**assets**](assets/README.md) | banner, galeria e origem dos números |

## 📜 Dados e licenças

| Dado | Autor ou fonte | Licença |
| --- | --- | --- |
| [IJmond Industrial Smoke Segmentation Dataset v3](https://doi.org/10.21942/uva.31847188.v3) | Hsu, Y.-C., University of Amsterdam | CC BY 4.0 |
| [Clouds-1000 v2](https://doi.org/10.17632/4pw8vfsnpx.2) | Martins, B. J. et al., Mendeley Data | CC BY 4.0 |
| [dataset v2](https://universe.roboflow.com/single-plan/dataset-qaiy1/dataset/2) | single plan, Roboflow Universe | CC BY 4.0 |
| 25 vídeos do Pexels do treino e da validação, com os links logo abaixo | K, Evgenij Mikhailov, ArtHouse Studio, Lukas Frank, Aero Drone, Karina Firsova, Optical Chemist, Cheng, TP Motion, Super Lunar, SHOX ART, Antoni Shkraba, IslandHopper X, Messiedo Xadinho, Yauheni Anhaliuk, Mad Knoxx Deluxe, Berkalp Turper, Darina Evstafeva e Pixabay (conta no Pexels) | Licença Pexels |
| 3 vídeos do Pixabay do treino e da validação, com os links logo abaixo | gasinkas, Kanenori e Kost9n4 | Licença de conteúdo do Pixabay |
| [Vídeo do Pexels do 07](https://www.pexels.com/video/smoke-coming-out-of-chimney-4783865/) | Mike M | Licença Pexels |

<details>
<summary><b>Links dos vídeos do Pexels e do Pixabay</b></summary>
<br>

- https://www.pexels.com/video/smoke-stacks-from-a-power-plant-19950813/
- https://www.pexels.com/video/smoke-from-chimneys-in-factory-in-city-11093333/
- https://www.pexels.com/video/time-lapse-view-of-smoke-coming-out-of-a-chimney-5098589/
- https://www.pexels.com/video/twilight-river-industrial-landscape-view-38182596/
- https://www.pexels.com/video/serene-industrial-sunset-with-expansive-view-35557421/
- https://www.pexels.com/video/smoke-coming-out-from-an-industrial-chimney-15305916/
- https://www.pexels.com/video/stunning-city-sunset-skyline-timelapse-39087458/
- https://www.pexels.com/video/smoke-from-chimney-at-night-in-city-10366461/
- https://www.pexels.com/video/a-night-view-of-a-factory-with-smoke-coming-out-of-it-17951653/
- https://www.pexels.com/video/a-city-at-night-with-smoke-coming-out-of-a-factory-17951654/
- https://www.pexels.com/video/an-industrial-plant-in-the-night-time-8518319/
- https://www.pexels.com/video/smoking-factory-chimney-against-beautiful-sunrise-sky-6535157/
- https://www.pexels.com/video/video-of-a-factory-pipe-releasing-smoke-6535175/
- https://www.pexels.com/video/industrial-smokestacks-emitting-steam-at-dusk-30598869/
- https://www.pexels.com/video/sunset-industrial-skyline-with-smoke-34527269/
- https://www.pexels.com/video/a-dark-smoke-coming-from-the-factories-8064156/
- https://www.pexels.com/video/industrial-chimney-emitting-smoke-at-twilight-29648572/
- https://www.pexels.com/video/smokes-from-factory-chimney-7628844/
- https://www.pexels.com/video/nighttime-industrial-complex-with-cloud-movement-40197518/
- https://www.pexels.com/video/industrial-pipes-with-night-sky-background-40197522/
- https://www.pexels.com/video/time-lapse-of-cooling-towers-emitting-water-vapor-15536876/
- https://www.pexels.com/video/twilight-city-skyline-with-cloudy-skies-34610780/
- https://www.pexels.com/video/time-lapse-video-of-low-clouds-during-nighttime-5495254/
- https://www.pexels.com/video/cooling-towers-in-autumn-landscape-at-sunset-29491854/
- https://www.pexels.com/video/factory-at-night-856627/
- https://pixabay.com/videos/industry-smoking-chimney-chimney-19022/
- https://pixabay.com/videos/coastal-area-industrial-area-chimney-197283/
- https://pixabay.com/videos/smokestacks-smoke-emissions-chimney-262186/

</details>

Uso também Ultralytics YOLO (AGPL-3.0) e SAM 2 (Apache 2.0), que fez as máscaras dos vídeos.

## 🤝 Créditos

- Feito por João Pedro Araujo Costa, Unifesp ICT São José dos Campos, Modelagem Computacional, 2º semestre de 2026.
- Imagens, vídeos e programas de terceiros estão com autor e licença em [Dados e licenças](#-dados-e-licenças).
