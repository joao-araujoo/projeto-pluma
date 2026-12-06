<p align="center">
  <img src="assets/banner.svg" alt="Projeto da Pluma · detecção e análise de pluma em vídeo · Modelagem Computacional · Unifesp ICT · João Pedro Araujo Costa" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Jupyter-8%20notebooks-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/Google%20Colab-abrir%20direto-F9AB00?logo=googlecolab&logoColor=white" alt="Colab">
  <img src="https://img.shields.io/badge/YOLO26-segmenta%C3%A7%C3%A3o-111F68" alt="YOLO26">
  <img src="https://img.shields.io/badge/Ultralytics-8.4.222-0B23A9" alt="Ultralytics">
  <img src="https://img.shields.io/badge/SAM-m%C3%A1scaras-0467DF?logo=meta&logoColor=white" alt="SAM">
  <img src="https://img.shields.io/badge/OpenFOAM-simula%C3%A7%C3%A3o-2E7D32" alt="OpenFOAM">
  <img src="https://img.shields.io/badge/ERA5-vento-0e7c86" alt="ERA5">
  <img src="https://img.shields.io/badge/ParaView-visualiza%C3%A7%C3%A3o-7aa2ff" alt="ParaView">
  <img src="https://img.shields.io/badge/Unifesp-ICT%20S%C3%A3o%20Jos%C3%A9%20dos%20Campos-0e7c86" alt="Unifesp">
</p>

<p align="center">
  <b>Vídeo · SAM e YOLO · medidas · ERA5 · OpenFOAM · comparação</b>
</p>

---

<!-- numeros:inicio -->
<table align="center">
<tr>
<td align="center"><h3>8</h3>notebooks</td>
<td align="center"><h3>28</h3>vídeos públicos</td>
<td align="center"><h3>1.109</h3>imagens de treino</td>
<td align="center"><h3>416</h3>imagens de validação</td>
<td align="center"><h3>83</h3>quadros do meu vídeo com máscara do SAM</td>
</tr>
</table>
<!-- numeros:fim -->

Filmei a pluma de uma chaminé industrial em São José dos Campos em 30/11/2026, às 18h34. Marco a pluma em cada quadro com o SAM, testo um YOLO de segmentação no mesmo vídeo, meço a forma dela no tempo, busco o vento do ERA5 e simulo a pluma no OpenFOAM para comparar com o vídeo. Treinei o YOLO com imagens públicas e vídeos de chaminés industriais. As máscaras dos quadros desses vídeos vieram do SAM e foram conferidas quadro a quadro. O relatório em PDF foi entregue à parte.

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
    A[Vídeo da chaminé] --> B[Quadros com horário e escala]
    B --> C[Máscaras do SAM]
    B --> D[YOLO de segmentação]
    C --> E[Medidas da pluma no tempo]
    D --> E
    B --> F[Vento do ERA5]
    F --> G[Simulação no OpenFOAM]
    G --> H[Comparação com o vídeo]
    E --> H
```

## 🎬 Galeria

<table>
<tr>
<td align="center" width="50%"><img src="assets/galeria/sam_recorte_R01.gif" alt="Contorno do SAM na pluma do meu vídeo"><br><sub><b>SAM no meu vídeo</b> · contorno da pluma no recorte ampliado 6 vezes, no ritmo do vídeo</sub></td>
<td align="center" width="50%"><img src="assets/galeria/sam_recorte_R01.png" alt="Quatro quadros com a máscara do SAM"><br><sub><b>SAM no meu vídeo</b> · quatro quadros, sem e com a máscara</sub></td>
</tr>
<tr>
<td align="center" colspan="2"><img src="assets/galeria/serie_R01.png" alt="Área, inclinação e centro da pluma ao longo do vídeo"><br><sub><b>Notebook 03</b> · área, inclinação e centro da pluma nos 83 quadros, medidos nas máscaras do SAM</sub></td>
</tr>
<tr>
<td align="center" colspan="2"><img src="assets/galeria/validacao_final.jpg" alt="Modelo final em três imagens da validação" width="75%"><br><sub><b>Modelo final</b> · em imagens da validação, o YOLO acerta a pluma de dia (IoU 0,72) e à noite (IoU 0,51) e confunde vapor de torre com pluma. No meu vídeo, ele não achou a pluma</sub></td>
</tr>
<tr>
<td align="center" colspan="2"><img src="assets/galeria/p6_observada_simulada_R01.png" alt="Pluma média observada e simulada lado a lado"><br><sub><b>Notebook 06</b> · a pluma média do vídeo, nas máscaras do SAM, em verde, sobre a simulada no OpenFOAM, em laranja, no limiar C* = 0,05. O IoU foi de 0,06</sub></td>
</tr>
<tr>
<td align="center" colspan="2"><img src="assets/galeria/paraview_R01.png" alt="Caso do meu vídeo no ParaView" width="70%"><br><sub><b>Notebook 05</b> · caso do meu vídeo no ParaView, com a concentração relativa e as linhas de corrente no domínio de 225 × 100 m</sub></td>
</tr>
<tr>
<td align="center" colspan="2"><img src="assets/galeria/super_resolucao_R01.png" alt="Recorte original, bicúbica e Real-ESRGAN"><br><sub><b>Notebook 03</b> · o mesmo recorte no original, na bicúbica e na Real-ESRGAN, com o contorno do SAM. A Real-ESRGAN deixa a borda mais nítida do que no vídeo, e o YOLO não marcou a pluma em nenhuma das três versões</sub></td>
</tr>
<tr>
<td align="center" colspan="2"><img src="assets/galeria/demo_pexels_4783865.png" alt="YOLO num vídeo do Pexels"><br><sub><b>Notebook 07</b> · o YOLO do notebook 00 num vídeo de chaminé do Pexels</sub></td>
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
| 01 | [**Vídeo e quadros**](notebooks/01_video_quadros.ipynb) | extração dos quadros · horário UTC · estabilização · escala em metros | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/01_video_quadros.ipynb) |
| 02 | [**Máscaras com o SAM**](notebooks/02_sam_mascaras.ipynb) | teste das indicações ao SAM (caixa e pontos) · propagação no vídeo · revisão · polígonos para o YOLO | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/02_sam_mascaras.ipynb) |
| 03 | [**YOLO de segmentação**](notebooks/03_yolo_segmentacao.ipynb) | teste no meu vídeo · área, comprimento e inclinação no tempo · fluxo óptico · super-resolução | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/03_yolo_segmentacao.ipynb) |
| 04 | [**Vento do ERA5**](notebooks/04_era5_vento.ipynb) | download pelo Copernicus CDS · vento no horário de cada quadro · vento projetado na imagem | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/04_era5_vento.ipynb) |
| 05 | [**OpenFOAM e ParaView**](notebooks/05_openfoam_paraview.ipynb) | simpleFoam · scalarTransportFoam com C = 1 na boca · resíduos · figura no ParaView | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/05_openfoam_paraview.ipynb) |
| 06 | [**Pluma observada x simulada**](notebooks/06_comparacao.ipynb) | pluma média do vídeo · pluma simulada na imagem · IoU e inclinação | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/06_comparacao.ipynb) |
| 07 | [**Demonstração**](notebooks/07_demonstracao.ipynb) | o YOLO na validação do pré-treino e num vídeo do Pexels | [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Colab">](https://colab.research.google.com/github/joao-araujoo/projeto-pluma/blob/main/notebooks/07_demonstracao.ipynb) |

## 📊 Resultados

### Validação do modelo

O modelo final é o `pluma_ajustado.pt`. A validação usa imagens e vídeos públicos que ficaram fora do treino, separados por câmera, por dia e por vídeo.

O 00 refaz só a validação do pré-treino.

<!-- validacao:inicio -->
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
<!-- validacao:fim -->

Os 48 alarmes falsos vêm todos de dois vídeos sem pluma, um deles com vapor de torres de resfriamento. Nos vídeos de fábrica à noite, o modelo erra mais do que nas câmeras do IJmond.

### No meu vídeo

Com confiança 0,25, o YOLO não marcou a pluma em nenhum dos 83 quadros do meu vídeo. A pluma tem uns 58 × 21 pixels e fica clara sobre um morro escuro, cercada de luzes acesas. As medidas da forma vêm das máscaras do SAM. Nas máscaras revisadas, a pluma fica inclinada para a direita em todos os quadros e muda pouco de um quadro para o seguinte.

<!-- resultados:inicio -->
| Atributo | Mediana | Faixa |
|---|:-:|:-:|
| Área (% do quadro) | 0,17 | 0,13 a 0,21 |
| Comprimento (m) | 31,5 | 25,0 a 36,3 |
| Largura (m) | 9,0 | 7,7 a 10,6 |
| Inclinação (°) | 74,1 | 71,4 a 76,4 |
| IoU entre quadros seguidos | 0,93 |  |
| Variação da área entre quadros seguidos (%) | 2,3 |  |
<!-- resultados:fim -->

Os metros usam a altura suposta da chaminé, 25 m, com incerteza de uns 25%.

Respostas das perguntas do relatório.

- P1. O YOLO encontra a pluma em condições difíceis? No meu vídeo, não. Por isso as medidas vêm do SAM.
- P2. A máscara representa a forma visível de modo consistente? A forma do SAM é estável, com IoU mediano de 0,93 entre quadros seguidos e 0,83 no pior par. Isso mostra estabilidade, não acerto, porque não há contorno à mão para comparar.
- P3. Como área, orientação e centroide variam no tempo? Pouco. A pluma ficou inclinada para a direita em todos os quadros, entre 71° e 76°. Entre quadros seguidos, a área variou 2,3%, a orientação mudou 0,4° e o centroide andou 0,4 pixel, em mediana.
- P4. O deslocamento visto na imagem é compatível com o vento? Sim, pelo lado da inclinação. Nos cinco níveis do ERA5, o vento projetado na imagem aponta para a direita, o mesmo lado da inclinação nos 83 quadros. Isso mostra compatibilidade, não causa.
- P5. A super-resolução ajuda sem criar erro? Não mudou a detecção. Nos 40 quadros testados, o YOLO não marcou a pluma no original, na bicúbica nem na Real-ESRGAN, e a Real-ESRGAN criou borda que não existe no vídeo.
- P6. A pluma observada é compatível com a simulada? Não. Numa malha de 25.804 células, com o vento convergido em 171 iterações, a pluma simulada ficou do mesmo lado, mas muito maior, com 3.349 m² contra 207 m², e chegou ao fim do domínio, a 175 m da chaminé. O IoU foi de 0,06 no limiar C* = 0,05, abaixo de 0,25.

## 🚀 Como rodar

1. Criar a pasta `MyDrive/projeto_pluma/`, pôr o vídeo em `videos/R01.mp4` e copiar para ela a `modelos_ficha/ficha_R01.csv` com o nome `ficha_videos.csv`. O vídeo vai junto do relatório entregue.
2. Copiar a pasta `modelos/` para `MyDrive/projeto_pluma/`.
3. Rodar os notebooks de 01 a 06 em ordem, cada um depois do anterior. O 03 e o 06 já vêm com os valores do relatório (`MODELO_TESTE = "pluma_ajustado.pt"`, `FONTE_MASCARA = "validada"` e `FATOR_SR = 2`). No 02, a revisão das máscaras vai em `REVISOR` e `CONFERIDOS`.
4. Ter conta no Copernicus CDS e aceitar no site a licença dos dois datasets do ERA5. Colar a chave quando o 04 pedir. Ela não fica salva no notebook.
5. O 05 grava cada caso em `resultados/openfoam/<caso>/caso_pluma_paraview.zip`. No ParaView do computador, abrir o `caso.foam` e rodar o `paraview_pluma.py` em View → Python Shell → Run Script.
6. O 07 é só uma demonstração e pode ser pulado. Ele não precisa do meu vídeo. Usa o `pluma_base.pt` de `modelos/`, o [vídeo do Pexels](https://www.pexels.com/video/smoke-coming-out-of-chimney-4783865/) salvo em `videos_demo/pexels_4783865.mp4` e, se houver, o dataset do pré-treino em `projeto_pluma/dataset_internet`, montado pelo `ferramentas/montar_dataset_pretreino.py`. Sem o dataset, ele pula a parte da validação.

O azimute e a distância da câmera não estão na ficha deste repositório. Eles estão no relatório e entram na ficha do Drive. Sem o azimute, o 04 passa ao 05 só a velocidade do vento, e o 05 e o 06 não saem iguais aos do relatório.

O 00 usa o dataset montado pelo `ferramentas/montar_dataset_pretreino.py`. Com `TREINAR = False`, que é o padrão, ele usa o `pluma_base.pt` salvo e só valida. Com `True`, treina de novo do zero.

## 📂 Pastas

| Pasta | O que tem |
|---|---|
| [**notebooks**](notebooks/README.md) | os notebooks 00 a 07 |
| [**modelos**](modelos/README.md) | os pesos do YOLO usados no 03 e no 07 |
| [**modelos_ficha**](modelos_ficha/README.md) | a ficha vazia e a ficha do meu vídeo |
| [**ferramentas**](ferramentas/README.md) | dataset do pré-treino, números e figuras do README |
| [**assets**](assets/README.md) | banner, galeria e origem dos números |

## 📜 Dados e licenças

| Dado | Autor ou fonte | Licença |
| --- | --- | --- |
| [IJmond Industrial Smoke Segmentation Dataset v3](https://doi.org/10.21942/uva.31847188.v3) | Hsu, Y.-C., University of Amsterdam | CC BY 4.0 |
| [Clouds-1000 v2](https://doi.org/10.17632/4pw8vfsnpx.2) | Martins, B. J. et al., Mendeley Data | CC BY 4.0 |
| [dataset v2](https://universe.roboflow.com/single-plan/dataset-qaiy1/dataset/2) | single plan, Roboflow Universe | CC BY 4.0 |
| ERA5 horário, [níveis únicos](https://doi.org/10.24381/cds.adbb2d47) e [níveis de pressão](https://doi.org/10.24381/cds.bd0915c6) | Copernicus Climate Change Service | CC BY 4.0 |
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

Uso também Ultralytics YOLO (AGPL-3.0), SAM 2 e MobileSAM (Apache 2.0), Real-ESRGAN (BSD-3-Clause), OpenFOAM (GPL-3.0) e ParaView (BSD-3-Clause).

## 🤝 Créditos

- Feito por João Pedro Araujo Costa, Unifesp ICT São José dos Campos, Modelagem Computacional, 2º semestre de 2026.
- Imagens, vídeos e programas de terceiros estão com autor e licença em [Dados e licenças](#-dados-e-licenças).
