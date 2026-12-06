"""Monta as figuras da galeria do README a partir das saídas dos notebooks.

- validacao_pretreino.jpg e demo_pexels_4783865.png vêm da pasta demonstracao/ do notebook 07 (só reduzo o tamanho).
- sam_recorte_R01.png e sam_recorte_R01.gif usam os quadros do notebook 01 (quadros/R01) e as máscaras do SAM do
  notebook 02 (anotacoes/mascaras). Mostro só um recorte apertado em volta da pluma, ampliado.
- serie_R01.png desenha a área, a inclinação e o centro da pluma em cada quadro, a partir de
  resultados/metricas_quadros.csv, que o notebook 03 grava com as máscaras do SAM.
- super_resolucao_R01.png põe lado a lado o recorte original, a bicúbica e a Real-ESRGAN que o notebook 03 grava em
  resultados/super_resolucao, no mesmo recorte apertado, com o contorno do SAM.

Uso   python ferramentas/figuras_readme.py --projeto <pasta do projeto> [--demonstracao <pasta>]
      [--super_resolucao <pasta resultados/super_resolucao do teste no meu vídeo>] [--recorte 68,326,150,357]
      [--recorte_sr 50,270,370,430]
"""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.ticker import FuncFormatter          # noqa: E402

AQUI = Path(__file__).resolve().parents[1]
SAIDA = AQUI / "assets" / "galeria"
AMPLIA = 6                   # o recorte tem uns 80 x 30 px, então amplio 6 vezes
COR = (0, 200, 255)          # contorno em amarelo (BGR)
COR_SR = (0, 220, 0)         # contorno do SAM na super-resolução, em verde (BGR)
GIF_MAX_MB = 2.0
QUADROS_SR = ["R01_f000009", "R01_f000012", "R01_f000015"]


def reduzir(origem, destino, largura):
    img = cv2.imread(str(origem))
    if img.shape[1] > largura:
        img = cv2.resize(img, (largura, round(img.shape[0] * largura / img.shape[1])), interpolation=cv2.INTER_AREA)
    if destino.suffix == ".jpg":
        cv2.imwrite(str(destino), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    else:
        cv2.imwrite(str(destino), img, [cv2.IMWRITE_PNG_COMPRESSION, 9])


def recorte_com_mascara(quadro, mascara, x0, y0, x1, y1, preencher=True, cor=COR):
    rec = cv2.resize(quadro[y0:y1, x0:x1], None, fx=AMPLIA, fy=AMPLIA, interpolation=cv2.INTER_CUBIC)
    m = cv2.resize(mascara[y0:y1, x0:x1].astype(np.uint8), None, fx=AMPLIA, fy=AMPLIA, interpolation=cv2.INTER_NEAREST)
    saida = rec.copy()
    if preencher:
        saida[m > 0] = (0.6 * saida[m > 0] + 0.4 * np.array(cor)).astype(np.uint8)
    contornos, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(saida, contornos, -1, cor, 2)
    return rec, saida


def virgula(casas):
    return FuncFormatter(lambda v, _: f"{v:.{casas}f}".replace(".", ","))


def serie(projeto, video):
    """Área, inclinação e centro horizontal da pluma em cada quadro, com as máscaras do SAM."""
    linhas = [r for r in csv.DictReader(open(projeto / "resultados" / "metricas_quadros.csv", encoding="utf-8"))
              if r["video_id"] == video and float(r["area_px"] or 0) > 0]
    if {r["fonte_mascara"] for r in linhas} != {"validada"}:
        raise SystemExit("metricas_quadros.csv não está só com a máscara conferida do SAM")
    t = np.array([float(r["tempo_s"]) for r in linhas])
    paineis = [("area_percentual", "Área da pluma (% do quadro)", 2),
               ("inclinacao_graus", "Inclinação (°, positivo para a direita)", 0),
               ("centro_x_px", "Centro horizontal na imagem (px)", 0)]
    fig, eixos = plt.subplots(len(paineis), 1, figsize=(10, 6.2), sharex=True, dpi=110)
    for ax, (col, titulo, casas) in zip(eixos, paineis):
        ax.plot(t, [float(r[col]) for r in linhas], color="#0e7c86", lw=1.6, marker="o", ms=2.6)
        ax.set_title(titulo, loc="left", fontsize=11)
        ax.yaxis.set_major_formatter(virgula(casas))
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    eixos[-1].set_xlabel("tempo no vídeo (s)")
    eixos[-1].xaxis.set_major_formatter(virgula(0))
    fig.tight_layout()
    destino = SAIDA / f"serie_{video}.png"
    fig.savefig(destino, facecolor="white")
    plt.close(fig)
    print(f"série com {len(linhas)} quadros, de {t.min():.1f} a {t.max():.1f} s")


def super_resolucao(pasta_sr, projeto, recorte_sr, x0, y0, x1, y1):
    """Original, bicúbica e Real-ESRGAN no recorte apertado, com o contorno do SAM. As três imagens do 03 têm o
    tamanho do recorte do teste (recorte_sr), então só desloco as coordenadas."""
    rx, ry = recorte_sr[0], recorte_sr[1]
    linhas = []
    for q in QUADROS_SR:
        m = cv2.imread(str(projeto / "anotacoes" / "mascaras" / f"{q}.png"), cv2.IMREAD_GRAYSCALE) > 0
        m = m[recorte_sr[1]:recorte_sr[3], recorte_sr[0]:recorte_sr[2]]
        original = cv2.imread(str(projeto / "quadros" / "R01" / f"{q}.jpg"))[recorte_sr[1]:recorte_sr[3],
                                                                             recorte_sr[0]:recorte_sr[2]]
        celulas = []
        for versao in ["original", "bicubica", "Real-ESRGAN"]:
            img = cv2.imread(str(pasta_sr / f"{q}_{versao}.png"))
            if img.shape[:2] != m.shape:
                raise SystemExit(f"{q}_{versao}.png não tem o tamanho do recorte do teste")
            if versao == "original" and np.abs(img.astype(int) - original.astype(int)).mean() > 3:
                raise SystemExit(f"{q}_original.png não bate com o quadro do 01 no recorte {recorte_sr}")
            celulas.append(recorte_com_mascara(img, m, x0 - rx, y0 - ry, x1 - rx, y1 - ry, preencher=False,
                                               cor=COR_SR)[1])
        sep = np.full((celulas[0].shape[0], 8, 3), 255, np.uint8)
        linhas.append(np.hstack([celulas[0], sep, celulas[1], sep, celulas[2]]))
    branco = np.full((8, linhas[0].shape[1], 3), 255, np.uint8)
    corpo = np.vstack(sum([[l, branco] for l in linhas], [])[:-1])
    # faixa de cima com o nome de cada coluna
    largura_col = celulas[0].shape[1]
    faixa = Image.new("RGB", (corpo.shape[1], 44), "white")
    desenho = ImageDraw.Draw(faixa)
    fonte = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), 24)
    for k, nome in enumerate(["original", "bicúbica", "Real-ESRGAN"]):
        centro = k * (largura_col + 8) + largura_col / 2
        desenho.text((centro, 22), nome, fill=(30, 30, 30), font=fonte, anchor="mm")
    faixa = cv2.cvtColor(np.asarray(faixa), cv2.COLOR_RGB2BGR)
    destino = SAIDA / "super_resolucao_R01.png"
    cv2.imwrite(str(destino), np.vstack([faixa, corpo]), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(f"super-resolução com {len(linhas)} quadros")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--projeto", required=True)
    ap.add_argument("--demonstracao", help="pasta demonstracao/ do notebook 07")
    ap.add_argument("--super_resolucao", help="pasta resultados/super_resolucao do teste no meu vídeo")
    ap.add_argument("--recorte_sr", default="50,270,370,430", help="recorte do teste do 03 em que estão as imagens da super-resolução")
    ap.add_argument("--recorte", default="68,326,150,357", help="x0,y0,x1,y1 em pixels do quadro")
    ap.add_argument("--video", default="R01")
    a = ap.parse_args()
    projeto = Path(a.projeto)
    x0, y0, x1, y1 = [int(v) for v in a.recorte.split(",")]
    SAIDA.mkdir(parents=True, exist_ok=True)

    if a.demonstracao:
        demo = Path(a.demonstracao)
        reduzir(demo / "validacao_pretreino.png", SAIDA / "validacao_pretreino.jpg", 900)
        reduzir(demo / "demo_4783865_quadros.png", SAIDA / "demo_pexels_4783865.png", 1600)

    mascaras = sorted((projeto / "anotacoes" / "mascaras").glob(f"{a.video}_f*.png"))
    pares = []
    for arq in mascaras:
        quadro = cv2.imread(str(projeto / "quadros" / a.video / f"{arq.stem}.jpg"))
        m = cv2.imread(str(arq), cv2.IMREAD_GRAYSCALE) > 0
        pares.append((quadro, m))
    fora = max(int(m.sum() - m[y0:y1, x0:x1].sum()) for _, m in pares)
    print(f"{len(pares)} quadros com máscara; no máximo {fora} px da máscara ficam fora do recorte")

    # figura parada com 4 quadros espalhados no tempo, original e com a máscara
    linhas = []
    for i in np.linspace(0, len(pares) - 1, 4).round().astype(int):
        rec, com = recorte_com_mascara(*pares[i], x0, y0, x1, y1)
        linhas.append(np.hstack([rec, np.full((rec.shape[0], 8, 3), 255, np.uint8), com]))
    branco = np.full((8, linhas[0].shape[1], 3), 255, np.uint8)
    cv2.imwrite(str(SAIDA / f"sam_recorte_{a.video}.png"), np.vstack(sum([[l, branco] for l in linhas], [])[:-1]))

    # GIF com todos os quadros, no ritmo do vídeo (1 quadro a cada 0,1 s)
    quadros_gif = [Image.fromarray(cv2.cvtColor(recorte_com_mascara(*p, x0, y0, x1, y1, preencher=False)[1],
                                                cv2.COLOR_BGR2RGB)).quantize(64) for p in pares]
    gif = SAIDA / f"sam_recorte_{a.video}.gif"
    quadros_gif[0].save(gif, save_all=True, append_images=quadros_gif[1:], duration=100, loop=0, optimize=True)
    mb = gif.stat().st_size / 1e6
    print(f"GIF com {len(quadros_gif)} quadros e {mb:.2f} MB")
    if mb > GIF_MAX_MB:
        raise SystemExit(f"o GIF passou de {GIF_MAX_MB} MB")

    serie(projeto, a.video)
    if a.super_resolucao:
        pasta_sr = Path(a.super_resolucao)
        recorte_sr = [int(v) for v in a.recorte_sr.split(",")]
        super_resolucao(pasta_sr, projeto, recorte_sr, x0, y0, x1, y1)

    for p in sorted(SAIDA.iterdir()):
        print(" ", p.relative_to(AQUI).as_posix(), f"{p.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
