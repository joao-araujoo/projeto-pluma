"""Figura do modelo final em três imagens da validação, de dia, à noite e no vapor de torres de resfriamento.

Cada linha mostra a imagem, a previsão do YOLO em vermelho e o rótulo do dataset em verde, com conf 0,25 e o tamanho
de entrada do treino. A lista diz quais imagens entram (colunas papel e imagem; papel é dia, noite ou vapor) e foi
escolhida pela mediana de cada grupo, sem olhar o resultado do vídeo.

Uso   python ferramentas/figura_validacao_final.py --modelo modelos/pluma_ajustado.pt --dataset <pasta do dataset do 00>
      --lista <csv com papel e imagem> --saida assets/galeria/validacao_final.jpg
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO
from ultralytics.utils import ops

TITULO = {"dia": "de dia,\ncâmera do IJmond", "noite": "à noite, vídeo\nde fábrica do Pexels",
          "vapor": "vapor de torres de\nresfriamento, sem pluma"}


def rotulo(arq_rot, h, w):
    m = np.zeros((h, w), np.uint8)
    if arq_rot.exists():
        for linha in arq_rot.read_text().split("\n"):
            v = linha.split()[1:]
            if len(v) >= 6:
                cv2.fillPoly(m, [(np.array(v, float).reshape(-1, 2) * [w, h]).astype(np.int32)], 1)
    return m.astype(bool)


def prevista(resultado, h, w):
    if resultado.masks is None or len(resultado.masks.data) == 0:
        return np.zeros((h, w), bool)
    return (ops.scale_masks(resultado.masks.data[None].float(), (h, w))[0] > 0.5).any(dim=0).cpu().numpy()


def pintar(img_rgb, mascara, cor):
    saida = img_rgb.copy()
    saida[mascara] = (0.45 * saida[mascara] + 0.55 * np.array(cor)).astype(np.uint8)
    return saida


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--dataset", required=True, help="pasta com images/val e labels/val")
    ap.add_argument("--lista", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=960)
    a = ap.parse_args()
    modelo = YOLO(a.modelo)
    lista = pd.read_csv(a.lista).set_index("papel").loc[["dia", "noite", "vapor"]].reset_index()
    ds = Path(a.dataset)
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 7.8), squeeze=False)
    for linha_ax, e in zip(axs, lista.itertuples()):
        arq = ds / "images" / "val" / e.imagem
        img = cv2.cvtColor(cv2.imread(str(arq)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        pred = prevista(modelo.predict(img[:, :, ::-1], conf=a.conf, imgsz=a.imgsz, device="cpu", verbose=False)[0], h, w)
        gt = rotulo(ds / "labels" / "val" / f"{arq.stem}.txt", h, w)
        if gt.any():
            texto = f"IoU {np.logical_and(pred, gt).sum() / np.logical_or(pred, gt).sum():.2f}"
        else:
            texto = f"alarme falso,\n{100 * pred.mean():.1f}% marcado"
        print(e.papel, e.imagem, texto.replace("\n", " "))
        for ax, im, titulo in zip(linha_ax, [img, pintar(img, pred, (230, 40, 40)), pintar(img, gt, (40, 200, 60))],
                                  [TITULO[e.papel], "previsão\n" + texto.replace(".", ","),
                                   "rótulo do dataset" + ("" if gt.any() else ",\nvazio")]):
            ax.imshow(im)
            ax.set_title(titulo, fontsize=11)
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(a.saida, dpi=220, bbox_inches="tight", pil_kwargs={"quality": 90})
    print("gravado", Path(a.saida).name)


if __name__ == "__main__":
    main()
