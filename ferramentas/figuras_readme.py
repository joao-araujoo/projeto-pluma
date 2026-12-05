"""Reduz as figuras do notebook 07 para a galeria do README.

validacao_pretreino.jpg e demo_pexels_4783865.png vêm da pasta demonstracao/ do notebook 07. Só reduzo o tamanho.
A figura do modelo final na validação sai do ferramentas/figura_validacao_final.py.

Uso   python ferramentas/figuras_readme.py --demonstracao <pasta demonstracao/ do notebook 07>
"""
import argparse
from pathlib import Path

import cv2

AQUI = Path(__file__).resolve().parents[1]
SAIDA = AQUI / "assets" / "galeria"


def reduzir(origem, destino, largura):
    img = cv2.imread(str(origem))
    if img is None:
        raise SystemExit(f"não achei {origem.name}")
    if img.shape[1] > largura:
        img = cv2.resize(img, (largura, round(img.shape[0] * largura / img.shape[1])), interpolation=cv2.INTER_AREA)
    if destino.suffix == ".jpg":
        cv2.imwrite(str(destino), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    else:
        cv2.imwrite(str(destino), img, [cv2.IMWRITE_PNG_COMPRESSION, 9])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demonstracao", required=True, help="pasta demonstracao/ do notebook 07")
    a = ap.parse_args()
    demo = Path(a.demonstracao)
    SAIDA.mkdir(parents=True, exist_ok=True)
    reduzir(demo / "validacao_pretreino.png", SAIDA / "validacao_pretreino.jpg", 900)
    reduzir(demo / "demo_4783865_quadros.png", SAIDA / "demo_pexels_4783865.png", 1600)
    for p in sorted(SAIDA.iterdir()):
        print(" ", p.relative_to(AQUI).as_posix(), f"{p.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
