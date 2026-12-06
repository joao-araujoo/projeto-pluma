"""
Monta o dataset do pré-treino (notebook 00, FONTE_DATASET = "pasta") juntando lotes de origens diferentes
num só dataset YOLO de segmentação, com uma classe só, pluma.

Cada lote é uma linha de um CSV (exemplo em ferramentas/lotes_pretreino_exemplo.csv) com as colunas abaixo.
  nome          nome curto do lote (vai no nome dos arquivos)
  tipo          "mascara": pasta de imagens + pasta de máscaras PNG com o mesmo nome (pixel > 0 = pluma)
                "yolo": exportação YOLO de segmentação (pastas */images e */labels e um data.yaml com os nomes)
                "fundo": só imagens, sem pluma (nuvem, neblina, vapor); entram com rótulo vazio
  imagens       pasta das imagens (no tipo "yolo", a pasta do data.yaml)
  mascaras      pasta das máscaras (só no tipo "mascara")
  classes_pluma nomes das classes que viram pluma, separados por |, no tipo "yolo" (vazio = todas)
  classes_fundo nomes das classes que não são pluma, como Steam. O polígono sai e a área vira fundo
  n_com_pluma   quantas imagens com pluma sortear (vazio = todas)
  n_sem_pluma   quantas imagens sem pluma sortear (vazio = todas; 0 = nenhuma)
  agrupamento   "sequencia" (padrão: mesmo vídeo), "camera_data" (mesma câmera no mesmo dia, nomes como
                camera__2024-09-11T16-37-54Z_... ou Cam_18_SmokeVideo20241106...) ou "mes_exif" (mês da foto,
                lido do EXIF), para a divisão
  so_treino     "sim" para mandar o lote inteiro para o treino (ex.: fotos de minuto em minuto, só negativos)
  val_grupos    grupos que vão inteiros para a validação, separados por | (ex.: 2021-06); os outros vão para o treino
  n_validacao   quantas imagens sortear desses grupos para a validação (vazio = todas)
  sem_aumento   "sim" (tipo "yolo"): quadro que aparece mais de uma vez com o mesmo nome de origem (cópias
                aumentadas do Roboflow, giradas, espelhadas ou com ruído) fica de fora, com todas as cópias
  fundo_so_classes  "sim" (tipo "yolo"): as imagens sem pluma saem só das que têm alguma classe de classes_fundo
                marcada (ex.: só Steam); as que não têm rótulo nenhum ficam de fora
  area_min, area_max  (tipo "mascara") fração da imagem que a máscara ocupa, por exemplo 0.0005 e 0.01. Imagem com
                pluma fora da faixa sai antes do sorteio (vazias, sem filtro)
  usadas_em     origem_imagens.csv de outro dataset. As imagens originais listadas nele saem antes do sorteio,
                para um lote novo não repetir imagem de um lote anterior
  grupos_de     origem_imagens.csv de outro dataset. Um grupo que já está nele vai para a mesma parte (treino ou
                validação); só os grupos novos são sorteados para a validação
  titulo, versao, link, autor, licenca, licenca_url, acesso_em, modificacoes, observacoes
                origem do lote, que o notebook 00 passa para fontes_internet.csv

Linhas do CSV cujo nome começa com # são ignoradas (lote desligado, guardado como referência).

--excluir aponta para um ou mais arquivos com nomes de imagens originais (uma por linha, # para comentário).
Elas saem depois do sorteio, sem reposição, e o lote fica menor.

Grava no destino images/{train,val}, labels/{train,val}, data.yaml (sem caminho absoluto, para rodar no Colab),
fontes_lotes.csv (um lote por linha) e origem_imagens.csv (uma imagem por linha, de onde veio e para onde foi).

Uso   python ferramentas/montar_dataset_pretreino.py --lotes lotes.csv --destino .../projeto_pluma/dataset_internet
      [--excluir exclusoes_ijmond.txt exclusoes_single_plan.txt]
"""
import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp"}
LADO_MAX = 1280   # imagens maiores são reduzidas ao copiar (os rótulos são normalizados, não mudam)
QUALIDADE_JPEG = 92


def grupo_de(nome, agrupamento="sequencia"):
    """Imagens do mesmo vídeo (ou da mesma câmera no mesmo dia, ou do mesmo mês) ficam no mesmo grupo."""
    if agrupamento == "mes_exif":
        data = Image.open(nome).getexif().get(306, "") if Path(nome).exists() else ""   # DateTime, "2021:06:03 10:05:00"
        if data:
            return data[:7].replace(":", "-")
    s = re.sub(r"\.rf\.[0-9a-f]+", "", Path(nome).stem)
    if agrupamento == "camera_data":
        m = re.match(r"(.+?)__(\d{4}-\d{2}-\d{2})", s)   # IJmond: kooks_2__2024-09-11T...
        if m:
            return f"{m.group(1)}__{m.group(2)}"
        m = re.match(r"(Cam_\d+)_(?:SmokeVideo)?(\d{4})(\d{2})(\d{2})", s)   # single plan: Cam_18_SmokeVideo20241106...
        if m:
            return f"{m.group(1)}__{m.group(2)}-{m.group(3)}-{m.group(4)}"
    s = re.sub(r"_crop_\d+$", "", s)
    s = re.sub(r"_(jpg|jpeg|png)$", "", s)
    s = re.sub(r"_?frame_?\d+$", "", s)
    s = re.sub(r"_\d+$", "", s)
    return s


def mascara_para_poligonos(m, fracao_min=0.01):
    # contornos externos, sem pedaços menores que 1% da área, como no notebook 02
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total = max(int(m.sum()), 1)
    saida = []
    for c in cnts:
        if cv2.contourArea(c) < fracao_min * total:
            continue
        aprox = cv2.approxPolyDP(c, 0.002 * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(aprox) >= 3:
            saida.append(aprox)
    return saida


def itens_mascara(lote):
    pasta_img, pasta_m = Path(lote["imagens"]), Path(lote["mascaras"])
    a_min = float(lote["area_min"]) if (lote.get("area_min") or "").strip() else None
    a_max = float(lote["area_max"]) if (lote.get("area_max") or "").strip() else None
    fora_area = 0
    for img in sorted(p for p in pasta_img.iterdir() if p.suffix.lower() in EXTENSOES):
        arq_m = next((pasta_m / (img.stem + e) for e in [".png", ".jpg"] if (pasta_m / (img.stem + e)).exists()), None)
        if arq_m is None:
            print(f"  [aviso] sem máscara: {img.name}")
            continue
        m = cv2.imread(str(arq_m), cv2.IMREAD_GRAYSCALE) > 0   # as duas opacidades (155 e 255) viram pluma
        h, w = m.shape
        fracao = float(m.mean())
        if fracao > 0 and ((a_min is not None and fracao <= a_min) or (a_max is not None and fracao > a_max)):
            fora_area += 1   # pluma fora da faixa de área do lote: sai antes do sorteio
            continue
        linhas = ["0 " + " ".join(f"{x / w:.5f} {y / h:.5f}" for x, y in p) for p in mascara_para_poligonos(m)]
        yield img, linhas
    if a_min is not None or a_max is not None:
        print(f"  fora da faixa de área ({a_min} a {a_max} da imagem): {fora_area} imagens com pluma")


def itens_yolo(lote):
    raiz = Path(lote["imagens"])
    cfg = yaml.safe_load((raiz / "data.yaml").read_text(encoding="utf-8"))
    nomes = cfg["names"]
    nomes = dict(enumerate(nomes)) if isinstance(nomes, list) else {int(k): v for k, v in nomes.items()}
    pluma = {s.strip().lower() for s in (lote.get("classes_pluma") or "").split("|") if s.strip()}
    fundo = {s.strip().lower() for s in (lote.get("classes_fundo") or "").split("|") if s.strip()}
    vira_pluma = {i for i, n in nomes.items() if (not pluma or n.lower() in pluma) and n.lower() not in fundo}
    desconhecidas = {n for i, n in nomes.items() if i not in vira_pluma and n.lower() not in fundo}
    if desconhecidas:
        print(f"  [aviso] classes que não são pluma nem fundo, tratadas como fundo: {sorted(desconhecidas)}")
    print(f"  classes -> pluma: {sorted(nomes[i] for i in vira_pluma)}; -> fundo: {sorted(n for n in nomes.values() if n.lower() in fundo)}")
    ids_fundo = {i for i, n in nomes.items() if n.lower() in fundo}
    sem_aumento = (lote.get("sem_aumento") or "").strip().lower() in {"sim", "s", "1", "true"}
    fundo_so_classes = (lote.get("fundo_so_classes") or "").strip().lower() in {"sim", "s", "1", "true"}
    todas = sorted(p for p in raiz.rglob("*") if p.suffix.lower() in EXTENSOES and "images" in p.parts)
    # o Roboflow grava cada cópia aumentada como nome_original.rf.<código>, então nome repetido é cópia
    copias = {}
    for p in todas:
        s = re.sub(r"\.rf\.[0-9a-f]+", "", p.stem)
        copias[s] = copias.get(s, 0) + 1
    n_aum = n_vazias = 0
    for img in todas:
        if sem_aumento and copias[re.sub(r"\.rf\.[0-9a-f]+", "", img.stem)] > 1:
            n_aum += 1
            continue
        partes = list(img.parts)
        k = len(partes) - 1 - partes[::-1].index("images")
        rot = Path(*partes[:k], "labels", *partes[k + 1:]).with_suffix(".txt")
        linhas, so_caixa, tem_fundo = [], False, False
        if rot.exists():
            for l in rot.read_text(encoding="utf-8").split("\n"):
                v = l.split()
                if v and int(v[0]) in ids_fundo:
                    tem_fundo = True
                if not v or int(v[0]) not in vira_pluma:
                    continue
                if len(v) >= 7:
                    linhas.append("0 " + " ".join(v[1:]))
                else:
                    so_caixa = True   # pluma marcada só com caixa: sem a máscara, a imagem não entra
        if so_caixa and not linhas:
            continue
        if fundo_so_classes and not linhas and not tem_fundo:
            n_vazias += 1   # sem rótulo nenhum: pode ser fundo ou pluma que ninguém marcou
            continue
        yield img, linhas
    if n_aum or n_vazias:
        print(f"  fora: {n_aum} cópias aumentadas, {n_vazias} imagens sem rótulo nenhum")


def itens_fundo(lote):
    for img in sorted(p for p in Path(lote["imagens"]).rglob("*") if p.suffix.lower() in EXTENSOES):
        yield img, []


def copiar_imagem(origem, destino):
    img = cv2.imread(str(origem))
    if img is None:
        return False
    escala = min(1.0, LADO_MAX / max(img.shape[:2]))
    if escala < 1:
        img = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(destino.with_suffix(".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, QUALIDADE_JPEG])
    return True


def ler_exclusoes(arqs):
    return {l.split("#")[0].strip() for arq in arqs for l in Path(arq).read_text(encoding="utf-8").split("\n")
            if l.split("#")[0].strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lotes", required=True)
    ap.add_argument("--destino", required=True)
    ap.add_argument("--excluir", nargs="+", default=[], help="arquivos com nomes de imagens originais que não entram")
    ap.add_argument("--fracao_val", type=float, default=0.15)
    ap.add_argument("--semente", type=int, default=42)
    a = ap.parse_args()
    destino = Path(a.destino)
    if destino.exists():
        raise SystemExit(f"{destino} já existe: escolha outro destino ou apague antes (nada é sobrescrito).")
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (destino / sub).mkdir(parents=True)
    rng = np.random.default_rng(a.semente)
    exclusoes = ler_exclusoes(a.excluir)
    # linha que começa com # é lote desligado (fica no CSV só como referência)
    lotes = [l for l in csv.DictReader(open(a.lotes, encoding="utf-8")) if not l["nome"].strip().startswith("#")]
    fontes, origem = [], []
    for lote in lotes:
        print(f"lote {lote['nome']} ({lote['tipo']})")
        itens = list({"mascara": itens_mascara, "yolo": itens_yolo, "fundo": itens_fundo}[lote["tipo"]](lote))
        if (lote.get("usadas_em") or "").strip():   # imagens que já estão em outro dataset saem antes do sorteio
            usadas = {r["arquivo_original"] for r in csv.DictReader(open(lote["usadas_em"].strip(), encoding="utf-8"))}
            antes = len(itens)
            itens = [x for x in itens if x[0].name not in usadas]
            print(f"  {antes - len(itens)} imagens já usadas em {Path(lote['usadas_em'].strip()).parent.name} saem antes do sorteio")
        com = [x for x in itens if x[1]]
        sem = [x for x in itens if not x[1]]
        agrupamento = (lote.get("agrupamento") or "sequencia").strip()
        so_treino = (lote.get("so_treino") or "").strip().lower() in {"sim", "s", "1", "true"}
        val_fixos = {g.strip() for g in (lote.get("val_grupos") or "").split("|") if g.strip()}
        caminho = (lambda img: str(img)) if agrupamento == "mes_exif" else (lambda img: img.name)
        if val_fixos:   # bloco separado no tempo: os grupos escolhidos vão para a validação, o resto para o treino
            no_val = [x for x in itens if grupo_de(caminho(x[0]), agrupamento) in val_fixos]
            itens = [x for x in itens if x not in no_val]
            com = [x for x in itens if x[1]]
            sem = [x for x in itens if not x[1]]
        escolhidos = []
        for lista, coluna in [(com, "n_com_pluma"), (sem, "n_sem_pluma")]:
            n = int(lote[coluna]) if (lote.get(coluna) or "").strip() else len(lista)
            idx = rng.choice(len(lista), min(n, len(lista)), replace=False) if lista and n > 0 else []
            escolhidos += [lista[i] for i in sorted(idx)]
        if val_fixos:
            n = int(lote["n_validacao"]) if (lote.get("n_validacao") or "").strip() else len(no_val)
            idx = rng.choice(len(no_val), min(n, len(no_val)), replace=False) if no_val and n > 0 else []
            escolhidos += [no_val[i] for i in sorted(idx)]
        # exclusões depois do sorteio, sem repor
        fora = [x for x in escolhidos if x[0].name in exclusoes]
        escolhidos = [x for x in escolhidos if x[0].name not in exclusoes]
        if fora:
            print(f"  {len(fora)} imagens sorteadas tiradas pela lista de exclusão")
        # divisão por grupo, os grupos sorteados (ou os escolhidos em val_grupos) vão inteiros para a validação
        grupos = sorted({grupo_de(caminho(img), agrupamento) for img, _ in escolhidos})
        herdados = {}
        if (lote.get("grupos_de") or "").strip():   # grupo que já existe noutro dataset fica na mesma parte
            herdados = {r["grupo"]: r["parte"] for r in csv.DictReader(open(lote["grupos_de"].strip(), encoding="utf-8"))}
        if val_fixos:
            grupos_val = val_fixos & set(grupos)
        else:
            novos = [g for g in grupos if g not in herdados]
            n_val = 0 if so_treino or len(novos) < 2 else max(1, int(round(a.fracao_val * len(novos))))
            grupos_val = set(rng.choice(novos, n_val, replace=False)) if n_val else set()
            grupos_val |= {g for g in grupos if herdados.get(g) == "val"}
            if herdados:
                print(f"  {len(grupos) - len(novos)} grupos herdados de {Path(lote['grupos_de'].strip()).parent.name} "
                      f"({sum(1 for g in grupos if herdados.get(g) == 'val')} na validação), {len(novos)} grupos novos")
        cont = {"train": [0, 0], "val": [0, 0]}
        for i, (img, linhas) in enumerate(escolhidos):
            grupo = grupo_de(caminho(img), agrupamento)
            parte = "val" if grupo in grupos_val else "train"
            nome = f"{lote['nome']}_{i:05d}"
            if not copiar_imagem(img, destino / "images" / parte / nome):
                print(f"  [aviso] não abriu: {img.name}")
                continue
            (destino / "labels" / parte / f"{nome}.txt").write_text("\n".join(linhas) + ("\n" if linhas else ""), encoding="utf-8")
            cont[parte][0 if linhas else 1] += 1
            origem.append({"nome_novo": f"{nome}.jpg", "lote": lote["nome"], "arquivo_original": img.name,
                           "pasta_original": str(img.parent.relative_to(Path(lote["imagens"]))) if img.parent != Path(lote["imagens"]) else "",
                           "grupo": grupo, "parte": parte, "poligonos": len(linhas), "com_pluma": bool(linhas),
                           "nota": (lote.get("nota_validacao") or "") if parte == "val" and val_fixos else ""})
        n_com, n_sem = sum(c[0] for c in cont.values()), sum(c[1] for c in cont.values())
        print(f"  treino: {cont['train'][0]} com pluma, {cont['train'][1]} sem | validação: {cont['val'][0]} com, {cont['val'][1]} sem"
              f" | {len(grupos)} grupos ({agrupamento}), {len(grupos_val)} na validação")
        fontes.append({"tipo": "dataset de imagens", "origem": f"lote {lote['nome']}: {lote.get('titulo', '')}".strip(": "),
                       "versao": lote.get("versao", ""), "link": lote.get("link", ""), "autor": lote.get("autor", ""),
                       "licenca": lote.get("licenca", ""), "licenca_url": lote.get("licenca_url", ""),
                       "acesso_em": lote.get("acesso_em", ""), "modificacoes": lote.get("modificacoes", ""),
                       "uso": "pré-treino do YOLO (notebook 00)",
                       "observacoes": "; ".join(x for x in [lote.get("observacoes", ""),
                                                             f"{n_com} imagens com pluma e {n_sem} sem pluma",
                                                             f"{len(fora)} tiradas pela lista de exclusão" if fora else ""] if x)})
    # sem "path", a Ultralytics usa a pasta do próprio data.yaml, então o dataset funciona em qualquer máquina
    (destino / "data.yaml").write_text(yaml.safe_dump({"train": "images/train", "val": "images/val", "names": {0: "pluma"}},
                                                      sort_keys=False), encoding="utf-8")
    for nome_arq, linhas in [("fontes_lotes.csv", fontes), ("origem_imagens.csv", origem)]:
        with open(destino / nome_arq, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(linhas[0]))
            w.writeheader()
            w.writerows(linhas)
    print("dataset em", destino)


if __name__ == "__main__":
    main()
