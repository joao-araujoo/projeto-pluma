"""Gera os números do README (etapa do modelo) a partir dos arquivos de origem e grava a origem de cada um.

Escreve no README.md, entre <!-- numeros:inicio --> e <!-- numeros:fim -->, e entre <!-- resultados:inicio --> e
<!-- resultados:fim -->. Grava também assets/numeros_origem.csv com o valor, o que gera o arquivo de origem e a regra.
Sem --escrever, só mostra.

Uso   python ferramentas/numeros_readme.py --dataset <pasta do dataset do treino> --base <json do pluma_base.pt>
      --validacao <json da validação do pluma_ajustado.pt> --grupos <csv da validação por grupo> [--escrever]

--dataset é a pasta do dataset do 00 (resumo.json e origem_imagens.csv). --base é o .json que o 00 grava ao lado do
pluma_base.pt. --validacao é o resultado da validação do pluma_ajustado.pt no mesmo dataset, com a validação padrão da
Ultralytics (imgsz 960) e a previsão com conf 0,25 por imagem. --grupos é a mesma validação separada por família.
"""
import argparse
import csv
import json
import re
from pathlib import Path

AQUI = Path(__file__).resolve().parents[1]
README = AQUI / "README.md"
ORIGEM_DATASET = "notebooks/00_pretreino_internet.ipynb, no dataset do treino ({})"
ORIGEM_BASE = "notebooks/00_pretreino_internet.ipynb, que valida o modelos/pluma_base.pt (TREINAR = False)"
ORIGEM_FINAL = ("validação do modelos/pluma_ajustado.pt no dataset do treino, padrão da Ultralytics em 960 px e "
                "previsão com conf 0,25 por imagem")


def br(x, casas=0):
    """Número no jeito brasileiro (1.234,5)."""
    s = f"{x:,.{casas}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x):
    return f"{br(100 * x)}%"


def numeros(dataset, base, val, grupos):
    topo = []    # (valor mostrado, texto, valor bruto, origem, regra)
    res = []     # (medida, valor mostrado, valor bruto, origem, regra)
    nbs = sorted((AQUI / "notebooks").glob("*.ipynb"))
    topo.append((br(len(nbs)), "notebooks", len(nbs), "notebooks/*.ipynb", "arquivos .ipynb na pasta"))
    origem = list(csv.DictReader(open(dataset / "origem_imagens.csv", encoding="utf-8")))
    videos = {re.sub(r"_f\d+\.\w+$", "", r["arquivo_original"]) for r in origem
              if r["fonte"] != "sint" and re.search(r"_f\d+\.\w+$", r["arquivo_original"])}
    topo.append((br(len(videos)), "vídeos públicos", len(videos), ORIGEM_DATASET.format("origem_imagens.csv"),
                 "vídeos distintos em arquivo_original (<vídeo>_f000123)"))
    resumo = json.loads((dataset / "resumo.json").read_text(encoding="utf-8"))
    topo.append((br(resumo["treino"]), "imagens de treino", resumo["treino"], ORIGEM_DATASET.format("resumo.json"),
                 "chave treino"))
    topo.append((br(resumo["validacao"]), "imagens de validação", resumo["validacao"],
                 ORIGEM_DATASET.format("resumo.json"), "chave validacao"))
    m = val["validacao_padrao_ultralytics"]["mascara"]
    topo.append((br(m["mAP50"], 2), "mAP@0,5 da máscara do modelo final", m["mAP50"], ORIGEM_FINAL,
                 "validacao_padrao_ultralytics.mascara.mAP50"))

    b = base["metricas_validacao"]
    res.append(("mAP@0,5 da máscara, pré-treino, na validação do pré-treino", br(b["mascara_mAP50"], 2),
                b["mascara_mAP50"], ORIGEM_BASE, "metricas_validacao.mascara_mAP50"))
    res.append(("mAP@0,5 da máscara, modelo final", f"{br(m['mAP50'], 2)} em {int(val['total']['quadros'])} imagens",
                m["mAP50"], ORIGEM_FINAL, "validacao_padrao_ultralytics.mascara.mAP50"))
    res.append(("mAP@0,5:0,95 da máscara, modelo final", br(m["mAP50_95"], 2), m["mAP50_95"], ORIGEM_FINAL,
                "validacao_padrao_ultralytics.mascara.mAP50_95"))
    t = val["total"]
    res.append(("Quadros com pluma em que a máscara acertou (IoU ≥ 0,5)",
                f"{pct(t['revocacao_iou_maior_ou_igual_050'])} de {int(t['quadros_com_pluma'])}",
                t["revocacao_iou_maior_ou_igual_050"], ORIGEM_FINAL, "total.revocacao_iou_maior_ou_igual_050"))
    res.append(("Plumas pequenas (menos de 0,5% do quadro) acertadas",
                f"{pct(t['pequenas_revocacao_iou_maior_ou_igual_050'])} de {int(t['plumas_pequenas'])}",
                t["pequenas_revocacao_iou_maior_ou_igual_050"], ORIGEM_FINAL,
                "total.pequenas_revocacao_iou_maior_ou_igual_050"))
    res.append(("Plumas pequenas com alguma parte marcada", pct(t["pequenas_deteccao_iou_maior_que_0"]),
                t["pequenas_deteccao_iou_maior_que_0"], ORIGEM_FINAL, "total.pequenas_deteccao_iou_maior_que_0"))
    res.append(("Quadros sem pluma com alarme falso",
                f"{int(t['sem_pluma_com_deteccao'])} de {int(t['quadros_sem_pluma'])}", t["sem_pluma_com_deteccao"],
                ORIGEM_FINAL, "total.sem_pluma_com_deteccao"))

    fam = {r["nome"]: r for r in grupos if r["nivel"] == "familia"}
    por_grupo = []   # (grupo, quadros, marcou, acertou)
    for chave, nome in [("ijmond", "Câmeras fixas do IJmond"),
                        ("cheng_japao_noite", "Fábrica à noite, vídeos de Cheng no Pexels"),
                        ("tpmotion_austria", "Fábrica à noite, vídeo de TP Motion no Pexels")]:
        r = fam[chave]
        por_grupo.append((nome, int(float(r["quadros_com_pluma"])), float(r["deteccao_iou_maior_que_0"]),
                          float(r["revocacao_iou_maior_ou_igual_050"]), chave))
    alarmes = [(r["nome"], int(float(r["sem_pluma_com_deteccao"])), int(float(r["quadros_sem_pluma"])))
               for r in fam.values() if float(r["quadros_sem_pluma"] or 0) > 0 and float(r["sem_pluma_com_deteccao"] or 0) > 0]
    soma = sum(a for _, a, _ in alarmes)
    if soma != int(t["sem_pluma_com_deteccao"]):
        raise SystemExit("os alarmes por grupo não somam o total")
    return topo, res, por_grupo, alarmes


def trocar(texto, marca, novo):
    a, b = f"<!-- {marca}:inicio -->", f"<!-- {marca}:fim -->"
    if a not in texto or b not in texto:
        raise SystemExit(f"o README não tem os marcadores {a} e {b}")
    return texto[:texto.index(a) + len(a)] + "\n" + novo + "\n" + texto[texto.index(b):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--validacao", required=True)
    ap.add_argument("--grupos", required=True)
    ap.add_argument("--escrever", action="store_true")
    a = ap.parse_args()
    base = json.loads(Path(a.base).read_text(encoding="utf-8"))
    val = json.loads(Path(a.validacao).read_text(encoding="utf-8"))
    grupos = list(csv.DictReader(open(a.grupos, encoding="utf-8")))
    topo, res, por_grupo, alarmes = numeros(Path(a.dataset), base, val, grupos)
    for v, texto, *_ in topo:
        print(f"{texto:50s} {v}")
    for medida, v, *_ in res:
        print(f"{medida:50s} {v}")
    for nome, q, marcou, acertou, _ in por_grupo:
        print(f"{nome:50s} {q} quadros, marcou {pct(marcou)}, acertou {pct(acertou)}")
    print("alarmes falsos por grupo", alarmes)
    if not a.escrever:
        return
    tab_topo = ('<table align="center">\n<tr>\n'
                + "\n".join(f'<td align="center"><h3>{v}</h3>{texto}</td>' for v, texto, *_ in topo)
                + "\n</tr>\n</table>")
    linhas = ["| Medida na validação | Valor |", "|---|:-:|"] + [f"| {m} | {v} |" for m, v, *_ in res]
    linhas += ["", "| Grupo da validação | Quadros com pluma | Marcou alguma parte | Acertou (IoU ≥ 0,5) |",
               "|---|:-:|:-:|:-:|"]
    linhas += [f"| {n} | {q} | {pct(mc)} | {pct(ac)} |" for n, q, mc, ac, _ in por_grupo]
    txt = README.read_text(encoding="utf-8")
    txt = trocar(txt, "numeros", tab_topo)
    txt = trocar(txt, "resultados", "\n".join(linhas))
    README.write_text(txt, encoding="utf-8")
    with open(AQUI / "assets" / "numeros_origem.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["numero", "valor", "gerado_por", "regra"])
        for v, texto, bruto, origem, regra in topo:
            w.writerow([texto, round(bruto, 4) if isinstance(bruto, float) else bruto, origem, regra])
        for medida, v, bruto, origem, regra in res:
            w.writerow([medida, round(float(bruto), 4), origem, regra])
        for nome, q, mc, ac, chave in por_grupo:
            w.writerow([f"{nome}, quadros com pluma", q, ORIGEM_FINAL, f"família {chave}, quadros_com_pluma"])
            w.writerow([f"{nome}, marcou alguma parte", round(mc, 4), ORIGEM_FINAL, f"família {chave}, deteccao_iou_maior_que_0"])
            w.writerow([f"{nome}, acertou", round(ac, 4), ORIGEM_FINAL, f"família {chave}, revocacao_iou_maior_ou_igual_050"])
        for chave, n, total in alarmes:
            w.writerow([f"alarmes falsos no grupo {chave}", n, ORIGEM_FINAL, f"família {chave}, sem_pluma_com_deteccao de {total}"])
    print("README e assets/numeros_origem.csv atualizados")


if __name__ == "__main__":
    main()
