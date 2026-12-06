"""Gera as tabelas de números do README a partir dos arquivos de origem e grava a origem de cada número.

Escreve no README.md, entre os marcadores <!-- numeros:inicio --> e <!-- numeros:fim -->, e entre
<!-- resultados:inicio --> e <!-- resultados:fim -->. Grava também assets/numeros_origem.csv com o valor, o arquivo e a
regra de cada número, apontando para o notebook ou o arquivo do repositório que gera cada um. Com
--origem_interna, grava também a tabela com os caminhos da pasta do projeto, que fica fora do repositório. Sem
--escrever, só mostra. Com --avaliacao, a tabela de origem ganha também os números do teste do YOLO no meu vídeo,
que aparecem no texto dos resultados.

Uso   python ferramentas/numeros_readme.py --projeto <pasta do projeto> --dataset <pasta do dataset do treino>
      --base <json do pluma_base.pt> --validacao <json da validação do pluma_ajustado.pt>
      --grupos <csv da validação por família> [--avaliacao <pasta do teste no meu vídeo>] [--escrever]

--projeto é a pasta do Drive com as saídas dos notebooks 01 a 03 (resultados/metricas_quadros.csv e
resultados/resumo_temporal.csv). --dataset é a pasta do dataset do 00 (resumo.json e origem_imagens.csv). Quando o
treino muda, basta rodar de novo com o dataset novo.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parents[1]
README = AQUI / "README.md"
VIDEO = "R01"


def br(x, casas=0):
    """Número no jeito brasileiro (1.234,5)."""
    s = f"{x:,.{casas}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def numeros(projeto, dataset):
    itens = []   # (chave, valor, texto da tabela, arquivo de origem, regra)

    nbs = sorted((AQUI / "notebooks").glob("*.ipynb"))
    itens.append(("notebooks", len(nbs), "notebooks", "notebooks/*.ipynb", "arquivos .ipynb na pasta"))

    origem = list(csv.DictReader(open(dataset / "origem_imagens.csv", encoding="utf-8")))
    videos = {re.sub(r"_f\d+\.\w+$", "", r["arquivo_original"]) for r in origem
              if r["fonte"] != "sint" and re.search(r"_f\d+\.\w+$", r["arquivo_original"])}
    itens.append(("videos_publicos", len(videos), "vídeos públicos",
                  f"{dataset.name}/origem_imagens.csv", "vídeos distintos em arquivo_original (<vídeo>_f000123)"))
    resumo = json.loads((dataset / "resumo.json").read_text(encoding="utf-8"))
    itens.append(("imagens_treino", resumo["treino"], "imagens de treino", f"{dataset.name}/resumo.json", "chave treino"))
    itens.append(("imagens_validacao", resumo["validacao"], "imagens de validação", f"{dataset.name}/resumo.json",
                  "chave validacao"))

    mq = [r for r in csv.DictReader(open(projeto / "resultados" / "metricas_quadros.csv", encoding="utf-8"))
          if r["video_id"] == VIDEO]
    fontes = {r["fonte_mascara"] for r in mq}
    if fontes != {"validada"}:
        raise SystemExit(f"metricas_quadros.csv não está só com a máscara conferida do SAM ({fontes})")
    com = [r for r in mq if float(r["area_px"] or 0) > 0]
    itens.append(("quadros_sam", len(com), "quadros do meu vídeo com máscara do SAM",
                  "resultados/metricas_quadros.csv", f"linhas do {VIDEO} com area_px > 0, fonte_mascara validada"))

    ficha = next(r for r in csv.DictReader(open(AQUI / "modelos_ficha" / "ficha_R01.csv", encoding="utf-8")))
    if (ficha.get("distancia_fonte_m") or "").strip():   # a ficha pública pode vir sem a distância da câmera
        dist = float(ficha["distancia_fonte_m"])
        itens.append(("distancia_km", dist / 1000, "km até a chaminé", "modelos_ficha/ficha_R01.csv",
                      "distancia_fonte_m / 1000"))

    def col(nome):
        return np.array([float(r[nome]) for r in com if r[nome] != ""])

    res = []   # (atributo, mediana, mínimo, máximo, casas, origem, regra)
    for nome, rot, casas in [("area_percentual", "Área (% do quadro)", 2), ("comprimento_m", "Comprimento (m)", 1),
                             ("largura_m", "Largura (m)", 1), ("inclinacao_graus", "Inclinação (°)", 1)]:
        v = col(nome)
        res.append((rot, np.median(v), v.min(), v.max(), casas, "resultados/metricas_quadros.csv",
                    f"mediana, mínimo e máximo de {nome}"))
    rt = next(r for r in csv.DictReader(open(projeto / "resultados" / "resumo_temporal.csv", encoding="utf-8"))
              if r["video_id"] == VIDEO)
    res.append(("IoU entre quadros seguidos", float(rt["iou_mascara_anterior_mediano"]), None, None, 2,
                "resultados/resumo_temporal.csv", "iou_mascara_anterior_mediano"))
    res.append(("Variação da área entre quadros seguidos (%)", 100 * float(rt["var_area_mediana"]), None, None, 1,
                "resultados/resumo_temporal.csv", "var_area_mediana × 100"))
    return itens, res


def numeros_texto(projeto, avaliacao):
    """Números citados no texto dos resultados, que só vão para a tabela de origem."""
    mq = [r for r in csv.DictReader(open(projeto / "resultados" / "metricas_quadros.csv", encoding="utf-8"))
          if r["video_id"] == VIDEO and float(r["area_px"] or 0) > 0]
    extra = []   # (texto, valor, pasta, arquivo, regra)
    for nome, texto in [("largura_aparente_px", "largura da pluma na imagem (px)"),
                        ("altura_aparente_px", "altura da pluma na imagem (px)")]:
        extra.append((texto, float(np.median([float(r[nome]) for r in mq])), projeto.name,
                      "resultados/metricas_quadros.csv", f"mediana de {nome} nos quadros com máscara do SAM"))
    desl = [float(r["iou_mascara_anterior"]) for r in csv.DictReader(
        open(projeto / "resultados" / "deslocamentos.csv", encoding="utf-8"))
        if r["video_id"] == VIDEO and r["iou_mascara_anterior"] != ""]
    extra.append(("pior IoU entre quadros seguidos", min(desl), projeto.name, "resultados/deslocamentos.csv",
                  "mínimo de iou_mascara_anterior"))
    centros = [float(r["distancia_centros_px"]) for r in csv.DictReader(
        open(projeto / "resultados" / "deslocamentos.csv", encoding="utf-8"))
        if r["video_id"] == VIDEO and r["distancia_centros_px"] != ""]
    extra.append(("deslocamento do centroide entre quadros seguidos (px)", float(np.median(centros)), projeto.name,
                  "resultados/deslocamentos.csv", "mediana de distancia_centros_px"))
    orient = np.array([float(r["orientacao_graus"]) for r in sorted(mq, key=lambda r: float(r["tempo_s"]))])
    extra.append(("mudança da orientação entre quadros seguidos (°)", float(np.median(np.abs(np.diff(orient)))),
                  projeto.name, "resultados/metricas_quadros.csv",
                  "mediana de |diferença de orientacao_graus| entre quadros seguidos com máscara do SAM"))
    ficha = next(r for r in csv.DictReader(open(AQUI / "modelos_ficha" / "ficha_R01.csv", encoding="utf-8")))
    extra.append(("altura suposta da chaminé (m)", float(ficha["altura_chamine_m"]), "repositório",
                  "modelos_ficha/ficha_R01.csv", "altura_chamine_m"))
    val = {r["papel"]: r for r in csv.DictReader(open(AQUI / "ferramentas" / "validacao_final_imagens.csv",
                                                       encoding="utf-8"))}
    for papel in ("dia", "noite"):
        extra.append((f"IoU do modelo final na imagem de validação ({papel})", float(val[papel]["iou"]), "repositório",
                      "ferramentas/validacao_final_imagens.csv", f"coluna iou, papel {papel}"))
    if avaliacao:
        sr = list(csv.DictReader(open(avaliacao / "resultados" / "super_resolucao" / "por_imagem.csv",
                                      encoding="utf-8")))
        por_versao = {v: [r for r in sr if r["versao"] == v] for v in sorted({r["versao"] for r in sr})}
        extra.append(("quadros testados em cada versão da super-resolução", min(len(x) for x in por_versao.values()),
                      avaliacao.name, "resultados/super_resolucao/por_imagem.csv", "linhas por versao"))
        extra.append(("quadros da super-resolução em que o YOLO marcou a pluma",
                      sum(r["detectou"] == "True" for r in sr), avaliacao.name,
                      "resultados/super_resolucao/por_imagem.csv", "detectou = True, nas três versões"))
        pq = list(csv.DictReader(open(avaliacao / "resultados" / "teste_por_quadro.csv", encoding="utf-8")))
        m = json.loads((avaliacao / "resultados" / "teste_metricas.json").read_text(encoding="utf-8"))
        extra.append(("quadros do meu vídeo no teste do YOLO", len(pq), avaliacao.name,
                      "resultados/teste_por_quadro.csv", "linhas do teste, todas com máscara do SAM"))
        extra.append(("quadros do meu vídeo em que o YOLO marcou a pluma", sum(int(r["deteccoes"]) > 0 for r in pq),
                      avaliacao.name, "resultados/teste_por_quadro.csv", "quadros com deteccoes > 0"))
        extra.append(("confiança mínima do YOLO no teste", m["conf"], avaliacao.name, "resultados/teste_metricas.json",
                      "chave conf"))
        extra.append(("mAP50 da máscara no teste do meu vídeo", m["mascara_mAP50"], avaliacao.name,
                      "resultados/teste_metricas.json", "chave mascara_mAP50"))
    return extra


def numeros_era5(pasta):
    """P4 e P6: lado do vento na imagem, concordância e simulação. Não grava o valor do vento projetado na imagem."""
    res = pasta / "resultados"
    vx = [r for r in csv.DictReader(open(res / "vento_x_imagem.csv", encoding="utf-8")) if r["video_id"] == VIDEO]
    lados = {("direita" if float(r["w_imagem_ms"]) > 0 else "esquerda") for r in vx}
    if len(lados) != 1:
        raise SystemExit("os níveis do ERA5 não apontam para o mesmo lado")
    o4 = "notebooks/04_era5_vento.ipynb, que grava resultados/vento_x_imagem.csv"
    o5 = "notebooks/05_openfoam_paraview.ipynb, que grava resultados/openfoam/<caso>/parametros_simulacao.json"
    o6 = "notebooks/06_comparacao.ipynb, que grava resultados/openfoam/<caso>/sensibilidade_D_iou.csv e resultados/veredito.json"
    extra = [("níveis do ERA5 comparados com a inclinação", len(vx), "resultados", o4, "linhas do R01"),
             ("níveis com o vento projetado para a direita da imagem", sum(float(r["w_imagem_ms"]) > 0 for r in vx),
              "resultados", o4, "sinal de w_imagem_ms (o valor não entra aqui)"),
             ("concordância com o lado da inclinação, menor entre os níveis (%)",
              min(float(r["concorda_inclinacao_pct"]) for r in vx), "resultados", o4, "mínimo de concorda_inclinacao_pct"),
             ("quadros avaliados em cada nível", min(int(float(r["avaliados_inclinacao"])) for r in vx), "resultados", o4,
              "mínimo de avaliados_inclinacao")]
    par = json.loads((res / "openfoam" / VIDEO / "parametros_simulacao.json").read_text(encoding="utf-8"))
    extra += [("células da malha", int(par["celulas"]), "resultados", o5, "celulas"),
              ("fim do domínio depois da chaminé (m)", float(par["x_max"]), "resultados", o5, "x_max"),
              ("iterações do simpleFoam até convergir", int(par["iteracoes_vento"]), "resultados", o5, "iteracoes_vento")]
    if not par["convergiu"]:
        raise SystemExit("o simpleFoam não convergiu")
    d05 = next(r for r in csv.DictReader(open(res / "openfoam" / VIDEO / "sensibilidade_D_iou.csv", encoding="utf-8"))
               if float(r["D_m2s"]) == 0.5)
    ver = json.loads((res / "veredito.json").read_text(encoding="utf-8"))
    extra += [("IoU da pluma média com a simulada, D 0,5 e C* 0,05", float(d05["IoU_limiar_fixo"]), "resultados", o6,
               "IoU_limiar_fixo na linha D_m2s 0,5"),
              ("área da pluma simulada, D 0,5 e C* 0,05 (m²)", float(d05["area_sim_m2"]), "resultados", o6,
               "area_sim_m2 na linha D_m2s 0,5"),
              ("área da pluma média observada (m²)", float(d05["area_obs_m2"]), "resultados", o6, "area_obs_m2"),
              ("resposta da P6 pelo Quadro 5 (1 = não compatível)",
               1.0 if ver["por_video"][VIDEO]["veredito"] == "não compatível" else 0.0, "resultados", o6,
               "por_video.R01.veredito")]
    return extra


def gerado_por(arq):
    """Notebook ou arquivo do repositório que gera o arquivo de origem de cada número (versão pública)."""
    if arq.startswith(("notebooks/", "modelos_ficha/")):
        return arq
    if arq == "ferramentas/validacao_final_imagens.csv":
        return f"{arq} (o ferramentas/figura_validacao_final.py imprime o mesmo IoU)"
    if arq.startswith("resultados/"):
        return f"notebooks/03_yolo_segmentacao.ipynb, que grava {arq} com as máscaras do 02"
    return f"notebooks/00_pretreino_internet.ipynb, no dataset do treino ({Path(arq).name})"

def tabela_numeros(itens):
    celulas = []
    for chave, valor, texto, _, _ in itens:
        v = br(valor, 2) if chave == "distancia_km" else br(valor)
        celulas.append(f'<td align="center"><h3>{v}</h3>{texto}</td>')
    return '<table align="center">\n<tr>\n' + "\n".join(celulas) + "\n</tr>\n</table>"


def tabela_resultados(res):
    linhas = ["| Atributo | Mediana | Faixa |", "|---|:-:|:-:|"]
    for rot, med, mn, mx, casas, _, _ in res:
        faixa = f"{br(mn, casas)} a {br(mx, casas)}" if mn is not None else ""
        linhas.append(f"| {rot} | {br(med, casas)} | {faixa} |")
    return "\n".join(linhas)


ORIGEM_BASE = "notebooks/00_pretreino_internet.ipynb, que valida o modelos/pluma_base.pt (TREINAR = False)"
ORIGEM_FINAL = ("validação do modelos/pluma_ajustado.pt no dataset do treino, padrão da Ultralytics em 960 px e "
                "previsão com conf 0,25 por imagem")


def validacao_modelo(base, val, grupos):
    """Tabelas da validação do modelo (as mesmas da etapa do modelo) e as linhas da tabela de origem."""
    def pct(x):
        return f"{br(100 * x)}%"
    m = val["validacao_padrao_ultralytics"]["mascara"]
    t = val["total"]
    b = base["metricas_validacao"]
    res = [("mAP@0,5 da máscara, pré-treino, na validação do pré-treino", br(b["mascara_mAP50"], 2), b["mascara_mAP50"],
            ORIGEM_BASE, "metricas_validacao.mascara_mAP50"),
           ("mAP@0,5 da máscara, modelo final", f"{br(m['mAP50'], 2)} em {int(t['quadros'])} imagens", m["mAP50"],
            ORIGEM_FINAL, "validacao_padrao_ultralytics.mascara.mAP50"),
           ("mAP@0,5:0,95 da máscara, modelo final", br(m["mAP50_95"], 2), m["mAP50_95"], ORIGEM_FINAL,
            "validacao_padrao_ultralytics.mascara.mAP50_95"),
           ("Quadros com pluma em que a máscara acertou (IoU ≥ 0,5)",
            f"{pct(t['revocacao_iou_maior_ou_igual_050'])} de {int(t['quadros_com_pluma'])}",
            t["revocacao_iou_maior_ou_igual_050"], ORIGEM_FINAL, "total.revocacao_iou_maior_ou_igual_050"),
           ("Plumas pequenas (menos de 0,5% do quadro) acertadas",
            f"{pct(t['pequenas_revocacao_iou_maior_ou_igual_050'])} de {int(t['plumas_pequenas'])}",
            t["pequenas_revocacao_iou_maior_ou_igual_050"], ORIGEM_FINAL, "total.pequenas_revocacao_iou_maior_ou_igual_050"),
           ("Plumas pequenas com alguma parte marcada", pct(t["pequenas_deteccao_iou_maior_que_0"]),
            t["pequenas_deteccao_iou_maior_que_0"], ORIGEM_FINAL, "total.pequenas_deteccao_iou_maior_que_0"),
           ("Quadros sem pluma com alarme falso", f"{int(t['sem_pluma_com_deteccao'])} de {int(t['quadros_sem_pluma'])}",
            t["sem_pluma_com_deteccao"], ORIGEM_FINAL, "total.sem_pluma_com_deteccao")]
    fam = {r["nome"]: r for r in grupos if r["nivel"] == "familia"}
    linhas = ["| Medida na validação | Valor |", "|---|:-:|"] + [f"| {r[0]} | {r[1]} |" for r in res]
    linhas += ["", "| Grupo da validação | Quadros com pluma | Marcou alguma parte | Acertou (IoU ≥ 0,5) |",
               "|---|:-:|:-:|:-:|"]
    origem = [(r[0], round(float(r[2]), 4), r[3], r[4]) for r in res]
    for chave, nome in [("ijmond", "Câmeras fixas do IJmond"),
                        ("cheng_japao_noite", "Fábrica à noite, vídeos de Cheng no Pexels"),
                        ("tpmotion_austria", "Fábrica à noite, vídeo de TP Motion no Pexels")]:
        r = fam[chave]
        q, mc, ac = int(float(r["quadros_com_pluma"])), float(r["deteccao_iou_maior_que_0"]), float(r["revocacao_iou_maior_ou_igual_050"])
        linhas.append(f"| {nome} | {q} | {pct(mc)} | {pct(ac)} |")
        origem += [(f"{nome}, quadros com pluma", q, ORIGEM_FINAL, f"família {chave}, quadros_com_pluma"),
                   (f"{nome}, marcou alguma parte", round(mc, 4), ORIGEM_FINAL, f"família {chave}, deteccao_iou_maior_que_0"),
                   (f"{nome}, acertou", round(ac, 4), ORIGEM_FINAL, f"família {chave}, revocacao_iou_maior_ou_igual_050")]
    alarmes = [(r["nome"], int(float(r["sem_pluma_com_deteccao"])), int(float(r["quadros_sem_pluma"])))
               for r in fam.values() if float(r["quadros_sem_pluma"] or 0) > 0 and float(r["sem_pluma_com_deteccao"] or 0) > 0]
    if sum(a for _, a, _ in alarmes) != int(t["sem_pluma_com_deteccao"]):
        raise SystemExit("os alarmes por grupo não somam o total")
    origem += [(f"alarmes falsos no grupo {c}", n, ORIGEM_FINAL, f"família {c}, sem_pluma_com_deteccao de {tot}")
               for c, n, tot in alarmes]
    return "\n".join(linhas), origem


def trocar(texto, marca, novo):
    a, b = f"<!-- {marca}:inicio -->", f"<!-- {marca}:fim -->"
    if a not in texto or b not in texto:
        raise SystemExit(f"o README não tem os marcadores {a} e {b}")
    return texto[:texto.index(a) + len(a)] + "\n" + novo + "\n" + texto[texto.index(b):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--projeto", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--escrever", action="store_true")
    ap.add_argument("--avaliacao", help="pasta do projeto em que o 03 testou o modelo no meu vídeo")
    ap.add_argument("--base", required=True, help="json do pluma_base.pt gravado pelo 00")
    ap.add_argument("--validacao", required=True, help="json da validação do pluma_ajustado.pt")
    ap.add_argument("--grupos", required=True, help="csv da mesma validação por família")
    ap.add_argument("--era5", help="pasta do projeto em que o 04, o 05 e o 06 rodaram com o ERA5")
    ap.add_argument("--origem_interna", help="CSV com os caminhos da pasta do projeto (fica fora do repositório)")
    a = ap.parse_args()
    itens, res = numeros(Path(a.projeto), Path(a.dataset))
    extra = numeros_texto(Path(a.projeto), Path(a.avaliacao) if a.avaliacao else None)
    if a.era5:
        extra += numeros_era5(Path(a.era5))
    tab_val, origem_val = validacao_modelo(json.loads(Path(a.base).read_text(encoding="utf-8")),
                                           json.loads(Path(a.validacao).read_text(encoding="utf-8")),
                                           list(csv.DictReader(open(a.grupos, encoding="utf-8"))))
    print(tab_val)
    for chave, valor, texto, arq, regra in itens:
        print(f"{texto:45s} {valor:>10.4g}   {arq}  ({regra})")
    for rot, med, mn, mx, casas, arq, regra in res:
        print(f"{rot:45s} {med:>10.4g}   {arq}  ({regra})")
    for texto, valor, pasta, arq, regra in extra:
        print(f"{texto:45s} {valor:>10.4g}   {pasta}/{arq}  ({regra})")
    if a.escrever:
        txt = README.read_text(encoding="utf-8")
        txt = trocar(txt, "numeros", tabela_numeros(itens))
        txt = trocar(txt, "resultados", tabela_resultados(res))
        txt = trocar(txt, "validacao", tab_val)
        README.write_text(txt, encoding="utf-8")
        valores = [(texto, round(valor, 4), arq, regra) for chave, valor, texto, arq, regra in itens]
        valores += [(rot, round(med, 4) if mn is None else f"{med:.4g} ({mn:.4g} a {mx:.4g})", arq, regra)
                    for rot, med, mn, mx, casas, arq, regra in res]
        valores = [(t, v, arq, arq, r) for t, v, arq, r in valores]   # (texto, valor, arquivo, caminho interno, regra)
        valores += [(t, round(v, 4), arq, f"{pasta}/{arq}", r) for t, v, pasta, arq, r in extra]
        with open(AQUI / "assets" / "numeros_origem.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["numero", "valor", "gerado_por", "regra"])
            w.writerows([t, v, gerado_por(arq), r] for t, v, arq, _, r in valores)
            w.writerows(origem_val)
        if a.origem_interna:   # tabela com os caminhos da pasta do projeto, que não vai para o repositório
            with open(a.origem_interna, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh, lineterminator="\n")
                w.writerow(["numero", "valor", "arquivo_na_pasta_do_projeto", "gerado_por", "regra"])
                w.writerows([t, v, interno, gerado_por(arq), r] for t, v, arq, interno, r in valores)
        print("README e assets/numeros_origem.csv atualizados")


if __name__ == "__main__":
    main()
