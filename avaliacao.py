"""Avaliação: casamento detecção × gabarito, contagem, matriz de confusão e erro do total."""
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C


def casar(gabarito, deteccoes, tol=None):
    """Casamento guloso por distância entre centros.

    Retorna (pares [(i_gt, i_det)], gt_perdidas [i_gt], falsos_positivos [i_det]).
    """
    tol = C.TOL_CASAMENTO if tol is None else tol
    candidatos = []
    for i, g in enumerate(gabarito):
        for j, d in enumerate(deteccoes):
            dist = math.hypot(g["x"] - d["x"], g["y"] - d["y"])
            if dist <= tol * g["raio"]:
                candidatos.append((dist, i, j))
    candidatos.sort()
    usados_g, usados_d, pares = set(), set(), []
    for _, i, j in candidatos:
        if i not in usados_g and j not in usados_d:
            usados_g.add(i); usados_d.add(j); pares.append((i, j))
    perdidas = [i for i in range(len(gabarito)) if i not in usados_g]
    fps = [j for j in range(len(deteccoes)) if j not in usados_d]
    return pares, perdidas, fps


def matriz_vazia():
    n = len(C.VALORES)
    return np.zeros((n + 1, n + 1), dtype=int)   # linhas: real (+ "sem moeda"); colunas: previsto (+ "não detectada")


def acumular_matriz(mat, gabarito, previstos, pares, perdidas, fps):
    idx = {v: i for i, v in enumerate(C.VALORES)}
    n = len(C.VALORES)
    for i, j in pares:
        mat[idx[gabarito[i]["valor_centavos"]], idx[previstos[j]]] += 1
    for i in perdidas:
        mat[idx[gabarito[i]["valor_centavos"]], n] += 1
    for j in fps:
        mat[n, idx[previstos[j]]] += 1


def metricas_imagem(gabarito, previstos, pares, perdidas, fps):
    total_gt = sum(g["valor_centavos"] for g in gabarito)
    total_prev = int(sum(previstos))
    acertos = sum(1 for i, j in pares if gabarito[i]["valor_centavos"] == previstos[j])
    trocas = [(gabarito[i]["valor_centavos"], previstos[j]) for i, j in pares if gabarito[i]["valor_centavos"] != previstos[j]]
    return {"n_gt": len(gabarito), "n_det": len(previstos), "contagem_exata": len(gabarito) == len(previstos),
            "trocas": trocas,
            "perdidas": len(perdidas), "falsos_positivos": len(fps), "pareadas": len(pares),
            "valor_correto": acertos, "total_gt": total_gt, "total_prev": total_prev,
            "erro_total": total_prev - total_gt}


def resumo(linhas):
    """Agrega as métricas de várias imagens."""
    n_img = max(1, len(linhas))
    pareadas = sum(l["pareadas"] for l in linhas)
    n_gt = sum(l["n_gt"] for l in linhas)
    n_det = sum(l["n_det"] for l in linhas)
    return {
        "imagens": len(linhas),
        "acerto_contagem": sum(l["contagem_exata"] for l in linhas) / n_img,
        "erro_medio_contagem": sum(abs(l["n_det"] - l["n_gt"]) for l in linhas) / n_img,
        "recall_deteccao": pareadas / n_gt if n_gt else float("nan"),
        "precisao_deteccao": pareadas / n_det if n_det else float("nan"),
        "acerto_valor": sum(l["valor_correto"] for l in linhas) / pareadas if pareadas else float("nan"),
        "acerto_valor_global": sum(l["valor_correto"] for l in linhas) / n_gt if n_gt else float("nan"),
        "erro_total_medio_abs": sum(abs(l["erro_total"]) for l in linhas) / n_img,
        "erro_total_medio_rel": float(np.mean([abs(l["erro_total"]) / l["total_gt"] for l in linhas if l["total_gt"]] or [float("nan")])),
    }


def _rotulos_matriz():
    nomes = [f"{v/100:.2f}" for v in C.VALORES]
    return nomes + ["sem moeda"], nomes + ["perdida"]


def texto_matriz(mat):
    linhas_n, cols_n = _rotulos_matriz()
    cab = "real \\ prev | " + " ".join(f"{c:>9}" for c in cols_n)
    out = [cab, "-" * len(cab)]
    for nome, linha in zip(linhas_n, mat):
        out.append(f"{nome:>12} | " + " ".join(f"{v:>9d}" for v in linha))
    return "\n".join(out)


def salvar_matriz_png(mat, titulo, caminho):
    linhas_n, cols_n = _rotulos_matriz()
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(len(cols_n))); ax.set_xticklabels(cols_n, rotation=35, ha="right")
    ax.set_yticks(range(len(linhas_n))); ax.set_yticklabels(linhas_n)
    ax.set_xlabel("Previsto (R$)"); ax.set_ylabel("Real (R$)"); ax.set_title(titulo)
    vmax = mat.max() if mat.max() > 0 else 1
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, mat[i, j], ha="center", va="center",
                    color="white" if mat[i, j] > vmax / 2 else "black")
    fig.tight_layout()
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def acerto_por_valor(mat):
    """Por valor real: moedas reais, reconhecidas corretamente, perdidas e taxa de acerto (corretas / reais)."""
    n = len(C.VALORES)
    linhas = []
    for i, v in enumerate(C.VALORES):
        reais = int(mat[i].sum())
        certas = int(mat[i, i])
        linhas.append({"valor": v, "reais": reais, "corretas": certas, "perdidas": int(mat[i, n]),
                       "taxa": certas / reais if reais else float("nan")})
    return linhas
