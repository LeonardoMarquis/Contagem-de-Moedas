"""Ferramenta de rotulagem do gabarito (ground truth).

Para cada foto em images/ sem CSV, o Watershed propõe as moedas e você confere/corrige na janela:

    clique ESQUERDO em uma moeda ... seleciona (clicando fora de qualquer moeda, ADICIONA uma nova)
    clique DIREITO ................. adiciona uma moeda no ponto (mesmo dentro de outra região)
    1 / 2 / 3 / 4 / 5 .............. valor da moeda selecionada: R$0,05 / 0,10 / 0,25 / 0,50 / 1,00
    + / -  ......................... aumenta / diminui o raio da moeda selecionada (afeta o casamento)
    d ............................. apaga a moeda selecionada (detecção falsa ou região fundida)
    s ou ENTER ..................... salva o CSV e vai para a próxima foto (exige todas rotuladas)
    n .............................. pula a foto sem salvar
    ESC ............................ sai

O CSV (mesmo nome da foto) tem: x, y, raio, valor_centavos — no referencial da imagem
redimensionada para a largura padrão (config.LARGURA_PADRAO).

Uso:  python rotular.py [--todas]   (--todas revisita também as fotos que já têm CSV)
"""
import argparse
import math

import cv2
import numpy as np

import config as C
import gt
import segmentacao
from util import carregar_imagem, fmt, listar_imagens

TECLAS_VALOR = {ord("1"): 5, ord("2"): 10, ord("3"): 25, ord("4"): 50, ord("5"): 100}
JANELA = "rotular"


class Rotulador:
    """Estado da rotulagem de uma foto (separado da interface para poder ser testado)."""

    def __init__(self, moedas):
        self.moedas = [dict(m) for m in moedas]      # x, y, raio, valor_centavos (None = sem rótulo)
        self.sel = self._proxima_sem_rotulo()

    # --- consultas ---------------------------------------------------------
    def _proxima_sem_rotulo(self, a_partir=0):
        n = len(self.moedas)
        for k in range(n):
            i = (a_partir + k) % n
            if self.moedas[i]["valor_centavos"] is None:
                return i
        return None

    def raio_padrao(self):
        rs = [m["raio"] for m in self.moedas]
        return float(np.median(rs)) if rs else (C.RAIO_MIN + C.RAIO_MAX) / 2

    def completo(self):
        return bool(self.moedas) and all(m["valor_centavos"] is not None for m in self.moedas)

    def total(self):
        return sum(m["valor_centavos"] or 0 for m in self.moedas)

    # --- ações -----------------------------------------------------------------
    def adicionar(self, x, y):
        self.moedas.append({"x": float(x), "y": float(y), "raio": self.raio_padrao(), "valor_centavos": None})
        self.sel = len(self.moedas) - 1

    def clique_esquerdo(self, x, y):
        melhor, dmin = None, None
        for i, m in enumerate(self.moedas):
            d = math.hypot(m["x"] - x, m["y"] - y)
            if d <= m["raio"] and (dmin is None or d < dmin):
                melhor, dmin = i, d
        if melhor is None:
            self.adicionar(x, y)
        else:
            self.sel = melhor

    def atribuir(self, valor):
        if self.sel is None:
            return
        self.moedas[self.sel]["valor_centavos"] = valor
        self.sel = self._proxima_sem_rotulo(self.sel + 1)    # avança para a próxima sem rótulo

    def ajustar_raio(self, delta):
        if self.sel is not None:
            self.moedas[self.sel]["raio"] = max(5.0, self.moedas[self.sel]["raio"] + delta)

    def apagar(self):
        if self.sel is None:
            return
        del self.moedas[self.sel]
        self.sel = self._proxima_sem_rotulo(self.sel) if self.moedas else None


def _desenhar(img, rot, nome, progresso):
    vis = img.copy()
    for i, m in enumerate(rot.moedas):
        centro, r = (int(m["x"]), int(m["y"])), int(m["raio"])
        rotulada = m["valor_centavos"] is not None
        cor = (0, 200, 0) if rotulada else (0, 0, 255)
        cv2.circle(vis, centro, r, (0, 255, 255) if i == rot.sel else cor, 4 if i == rot.sel else 2)
        txt = f"{m['valor_centavos']/100:.2f}" if rotulada else f"#{i + 1}?"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        org = (centro[0] - tw // 2, centro[1] + th // 2)
        cv2.putText(vis, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    faltam = sum(m["valor_centavos"] is None for m in rot.moedas)
    linhas = [f"{nome} ({progresso})  moedas: {len(rot.moedas)}  sem valor: {faltam}  total: {fmt(rot.total())}",
              "clique=seleciona/adiciona | direito=adiciona | 1-5=valor (5c,10c,25c,50c,1R$) | +/-=raio | d=apaga | s=salva | n=pula | ESC=sai"]
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 52), (0, 0, 0), -1)
    for k, t in enumerate(linhas):
        cv2.putText(vis, t, (8, 20 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def _rotular_foto(caminho, progresso):
    """Retorna 'salvou', 'pulou' ou 'sair'."""
    img = carregar_imagem(caminho)
    if gt.existe(caminho):
        inicial = [{"x": m["x"], "y": m["y"], "raio": m["raio"], "valor_centavos": m["valor_centavos"]}
                   for m in gt.carregar(caminho)]
    else:
        inicial = [{"x": d["x"], "y": d["y"], "raio": d["r"], "valor_centavos": None}
                   for d in segmentacao.detectar(img)]
    rot = Rotulador(inicial)

    def mouse(evento, x, y, flags, _):
        if evento == cv2.EVENT_LBUTTONDOWN:
            rot.clique_esquerdo(x, y)
        elif evento == cv2.EVENT_RBUTTONDOWN:
            rot.adicionar(x, y)

    cv2.namedWindow(JANELA)
    cv2.setMouseCallback(JANELA, mouse)
    while True:
        cv2.imshow(JANELA, _desenhar(img, rot, caminho.name, progresso))
        k = cv2.waitKey(30) & 0xFF
        if k == 255:
            continue
        if k == 27:
            return "sair"
        if k in TECLAS_VALOR:
            rot.atribuir(TECLAS_VALOR[k])
        elif k in (ord("+"), ord("=")):
            rot.ajustar_raio(+1)
        elif k in (ord("-"), ord("_")):
            rot.ajustar_raio(-1)
        elif k in (ord("d"), ord("x")):
            rot.apagar()
        elif k == ord("n"):
            return "pulou"
        elif k in (ord("s"), 13):
            if not rot.moedas:
                print(f"  {caminho.name}: nenhuma moeda marcada — clique nas moedas ou use 'n' para pular.")
            elif not rot.completo():
                print(f"  {caminho.name}: ainda há moedas sem valor (vermelhas).")
            else:
                gt.salvar(caminho, rot.moedas)
                print(f"  salvo {gt.caminho_csv(caminho).name}: {len(rot.moedas)} moedas, total {fmt(rot.total())}")
                return "salvou"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--todas", action="store_true", help="revisita também as fotos que já têm CSV")
    a = ap.parse_args()

    fotos = listar_imagens(C.PASTA_IMAGENS)
    if not fotos:
        raise SystemExit(f"Nenhuma foto em {C.PASTA_IMAGENS}")
    fila = [p for p in fotos if a.todas or not gt.existe(p)]
    print(f"{len(fotos)} fotos; {len(fila)} para rotular.")
    for n, p in enumerate(fila, 1):
        if _rotular_foto(p, f"{n}/{len(fila)}") == "sair":
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
