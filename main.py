"""Contagem e reconhecimento automático de moedas do Real.

Uso:
    python main.py                  # treina, avalia (Watershed x Hough) e abre a prova solo
    python main.py --sem-prova      # só treino + avaliação
    python main.py --so-prova       # pula o treino: carrega o k-NN salvo e abre a prova solo
    python main.py --debug FOTO     # salva as etapas intermediárias de uma foto em saida/debug
"""
import argparse
from pathlib import Path

import cv2

import config as C
import hough
import pipeline
import prova_solo
import segmentacao
from util import carregar_imagem


def debug(caminho):
    img = carregar_imagem(caminho)
    etapas = {"0_original": img}
    dets = segmentacao.detectar(img, etapas=etapas)
    h_etapas = {}
    hdets = hough.detectar(img, etapas=h_etapas)
    etapas.update(h_etapas)
    pasta = C.PASTA_SAIDA / "debug"
    pasta.mkdir(parents=True, exist_ok=True)
    for nome, im in etapas.items():
        cv2.imwrite(str(pasta / f"{Path(caminho).stem}_{nome}.png"), im)
    rs = sorted(round(d["r"]) for d in dets)
    print(f"Watershed: {len(dets)} moedas (raios em px: {rs})")
    print(f"Hough:     {len(hdets)} círculos (raios em px: {sorted(round(d['r']) for d in hdets)})")
    print(f"Etapas salvas em {pasta}. Use os raios acima para ajustar RAIO_MIN/RAIO_MAX em config.py.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sem-prova", action="store_true")
    ap.add_argument("--so-prova", action="store_true")
    ap.add_argument("--debug", metavar="FOTO")
    a = ap.parse_args()

    if a.debug:
        debug(a.debug)
        return
    if a.so_prova:
        modelos, escolhido = pipeline.carregar_modelos()
    else:
        modelos, escolhido = pipeline.executar()
    if not a.sem_prova:
        prova_solo.loop(modelos, escolhido)


if __name__ == "__main__":
    main()
