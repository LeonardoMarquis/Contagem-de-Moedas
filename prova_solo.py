"""Modo demonstração: o k-NN já treinado analisa uma foto jogada na pasta 'prova solo'."""
import cv2

import config as C
from pipeline import analisar_foto
from util import fmt, listar_imagens


def _achar(nome):
    fotos = {p.name.lower(): p for p in listar_imagens(C.PASTA_PROVA_SOLO)}
    alvo = nome.strip().strip('"').lower()
    if alvo in fotos:
        return fotos[alvo]
    for ext in C.EXTENSOES:                       # aceita o nome sem extensão
        if alvo + ext in fotos:
            return fotos[alvo + ext]
    return None


def loop(modelos, escolhido):
    C.PASTA_PROVA_SOLO.mkdir(parents=True, exist_ok=True)
    (C.PASTA_SAIDA / "prova_solo").mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 60)
    print(" PROVA SOLO — k-NN já treinado, detector:", escolhido)
    print(f" Coloque a foto em: {C.PASTA_PROVA_SOLO}")
    print(" Digite o nome da foto (ou ENTER / 'sair' para encerrar).")
    print("=" * 60)
    while True:
        try:
            nome = input("\nNome da foto: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if nome == "" or nome.lower() in {"sair", "exit", "q"}:
            break
        caminho = _achar(nome)
        if caminho is None:
            disp = ", ".join(p.name for p in listar_imagens(C.PASTA_PROVA_SOLO)) or "(pasta vazia)"
            print(f"  Não encontrei '{nome}' em 'prova solo'. Disponíveis: {disp}")
            continue
        try:
            dets, valores, total, anotada = analisar_foto(caminho, modelos, escolhido)
        except Exception as e:                    # foto corrompida etc.
            print(f"  Erro ao analisar a foto: {e}")
            continue
        destino = C.PASTA_SAIDA / "prova_solo" / f"{caminho.stem}_resultado.jpg"
        cv2.imwrite(str(destino), anotada)
        print(f"\n  Moedas encontradas: {len(dets)}")
        for i, v in enumerate(valores, 1):
            print(f"    moeda {i}: {fmt(v)}")
        print(f"  TOTAL: {fmt(total)}")
        print(f"  Imagem anotada salva em: {destino}")
