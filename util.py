"""Funções utilitárias: leitura de imagens, formatação de valores e desenho dos resultados."""
import cv2
import numpy as np
import config as C


def listar_imagens(pasta):
    """Lista (ordenada) os arquivos de imagem de uma pasta."""
    if not pasta.exists():
        return []
    return sorted(p for p in pasta.iterdir() if p.suffix.lower() in C.EXTENSOES)


def carregar_imagem(caminho):
    """Lê a imagem e a redimensiona para a largura padrão (mesmo referencial em todo o projeto)."""
    img = cv2.imread(str(caminho))
    if img is None:
        raise FileNotFoundError(f"Não foi possível abrir a imagem: {caminho}")
    h, w = img.shape[:2]
    escala = C.LARGURA_PADRAO / w
    interp = cv2.INTER_AREA if escala < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (C.LARGURA_PADRAO, int(round(h * escala))), interpolation=interp)


def fmt(centavos):
    """12345 -> 'R$ 123,45'."""
    centavos = int(centavos)
    return f"R$ {centavos // 100},{centavos % 100:02d}"


def desenhar_resultado(img, deteccoes, valores, total_centavos, titulo=""):
    """Devolve uma cópia da imagem com contornos, valores e total desenhados."""
    saida = img.copy()
    for det, v in zip(deteccoes, valores):
        cx, cy, r = int(det["x"]), int(det["y"]), int(det["r"])
        if det.get("contorno") is not None:
            cv2.drawContours(saida, [det["contorno"]], -1, (0, 255, 0), 2)
        else:
            cv2.circle(saida, (cx, cy), r, (0, 255, 0), 2)
        texto = "?" if v is None else f"{v/100:.2f}"
        (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        org = (cx - tw // 2, cy + th // 2)
        cv2.putText(saida, texto, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(saida, texto, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    banner = f"{titulo}  moedas: {len(deteccoes)}  total: {fmt(total_centavos)}".strip()
    cv2.rectangle(saida, (0, 0), (min(saida.shape[1], 14 * len(banner) + 20), 34), (0, 0, 0), -1)
    cv2.putText(saida, banner, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return saida
