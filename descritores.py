"""Descritores de região (área, diâmetro equivalente, circularidade) e de cor (H e S médios em HSV)."""
import cv2
import numpy as np
import config as C

NOMES_FEATURES = ["diametro_eq", "circularidade", "H_medio", "S_medio"]


def medidas_regiao(mascara):
    """Área, perímetro, circularidade, diâmetro equivalente e contorno de uma máscara booleana."""
    m8 = mascara.astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    area = float(mascara.sum())
    perim = float(cv2.arcLength(cnt, True))
    circ = 4 * np.pi * area / (perim ** 2) if perim > 0 else 0.0
    return {"area": area, "perim": perim, "circularidade": min(circ, 1.0),
            "diametro_eq": 2 * np.sqrt(area / np.pi), "contorno": cnt}


def _hue_medio(h_vals):
    """Média circular do matiz (OpenCV usa H em 0..179)."""
    ang = h_vals.astype(np.float64) * (2 * np.pi / 180.0)
    m = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
    return float((m % (2 * np.pi)) * 180.0 / (2 * np.pi))


def extrair(img_bgr, det):
    """Vetor de características [diâmetro eq., circularidade, H médio, S médio] de uma detecção."""
    medidas = medidas_regiao(det["mask"])
    if medidas is None:
        return None
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Cor medida só no miolo da moeda (evita borda, sombra e fundo).
    miolo = np.zeros(det["mask"].shape, np.uint8)
    cv2.circle(miolo, (int(round(det["x"])), int(round(det["y"]))),
               max(2, int(C.FRACAO_RAIO_COR * medidas["diametro_eq"] / 2)), 255, -1)
    sel = det["mask"] & (miolo > 0)
    if sel.sum() < 10:
        sel = det["mask"]
    h = _hue_medio(hsv[..., 0][sel])
    s = float(hsv[..., 1][sel].mean())
    return np.array([medidas["diametro_eq"], medidas["circularidade"], h, s], dtype=np.float64)


def extrair_todas(img_bgr, deteccoes):
    """Matriz (n x 4) de características; descarta detecções sem região válida."""
    feats, ok = [], []
    for d in deteccoes:
        f = extrair(img_bgr, d)
        if f is not None:
            feats.append(f)
            ok.append(d)
    return (np.array(feats) if feats else np.empty((0, len(NOMES_FEATURES)))), ok
