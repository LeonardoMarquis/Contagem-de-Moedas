"""Detecção alternativa: Transformada de Hough para círculos."""
import cv2
import numpy as np
import config as C


def detectar(img_bgr, etapas=None):
    """Retorna detecções no mesmo formato do Watershed (a máscara é o próprio círculo)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, C.HOUGH_BLUR_KSIZE)
    circulos = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=C.HOUGH_DP,
        minDist=C.HOUGH_MIN_DIST_FRAC * C.RAIO_MIN,
        param1=C.HOUGH_PARAM1, param2=C.HOUGH_PARAM2,
        minRadius=C.RAIO_MIN, maxRadius=C.RAIO_MAX)

    h, w = gray.shape
    deteccoes = []
    if circulos is not None:
        for x, y, r in circulos[0]:
            if C.DESCARTAR_BORDA and (x - r < 0 or y - r < 0 or x + r > w or y + r > h):
                continue
            m = np.zeros((h, w), np.uint8)
            cv2.circle(m, (int(round(x)), int(round(y))), int(round(r)), 255, -1)
            deteccoes.append({"x": float(x), "y": float(y), "r": float(r),
                              "mask": m > 0, "contorno": None})
    if etapas is not None:
        vis = img_bgr.copy()
        for d in deteccoes:
            cv2.circle(vis, (int(d["x"]), int(d["y"])), int(d["r"]), (0, 255, 0), 2)
        etapas["hough_circulos"] = vis
    return deteccoes
