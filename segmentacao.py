"""Segmentação: suavização, Otsu/Canny, morfologia, transformada de distância e Watershed."""
import cv2
import numpy as np
import config as C
from descritores import medidas_regiao


def _elemento(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _preencher_buracos(bw):
    """Preenche buracos (reflexos dentro da moeda) redesenhando só os contornos externos."""
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cheio = np.zeros_like(bw)
    cv2.drawContours(cheio, cnts, -1, 255, thickness=cv2.FILLED)
    return cheio


def _preencher_buracos_redondos(bw, area_pequena=60, circ_min=0.7):
    """Preenche só buracos "de moeda" (pequenos ou arredondados, como o miolo prateado do R$ 1 ou um reflexo).

    Vãos triangulares entre moedas encostadas têm circularidade baixa e ficam abertos: preservam os
    "pescoços" que a transformada de distância usa para separar as moedas.
    """
    cnts, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    saida = bw.copy()
    if hier is None:
        return saida
    for c, h in zip(cnts, hier[0]):
        if h[3] < 0:                       # contorno externo
            continue
        area = cv2.contourArea(c)
        perim = cv2.arcLength(c, True)
        circ = 4 * np.pi * area / perim ** 2 if perim > 0 else 0
        if area < area_pequena or circ >= circ_min:
            cv2.drawContours(saida, [c], -1, 255, thickness=cv2.FILLED)
    return saida


def _contornos_canny_moedas(gray_blur):
    """Moedas a partir de bordas de Canny: fecha as bordas, preenche e mantém só contornos com cara de moeda.

    Resgata moedas cuja cor é parecida com a do fundo (ex.: 50 centavos prateada sobre mesa branca), onde o
    limiar por cor só enxerga um anel quebrado, mas a borda da moeda continua visível.
    """
    bordas = cv2.Canny(gray_blur, C.CANNY_BAIXO, C.CANNY_ALTO)
    bordas = cv2.dilate(bordas, _elemento(3))
    bordas = cv2.morphologyEx(bordas, cv2.MORPH_CLOSE, _elemento(C.KERNEL_FECHAMENTO))
    cnts, _ = cv2.findContours(bordas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    saida = np.zeros_like(bordas)
    for c in cnts:
        area = cv2.contourArea(c)
        perim = cv2.arcLength(c, True)
        if perim == 0:
            continue
        circ = 4 * np.pi * area / perim ** 2
        if np.pi * C.RAIO_MIN ** 2 * 0.6 <= area <= np.pi * C.RAIO_MAX ** 2 * 1.1 and circ >= C.CIRC_CANNY_MIN:
            cv2.drawContours(saida, [c], -1, 255, thickness=cv2.FILLED)
    return saida


def _corrigir_polaridade(bw):
    """Garante moedas = branco: se a borda da foto é majoritariamente branca, inverte."""
    borda = np.concatenate([bw[0, :], bw[-1, :], bw[:, 0], bw[:, -1]])
    return cv2.bitwise_not(bw) if borda.mean() > 127 else bw


def _imagem_para_limiar(img_bgr, blur_gray):
    """Escolhe a imagem de 1 canal (uint8) sobre a qual Otsu/Canny serão aplicados."""
    if C.CANAL_LIMIAR == "cinza":
        return blur_gray, False
    if C.CANAL_LIMIAR != "distancia_fundo":
        raise ValueError(f"CANAL_LIMIAR inválido: {C.CANAL_LIMIAR}")
    h, w = blur_gray.shape
    lab = cv2.cvtColor(cv2.GaussianBlur(img_bgr, (C.BLUR_KSIZE, C.BLUR_KSIZE), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    m = max(5, int(0.05 * min(h, w)))
    faixas = [lab[:m].reshape(-1, 3), lab[-m:].reshape(-1, 3), lab[:, :m].reshape(-1, 3), lab[:, -m:].reshape(-1, 3)]
    fundo = np.median(np.concatenate(faixas), axis=0)           # cor típica do fundo (robusta a moedas na borda)
    d = lab - fundo
    d[..., 0] *= C.PESO_L
    dist = np.sqrt((d ** 2).sum(axis=-1))
    return cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), True


def binarizar(img_bgr, metodo=None, etapas=None, com_buracos=False):
    """Imagem -> máscara binária limpa (moedas em 255). `etapas` (dict) recebe imagens intermediárias.

    Com `com_buracos=True` devolve também a máscara ANTES do preenchimento de buracos: nela, os vãos entre
    moedas encostadas continuam vazios, o que preserva os "pescoços" usados pelo Watershed.
    """
    metodo = metodo or C.METODO_LIMIAR
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (C.BLUR_KSIZE, C.BLUR_KSIZE), 0)
    blur_cinza = blur
    blur, moedas_claras = _imagem_para_limiar(img_bgr, blur)      # moedas_claras: moedas já são "altas" na imagem

    if metodo == "otsu":
        _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if not moedas_claras:
            bw = _corrigir_polaridade(bw)
        if C.UNIR_CANNY:
            bw = cv2.bitwise_or(bw, _contornos_canny_moedas(blur_cinza))
    elif metodo == "canny":
        bordas = cv2.Canny(blur, C.CANNY_BAIXO, C.CANNY_ALTO)
        bordas = cv2.morphologyEx(bordas, cv2.MORPH_CLOSE, _elemento(C.KERNEL_FECHAMENTO))
        bw = _preencher_buracos(bordas)
    else:
        raise ValueError(f"METODO_LIMIAR inválido: {metodo}")

    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, _elemento(C.KERNEL_ABERTURA))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, _elemento(C.KERNEL_FECHAMENTO))
    bw_bruta = _preencher_buracos_redondos(bw)     # preserva vãos entre moedas encostadas
    bw = _preencher_buracos(bw)                    # preenchimento total

    if etapas is not None:
        etapas.update({"1_cinza_suavizado": blur, "2_binaria_limpa": bw})
    return (bw, bw_bruta) if com_buracos else bw


def detectar(img_bgr, metodo=None, etapas=None):
    """Detecta moedas com limiar + transformada de distância + Watershed.

    Retorna lista de dicts: x, y, r (raio equivalente), area, circularidade, mask (bool), contorno.
    """
    bw, bw_bruta = binarizar(img_bgr, metodo, etapas, com_buracos=True)
    h, w = bw.shape

    # Marcadores: máximos locais da transformada de distância (um por moeda). Picos a menos de ~RAIO_MIN
    # um do outro pertencem à mesma moeda; moedas encostadas têm centros mais afastados que isso.
    dist = cv2.distanceTransform(bw_bruta, cv2.DIST_L2, 5)
    dist_s = cv2.GaussianBlur(dist, (5, 5), 0)
    k = 2 * int(C.RAIO_MIN * C.JANELA_PICO) + 1
    maximo_local = cv2.dilate(dist_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    picos = ((dist_s >= maximo_local - 1e-6) & (dist_s >= C.PICO_MIN_FRAC * C.RAIO_MIN) & (bw > 0)).astype(np.uint8) * 255
    # Marcador de cada moeda = disco no miolo (metade do raio estimado pela distância no pico).
    n_pk, pk_lab, _, centroides = cv2.connectedComponentsWithStats(picos)
    fg_seguro = np.zeros_like(bw)
    marcadores = np.zeros(bw.shape, np.int32)
    for i in range(1, n_pk):
        cx, cy = centroides[i]
        raio_est = float(dist_s[int(round(cy)), int(round(cx))])
        cv2.circle(marcadores, (int(round(cx)), int(round(cy))), max(3, int(C.FRACAO_DIST * raio_est * 0.8)), i + 1, -1)
    fg_seguro[marcadores > 0] = 255
    n_marc = n_pk
    bg_seguro = cv2.bitwise_not(cv2.dilate(bw, _elemento(5), iterations=2))
    marcadores[bg_seguro > 0] = 1                   # fundo seguro; zeros = região "desconhecida"
    cv2.watershed(img_bgr, marcadores)              # -1 = fronteira entre regiões (cai nas bordas/necks entre moedas)

    if etapas is not None:
        etapas["3_transformada_distancia"] = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        etapas["4_marcadores"] = fg_seguro
        vis = img_bgr.copy()
        vis[marcadores == -1] = (0, 0, 255)
        etapas["5_watershed_fronteiras"] = vis

    deteccoes = []
    for k in range(2, n_marc + 1):
        regiao = (marcadores == k) & (bw > 0)
        if regiao.sum() < np.pi * C.RAIO_MIN ** 2 * 0.5:
            continue
        med = medidas_regiao(regiao)
        if med is None:
            continue
        r = med["diametro_eq"] / 2
        ys, xs = np.nonzero(regiao)
        if not (C.RAIO_MIN <= r <= C.RAIO_MAX) or med["circularidade"] < C.CIRC_MIN:
            continue
        if C.DESCARTAR_BORDA and (xs.min() <= 1 or ys.min() <= 1 or xs.max() >= w - 2 or ys.max() >= h - 2):
            continue
        deteccoes.append({"x": float(xs.mean()), "y": float(ys.mean()), "r": float(r),
                          "area": med["area"], "circularidade": med["circularidade"],
                          "mask": regiao, "contorno": med["contorno"]})
    return deteccoes
