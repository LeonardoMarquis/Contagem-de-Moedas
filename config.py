"""Configuração central do projeto (todos os parâmetros do pipeline ficam aqui)."""
import os
from pathlib import Path

# Pasta base do projeto (pode ser trocada com a variável de ambiente MOEDAS_DIR).
BASE = Path(os.environ.get("MOEDAS_DIR", Path(__file__).resolve().parent))

PASTA_IMAGENS = BASE / "images"
PASTA_PROVA_SOLO = BASE / "prova solo"
PASTA_SAIDA = BASE / "saida"
PASTA_MODELO = BASE / "modelo"

EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# --- Valores de moeda (em centavos) -------------------------------------
VALORES = [5, 10, 25, 50, 100]

# --- Imagem --------------------------------------------------------------
# Todas as fotos são redimensionadas para esta largura antes de qualquer
# processamento. Assim, os parâmetros em pixels valem para qualquer foto e
# as coordenadas do rotular.py ficam no mesmo referencial do pipeline.
LARGURA_PADRAO = 1000

# --- Segmentação (Watershed) ---------------------------------------------
BLUR_KSIZE = 7                 # suavização gaussiana (ímpar)
METODO_LIMIAR = "otsu"         # "otsu" ou "canny"
# Imagem sobre a qual o limiar é calculado:
#   "distancia_fundo": diferença de cor (Lab) em relação ao fundo estimado nas bordas da foto
#                      -> funciona com fundo claro, escuro ou colorido e não depende do brilho das moedas
#   "cinza":           imagem em tons de cinza suavizada (versão clássica; falha se moeda e fundo têm brilho parecido)
CANAL_LIMIAR = "distancia_fundo"
PESO_L = 0.5                   # peso do canal L na distância (menor = sombras atrapalham menos)
CANNY_BAIXO, CANNY_ALTO = 30, 90
UNIR_CANNY = True              # une à máscara do Otsu os contornos fechados de Canny (resgata moeda prateada em fundo claro)
CIRC_CANNY_MIN = 0.75          # circularidade mínima de um contorno de Canny para ser aceito como moeda
KERNEL_ABERTURA = 5            # remove ruído pequeno
KERNEL_FECHAMENTO = 7          # fecha falhas na borda das moedas
JANELA_PICO = 1.2              # janela do máximo local = JANELA_PICO * RAIO_MIN (supressão de picos vizinhos)
PICO_MIN_FRAC = 0.8            # pico precisa de distância >= PICO_MIN_FRAC * RAIO_MIN para virar marcador
FRACAO_DIST = 0.65             # limiar da transformada de distância (fração do máximo local do componente)

# Faixa plausível de RAIO de moeda em pixels (na largura padrão).
# AJUSTE depois de tirar as fotos (use: python main.py --debug images/foto01.jpg).
RAIO_MIN = 25
RAIO_MAX = 75
CIRC_MIN = 0.55                # descarta regiões pouco circulares (sombras, objetos)

# --- Hough ---------------------------------------------------------------
HOUGH_DP = 1.2
HOUGH_PARAM1 = 100             # limiar alto do Canny interno
HOUGH_PARAM2 = 30              # limiar do acumulador (menor = mais círculos)
HOUGH_MIN_DIST_FRAC = 1.6      # distância mínima entre centros = frac * RAIO_MIN
HOUGH_BLUR_KSIZE = 7           # filtro de mediana

# --- Descritores -----------------------------------------------------------
FRACAO_RAIO_COR = 0.65         # cor medida só no miolo da moeda (evita borda/sombra)

# --- Classificador -----------------------------------------------------------
SEMENTE = 42
FRACAO_TREINO = 0.5
# "aleatorio": embaralha (semente fixa) e divide 50/50 -> mistura fundos/cenas no treino e no teste
# "sequencial": as primeiras 50% fotos (ordem alfabética do nome) treinam, as demais testam
DIVISAO = "aleatorio"
K_CANDIDATOS = [1, 3, 5, 7]

# --- Avaliação -----------------------------------------------------------------
# Uma detecção casa com uma moeda do gabarito se o centro estiver a menos de
# TOL_CASAMENTO * raio_gabarito.
TOL_CASAMENTO = 0.6

# Regiões que tocam a borda da foto são descartadas (moeda cortada → tamanho errado).
DESCARTAR_BORDA = True
