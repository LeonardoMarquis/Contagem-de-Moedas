# SDD — Contagem e reconhecimento de moedas (resumo aprovado)

Prazo: 07/12/2026. Python + OpenCV + scikit-learn. Sem interface gráfica (exceto a janela do `rotular.py`).

Decisões: 20 fotos próprias em `images/`; todas as moedas atuais (5, 10, 25, 50 centavos, R$ 1);
altura de câmera fixa; gabarito por moeda (x, y, raio, valor) gerado com `rotular.py`, total = soma;
k-NN + StandardScaler sobre [diâmetro equivalente, circularidade, H médio, S médio];
Watershed × Hough avaliados nas mesmas imagens; split 50/50 com semente fixa;
prova solo em `prova solo/` com o k-NN já treinado; relatório SBC em português (PDF).

Critérios de aceite: `python main.py` roda do início ao fim; métricas e matriz de confusão
salvas; Watershed e Hough comparados; prova solo funcional; relatório em PDF.
