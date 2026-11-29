# Contagem e reconhecimento automático de moedas do Real

Segmentação (Otsu/Canny + morfologia + transformada de distância + Watershed), detecção alternativa
por Hough, descritores de região e cor (HSV) e classificação do valor com k-NN.

## Instalação
    pip install -r requirements.txt

## Fluxo de uso
1. Tire as ~20 fotos (câmera sempre na mesma altura) e coloque em `images/`.
2. **Calibre a faixa de raio**: `python main.py --debug images/foto01.jpg` mostra os raios (em px, na
   largura padrão de 1000 px) detectados. Ajuste `RAIO_MIN` e `RAIO_MAX` em `config.py`.
   
   (é possível trabalhar com os valores padrão)
3. **Rotule**: `python rotular.py`. O Watershed propõe as moedas; você confere/corrige na janela
   (teclas no topo da janela e no cabeçalho do arquivo). Gera `images/fotoXX.csv` com `x, y, raio, valor_centavos`.
4. **Rode tudo**: `python main.py`. Treina um k-NN por detector (Watershed e Hough) na metade de
   treino, avalia na metade de teste, salva tudo em `saida/` e, no final, abre a **prova solo**.
5. **Prova solo**: jogue uma foto em `prova solo/`, digite o nome no terminal (com ou sem extensão).
   ENTER vazio ou `sair` encerra. Para pular o treino: `python main.py --so-prova`.

## Notas de calibração (fotos reais de 24/11/2026)
Com as 20 fotos de teste (largura 1000 px): raios das moedas ~35 a 58 px, então `RAIO_MIN=25` e `RAIO_MAX=75`.
Contagem exata (conferida visualmente): Hough 20/20; Watershed 15/20 (falhas: moeda prateada encostada em outra).
O limiar usa a distância de cor ao fundo (`CANAL_LIMIAR`) unida a contornos fechados de Canny (`UNIR_CANNY`).

## Divisão treino/teste
`config.DIVISAO`: `"aleatorio"` (padrão: embaralha com semente fixa e divide 50/50, misturando fundos nos dois lados)
ou `"sequencial"` (as primeiras 50% fotos em ordem alfabética treinam, as demais testam). O programa imprime e
salva em `saida/split.json` e `saida/resultados.txt` exatamente quais fotos foram para treino e para teste.

## Saídas (`saida/`)
- `resultados.txt` cópia completa do que aparece no terminal (divisão, métricas, matrizes, falhas)
- `anotadas/<detector>/` imagens com valor de cada moeda e total
- `matriz_confusao_<detector>.png|csv` (linhas = real + "sem moeda"; colunas = previsto + "perdida")
- `resultados_por_imagem.csv` (contagem, total real × previsto, erro, conjunto treino/teste)
- `split.json` (quais fotos foram para treino/teste), `debug/` (etapas intermediárias)

## Módulos
`config.py` parâmetros · `util.py` E/S e desenho · `gt.py` gabarito · `segmentacao.py` Watershed ·
`hough.py` Hough · `descritores.py` características · `classificador.py` k-NN ·
`avaliacao.py` métricas · `pipeline.py` orquestração · `prova_solo.py` demo · `rotular.py` gabarito · `main.py` CLI

## Imagens
<img src="./assets/Rotulando.png"  width="746" height="504">
`Rotulando`
