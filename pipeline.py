"""Orquestra: split treino/teste, treino do k-NN por detector, avaliação e imagens anotadas."""
import csv
import io
import json
import random
import sys

import cv2
import numpy as np

import config as C
import avaliacao as A
import classificador as K
import descritores as D
import gt
import hough
import segmentacao
from util import carregar_imagem, desenhar_resultado, fmt, listar_imagens

DETECTORES = {"watershed": segmentacao.detectar, "hough": hough.detectar}


def dividir(imagens):
    """Divide as imagens (com gabarito) em treino/teste de forma reprodutível (ver config.DIVISAO)."""
    nomes = sorted(p.name for p in imagens)
    if C.DIVISAO == "aleatorio":
        random.Random(C.SEMENTE).shuffle(nomes)
    elif C.DIVISAO != "sequencial":
        raise ValueError(f"DIVISAO inválida: {C.DIVISAO}")
    n_treino = max(1, int(round(len(nomes) * C.FRACAO_TREINO)))
    treino, teste = sorted(nomes[:n_treino]), sorted(nomes[n_treino:])
    if not teste:
        raise ValueError("Preciso de pelo menos 2 imagens rotuladas para separar treino e teste.")
    return treino, teste


def _coletar_treino(detector, caminhos):
    X, y = [], []
    for p in caminhos:
        img = carregar_imagem(p)
        g = gt.carregar(p)
        dets = detector(img)
        feats, dets_ok = D.extrair_todas(img, dets)
        pares, _, _ = A.casar(g, dets_ok)
        for i, j in pares:
            X.append(feats[j]); y.append(g[i]["valor_centavos"])
    return np.array(X), np.array(y)


def _prever_imagem(modelo, img, detector):
    dets = detector(img)
    feats, dets_ok = D.extrair_todas(img, dets)
    return dets_ok, K.prever(modelo, feats)


class _Tee:
    """Escreve no terminal e guarda uma cópia (vira saida/resultados.txt)."""
    def __init__(self, *saidas):
        self.saidas = saidas
    def write(self, s):
        for o in self.saidas:
            o.write(s)
    def flush(self):
        for o in self.saidas:
            o.flush()


def executar():
    """Roda o pipeline imprimindo os resultados e guardando uma cópia em saida/resultados.txt."""
    buf = io.StringIO()
    original = sys.stdout
    sys.stdout = _Tee(original, buf)
    try:
        return _executar()
    finally:
        sys.stdout = original
        C.PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
        (C.PASTA_SAIDA / "resultados.txt").write_text(buf.getvalue(), encoding="utf-8")


def _executar():
    """Treina, avalia, salva figuras/CSVs e devolve (modelos, escolhido)."""
    todas = listar_imagens(C.PASTA_IMAGENS)
    rotuladas = [p for p in todas if gt.existe(p)]
    sem = [p.name for p in todas if not gt.existe(p)]
    if sem:
        print(f"[aviso] {len(sem)} imagem(ns) sem gabarito serão ignoradas (rode rotular.py): {', '.join(sem[:5])}...")
    if len(rotuladas) < 2:
        raise SystemExit("Preciso de pelo menos 2 fotos rotuladas em 'images/'. Rode: python rotular.py")

    treino_n, teste_n = dividir(rotuladas)
    por_nome = {p.name: p for p in rotuladas}
    treino, teste = [por_nome[n] for n in treino_n], [por_nome[n] for n in teste_n]
    C.PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    (C.PASTA_SAIDA / "split.json").write_text(json.dumps({"treino": treino_n, "teste": teste_n}, indent=2))
    ordem = {p.name: i for i, p in enumerate(sorted(rotuladas), 1)}      # posição alfabética: foto 1, 2, ...
    print(f"\n{len(rotuladas)} fotos rotuladas -> {len(treino)} para TREINO e {len(teste)} para TESTE "
          f"(divisão {C.DIVISAO}, semente {C.SEMENTE})")
    print("  TREINO (k-NN aprende com estas): " + ", ".join(f"{n} (#{ordem[n]})" for n in treino_n))
    print("  TESTE  (avaliação dos resultados): " + ", ".join(f"{n} (#{ordem[n]})" for n in teste_n))
    print("  Obs.: '#N' = posição da foto em ordem alfabética do nome.")

    modelos, resultados, linhas_csv, falhas_por_detector = {}, {}, [], {}
    for nome, detector in DETECTORES.items():
        print(f"\n=== Detector: {nome} ===")
        X, y = _coletar_treino(detector, treino)
        if len(y) == 0:
            print("  nenhuma moeda do treino foi casada com o gabarito: ajuste RAIO_MIN/RAIO_MAX em config.py")
            continue
        modelo, info = K.treinar(X, y)
        K.salvar(modelo, info, C.PASTA_MODELO / f"knn_{nome}.joblib")
        modelos[nome] = (modelo, info)
        cv_txt = f"{info['acuracia_cv']:.1%}" if info["acuracia_cv"] is not None else "n/d"
        print(f"  k-NN: k={info['k']}, pesos={info['pesos']}, acurácia CV (treino)={cv_txt}, "
              f"{info['n_treino']} moedas de treino {info['classes']}")

        mat, linhas = A.matriz_vazia(), []
        for p in rotuladas:
            img = carregar_imagem(p)
            g = gt.carregar(p)
            dets, prev = _prever_imagem(modelo, img, detector)
            pares, perdidas, fps = A.casar(g, dets)
            m = A.metricas_imagem(g, prev, pares, perdidas, fps)
            m.update({"imagem": p.name, "detector": nome, "conjunto": "treino" if p in treino else "teste"})
            linhas_csv.append(m)
            if m["conjunto"] == "teste":
                linhas.append(m)
                A.acumular_matriz(mat, g, prev, pares, perdidas, fps)
            out = desenhar_resultado(img, dets, prev, m["total_prev"], f"[{nome}] gt={fmt(m['total_gt'])}")
            pasta = C.PASTA_SAIDA / "anotadas" / nome
            pasta.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(pasta / f"{p.stem}.jpg"), out)

        r = A.resumo(linhas)
        resultados[nome] = r
        A.salvar_matriz_png(mat, f"Matriz de confusão (teste) - {nome}", C.PASTA_SAIDA / f"matriz_confusao_{nome}.png")
        np.savetxt(C.PASTA_SAIDA / f"matriz_confusao_{nome}.csv", mat, fmt="%d", delimiter=",")
        print(f"  Conjunto de TESTE ({r['imagens']} imagens):")
        print(f"    acerto na contagem (exata): {r['acerto_contagem']:.1%}   erro médio |n_det - n_real|: {r['erro_medio_contagem']:.2f}")
        print(f"    recall/precisão da detecção: {r['recall_deteccao']:.1%} / {r['precisao_deteccao']:.1%}")
        print(f"    acerto do valor (moedas detectadas): {r['acerto_valor']:.1%}   (sobre todas as reais: {r['acerto_valor_global']:.1%})")
        print(f"    erro médio do total: {r['erro_total_medio_abs']/100:.2f} R$  ({r['erro_total_medio_rel']:.1%})")
        print("  Matriz de confusão (teste):")
        print("\n".join("    " + l for l in A.texto_matriz(mat).splitlines()))
        print("  Acerto por valor (teste):")
        for l in A.acerto_por_valor(mat):
            taxa = f"{l['taxa']:.1%}" if l["reais"] else "sem moedas no teste"
            print(f"    {fmt(l['valor'])}: {l['corretas']}/{l['reais']} corretas ({taxa}), {l['perdidas']} não detectadas")
        print("  Por imagem (teste):  imagem | reais | detectadas | total real | total previsto | erro")
        for m in linhas:
            print(f"    {m['imagem']:<24} {m['n_gt']:>3} {m['n_det']:>4}   {fmt(m['total_gt']):>10}   {fmt(m['total_prev']):>10}   {m['erro_total']/100:+.2f} R$")
        falhas_por_detector[nome] = [m for m in linhas if (not m["contagem_exata"]) or m["perdidas"] or m["falsos_positivos"] or m["trocas"] or m["erro_total"]]

    if linhas_csv:
        with open(C.PASTA_SAIDA / "resultados_por_imagem.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(linhas_csv[0].keys()))
            w.writeheader()
            w.writerows([{**m, "trocas": ";".join(f"{a}->{b}" for a, b in m["trocas"])} for m in linhas_csv])

    if not modelos:
        raise SystemExit("Nenhum modelo treinado.")
    print("\n=== Casos de falha (conjunto de teste) ===")
    for nome, falhas in falhas_por_detector.items():
        print(f"  [{nome}] {len(falhas)} de {len(teste)} imagens com algum erro")
        for m in falhas:
            partes = []
            if m["n_det"] != m["n_gt"]:
                partes.append(f"contagem {m['n_det']} em vez de {m['n_gt']}")
            if m["perdidas"]:
                partes.append(f"{m['perdidas']} moeda(s) não detectada(s) (sombra/reflexo/junção com outra moeda?)")
            if m["falsos_positivos"]:
                partes.append(f"{m['falsos_positivos']} detecção(ões) falsa(s) (sombra/objeto?)")
            if m["trocas"]:
                partes.append("valor trocado: " + ", ".join(f"{a/100:.2f}->{b/100:.2f}" for a, b in m["trocas"]))
            print(f"    {m['imagem']}: " + "; ".join(partes) + f"; erro no total {m['erro_total']/100:+.2f} R$")
    print("  Veja as imagens anotadas em saida/anotadas/<detector>/ para identificar a causa (reflexo, sombra, sobreposição).")

    # Detector usado na prova solo: menor erro médio do total no teste (empate -> watershed).
    escolhido = min(resultados, key=lambda n: (resultados[n]["erro_total_medio_abs"], n != "watershed"))
    (C.PASTA_MODELO / "escolhido.json").write_text(json.dumps({"detector": escolhido}))
    print(f"\nDetector escolhido para a prova solo: {escolhido}")
    print(f"Imagens anotadas, matrizes e CSVs salvos em: {C.PASTA_SAIDA}")
    return modelos, escolhido


def carregar_modelos():
    modelos = {}
    for nome in DETECTORES:
        caminho = C.PASTA_MODELO / f"knn_{nome}.joblib"
        if caminho.exists():
            modelos[nome] = K.carregar(caminho)
    esc = C.PASTA_MODELO / "escolhido.json"
    escolhido = json.loads(esc.read_text())["detector"] if esc.exists() else "watershed"
    if escolhido not in modelos:
        raise SystemExit("Modelos não encontrados. Rode 'python main.py' completo primeiro.")
    return modelos, escolhido


def analisar_foto(caminho, modelos, escolhido):
    """Análise de uma foto única: devolve (dets, valores, total, imagem anotada)."""
    img = carregar_imagem(caminho)
    modelo, _ = modelos[escolhido]
    dets, prev = _prever_imagem(modelo, img, DETECTORES[escolhido])
    total = int(sum(prev))
    return dets, prev, total, desenhar_resultado(img, dets, prev, total, f"[{escolhido}]")
