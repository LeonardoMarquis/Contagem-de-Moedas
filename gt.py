"""Leitura/escrita do gabarito (ground truth): um CSV por imagem, com x, y, raio e valor."""
import csv
from pathlib import Path

CAMPOS = ["x", "y", "raio", "valor_centavos"]


def caminho_csv(caminho_imagem):
    return Path(caminho_imagem).with_suffix(".csv")


def existe(caminho_imagem):
    return caminho_csv(caminho_imagem).exists()


def salvar(caminho_imagem, moedas):
    """moedas: lista de dicts com x, y, raio, valor_centavos."""
    with open(caminho_csv(caminho_imagem), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        for m in moedas:
            w.writerow({"x": round(float(m["x"]), 1), "y": round(float(m["y"]), 1),
                        "raio": round(float(m["raio"]), 1), "valor_centavos": int(m["valor_centavos"])})


def carregar(caminho_imagem):
    with open(caminho_csv(caminho_imagem), newline="", encoding="utf-8") as f:
        return [{"x": float(r["x"]), "y": float(r["y"]), "raio": float(r["raio"]),
                 "valor_centavos": int(r["valor_centavos"])} for r in csv.DictReader(f)]


def total(moedas):
    return sum(m["valor_centavos"] for m in moedas)
