"""Autoteste da lógica de contagem: python teste_contagem.py"""
import csv
import tempfile
from collections import defaultdict
from pathlib import Path

from contar import cruzou, salvar_csv

# cruzamento da linha (y cresce para baixo)
assert cruzou(90, 110, 100)        # desceu passando pela linha
assert cruzou(110, 90, 100)        # subiu passando pela linha
assert cruzou(99, 100, 100)        # encostou na linha descendo
assert not cruzou(80, 95, 100)     # ainda acima
assert not cruzou(105, 120, 100)   # já abaixo
assert not cruzou(100, 100, 100)   # parado em cima da linha

# CSV: intervalos sem objetos aparecem com zero e o total soma as classes
contagem = defaultdict(lambda: defaultdict(int))
contagem[0]["car"] = 3
contagem[2]["car"] = 1
contagem[2]["bus"] = 2
with tempfile.TemporaryDirectory() as d:
    arq = Path(d) / "c.csv"
    salvar_csv(arq, contagem, ["car", "bus"], 60)
    linhas = list(csv.reader(arq.open(encoding="utf-8")))
assert linhas[0] == ["inicio_s", "car", "bus", "total"]
assert linhas[1] == ["0", "3", "0", "3"]
assert linhas[2] == ["60", "0", "0", "0"]
assert linhas[3] == ["120", "1", "2", "3"]

print("OK")
