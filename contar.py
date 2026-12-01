"""Conta objetos (carros, pessoas, etc.) que cruzam uma linha num vídeo, usando YOLO com rastreamento.

Uso:
    python contar.py video.mp4 --classes car truck bus --linha 0.6 --intervalo 60 --video-saida
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def cruzou(y_antes: float, y_agora: float, linha: float) -> bool:
    """True se o centro do objeto passou pela linha entre um quadro e o seguinte (em qualquer sentido)."""
    return (y_antes < linha <= y_agora) or (y_antes >= linha > y_agora)


def salvar_csv(caminho: Path, contagem: dict, classes: list, intervalo: int) -> None:
    with caminho.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["inicio_s", *classes, "total"])
        for bloco in range(max(contagem, default=-1) + 1):
            linha = [contagem[bloco][c] for c in classes]
            w.writerow([bloco * intervalo, *linha, sum(linha)])


def salvar_grafico(caminho: Path, contagem: dict, classes: list, intervalo: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blocos = list(range(max(contagem, default=-1) + 1))
    rotulos = [f"{b * intervalo // 60:02d}:{b * intervalo % 60:02d}" for b in blocos]
    fig, ax = plt.subplots(figsize=(max(6, len(blocos) * 0.6), 4))
    base = [0] * len(blocos)
    tons = ["#111111", "#555555", "#999999", "#cccccc"]
    for i, c in enumerate(classes):
        valores = [contagem[b][c] for b in blocos]
        ax.bar(rotulos, valores, bottom=base, label=c, color=tons[i % len(tons)], edgecolor="#111111")
        base = [x + y for x, y in zip(base, valores)]
    ax.set_xlabel(f"início do intervalo (mm:ss, a cada {intervalo} s)")
    ax.set_ylabel("objetos que cruzaram a linha")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Conta objetos que cruzam uma linha horizontal num vídeo.")
    p.add_argument("video", help="caminho do vídeo")
    p.add_argument("--classes", nargs="+", default=["car", "truck", "bus", "motorcycle"],
                   help="classes do COCO a contar (ex.: car person bicycle)")
    p.add_argument("--linha", type=float, default=0.5, help="altura da linha, de 0 (topo) a 1 (base)")
    p.add_argument("--intervalo", type=int, default=60, help="tamanho de cada intervalo do gráfico, em segundos")
    p.add_argument("--modelo", default="yolo11n.pt", help="pesos do YOLO (baixados na primeira vez)")
    p.add_argument("--saida", default="saida", help="pasta dos resultados")
    p.add_argument("--video-saida", action="store_true", help="salva também o vídeo com as caixas e a linha")
    a = p.parse_args()

    if not 0 < a.linha < 1:
        p.error("--linha precisa estar entre 0 e 1")
    if a.intervalo <= 0:
        p.error("--intervalo precisa ser maior que zero")
    video = Path(a.video)
    if not video.is_file():
        p.error(f"vídeo não encontrado: {video}")

    import cv2
    from ultralytics import YOLO

    modelo = YOLO(a.modelo)
    nomes = modelo.names
    desconhecidas = [c for c in a.classes if c not in nomes.values()]
    if desconhecidas:
        p.error(f"classes desconhecidas: {', '.join(desconhecidas)}. Válidas: {', '.join(sorted(nomes.values()))}")
    ids = [k for k, v in nomes.items() if v in a.classes]

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if altura <= 0:
        p.error(f"não consegui ler o vídeo: {video}")
    linha_px = altura * a.linha

    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    ultimo_y: dict[int, float] = {}
    contados: set[int] = set()
    contagem: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    gravador = None

    resultados = modelo.track(source=str(video), stream=True, persist=True, classes=ids,
                              tracker="bytetrack.yaml", verbose=False)
    for quadro, r in enumerate(resultados):
        bloco = int(quadro / fps // a.intervalo)
        contagem[bloco]  # garante o intervalo no gráfico mesmo sem objetos
        if r.boxes.id is not None:
            for (_, y, _, _), tid, cls in zip(r.boxes.xywh.tolist(), r.boxes.id.int().tolist(), r.boxes.cls.int().tolist()):
                if tid in ultimo_y and tid not in contados and cruzou(ultimo_y[tid], y, linha_px):
                    contados.add(tid)  # cada objeto conta uma vez só
                    contagem[bloco][nomes[cls]] += 1
                ultimo_y[tid] = y
        if a.video_saida:
            img = r.plot()
            larg = img.shape[1]
            cv2.line(img, (0, int(linha_px)), (larg, int(linha_px)), (255, 255, 255), 2)
            cv2.putText(img, f"total: {len(contados)}", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
            if gravador is None:
                gravador = cv2.VideoWriter(str(saida / "video_contado.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                           fps, (larg, img.shape[0]))
            gravador.write(img)
    if gravador is not None:
        gravador.release()

    salvar_csv(saida / "contagem.csv", contagem, a.classes, a.intervalo)
    salvar_grafico(saida / "grafico.png", contagem, a.classes, a.intervalo)
    totais = {c: sum(contagem[b][c] for b in contagem) for c in a.classes}
    print("Total por classe:", ", ".join(f"{c}={n}" for c, n in totais.items()), f"| geral={len(contados)}")
    print(f"Resultados em {saida.resolve()}")


if __name__ == "__main__":
    main()
