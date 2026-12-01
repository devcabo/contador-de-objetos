# Contador de objetos

Conta carros, pessoas ou qualquer outra classe do YOLO que cruzam uma linha num vídeo, e gera uma tabela e um gráfico por intervalo de tempo.

![Quadro anotado: cada pessoa recebe um id e a linha branca marca onde a contagem acontece](docs/exemplo.jpg)

## Como funciona

1. O **YOLO11** detecta os objetos de cada quadro.
2. O **ByteTrack** dá um id para cada objeto e o acompanha de um quadro para o outro.
3. Quando o centro de um objeto passa pela linha, ele é contado **uma única vez**, pelo id. O mesmo carro parado em cima da linha não conta de novo.
4. As contagens são agrupadas por intervalo (ex.: a cada 60 s) e salvas em `contagem.csv` e `grafico.png`.

## Uso

```
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

python contar.py video.mp4 --classes car truck bus motorcycle --linha 0.6 --intervalo 60 --video-saida
```

| Opção | O que faz | Padrão |
|---|---|---|
| `--classes` | classes do COCO a contar (`car`, `person`, `bicycle`…) | `car truck bus motorcycle` |
| `--linha` | altura da linha, de 0 (topo) a 1 (base) | `0.5` |
| `--intervalo` | tamanho de cada barra do gráfico, em segundos | `60` |
| `--modelo` | pesos do YOLO (baixados na primeira execução) | `yolo11n.pt` |
| `--saida` | pasta dos resultados | `saida` |
| `--video-saida` | salva também o vídeo com caixas, ids e a linha | desligado |

Saída em `saida/`:

- `contagem.csv`: uma linha por intervalo, uma coluna por classe e o total;
- `grafico.png`: barras empilhadas por classe;
- `video_contado.mp4`: só com `--video-saida`.

![Gráfico de exemplo](docs/grafico.png)

O exemplo acima usa o vídeo de demonstração do repositório de assets da Ultralytics (2 s de pessoas num saguão), com `--classes person --intervalo 1`.

## Teste

```
python teste_contagem.py
```

Confere a regra de cruzamento da linha e o formato do CSV. Não precisa do YOLO instalado.

## Limitações

- A linha é horizontal. Para ruas na vertical, gire o vídeo ou ajuste o código.
- Se o rastreador perder um objeto e der um id novo a ele perto da linha, esse objeto pode ser contado duas vezes.
- Roda na CPU. Vídeos longos levam alguns minutos. Com GPU, instale o PyTorch com CUDA.
