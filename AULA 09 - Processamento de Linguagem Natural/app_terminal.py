import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import requests
from ultralytics import YOLO

MODELO = "yolo26n.pt"  # variante "nano": a mais leve e rápida em CPU
CONFIANCA_IMAGEM = 0.20  # imagem estática: aceita mais detecções (você analisa depois)
CONFIANCA_CAMERA = 0.20  # vídeo ao vivo: mais alto, senão a tela enche de falsos positivos piscando
IMGSZ_IMAGEM = 640
IMGSZ_CAMERA = 480       # menor que 640 = mais FPS em CPU (precisa ser múltiplo de 32)
INDICE_CAMERA = 0        # 0 = câmera padrão; se tiver outra câmera, tente 1, 2...
TIMEOUT_DOWNLOAD = 15    # segundos
LINHA_IMAGEM = 1         # espessura das caixas no modo imagem (1 = mais fina)
LINHA_CAMERA = 1         # espessura das caixas no modo câmera
MOSTRAR_CONFIANCA = True # False tira o número (ex.: 0.87) do rótulo e deixa só o nome da classe
JANELA = "CAMERA (s salvar e q/ESC sair)"
ENTRADAS_CAMERA = ("camera", "câmera", "cam")


# ------------------------------ Modo imagem ---------------------------------
def eh_url(entrada: str) -> bool:
    """Decide se a entrada é link ou caminho de arquivo."""
    return urlparse(entrada).scheme in ("http", "https")


def carregar_imagem(entrada: str) -> np.ndarray:
    """Retorna a imagem em BGR (formato nativo do OpenCV), de URL ou disco."""
    if eh_url(entrada):
        resp = requests.get(
            entrada, timeout=TIMEOUT_DOWNLOAD, headers={"User-Agent": "Mozilla/5.0"}
        )
        resp.raise_for_status()
        buffer = np.frombuffer(resp.content, dtype=np.uint8)
        imagem = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    else:
        caminho = Path(entrada.strip('"').strip("'")).expanduser()
        if not caminho.is_file():
            raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
        imagem = cv2.imdecode(np.fromfile(str(caminho), dtype=np.uint8), cv2.IMREAD_COLOR)

    if imagem is None:
        raise ValueError("Não foi possível decodificar a imagem (formato inválido?).")
    return imagem


def nome_saida(entrada: str) -> Path:
    """Gera <nome>_detectado.jpg no diretório de execução (cwd)."""
    origem = urlparse(entrada).path if eh_url(entrada) else entrada.strip("\"'")
    base = Path(origem).stem or "imagem"
    return Path.cwd() / f"{base}_detectado.jpg"


def detectar_imagem(entrada: str) -> Path:
    imagem = carregar_imagem(entrada)
    modelo = YOLO(MODELO)
    resultado = modelo.predict(
        imagem, device="cpu", conf=CONFIANCA_IMAGEM, imgsz=IMGSZ_IMAGEM, verbose=False
    )[0]

    contagem = Counter(modelo.names[int(c)] for c in resultado.boxes.cls)
    anotada = resultado.plot(line_width=LINHA_IMAGEM, conf=MOSTRAR_CONFIANCA)

    saida = nome_saida(entrada)
    if not cv2.imwrite(str(saida), anotada):
        raise IOError(f"Falha ao salvar a imagem em {saida}")

    print(f"\nObjetos detectados: {sum(contagem.values())}")
    for classe, qtd in contagem.most_common():
        print(f"  - {classe}: {qtd}")
    print(f"\nImagem salva em: {saida}")
    return saida


# ------------------------------ Modo câmera ---------------------------------
def abrir_camera(indice: int) -> cv2.VideoCapture:
    # No Windows, o backend DirectShow abre a câmera bem mais rápido que o padrão (MSMF).
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(indice, backend)
    if not cap.isOpened():
        raise IOError(
            f"Não foi possível abrir a câmera {indice}. "
            "Feche outros apps que usam a câmera (Teams, Zoom, navegador) e tente de novo."
        )
    # Pedir 640x480 já na captura: quadros menores = menos trabalho antes mesmo do modelo.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def detectar_camera(indice: int = INDICE_CAMERA) -> None:
    # O modelo é carregado UMA vez, fora do loop. Carregar a cada frame
    # custaria centenas de ms por quadro e derrubaria o FPS a quase zero.
    modelo = YOLO(MODELO)
    cap = abrir_camera(indice)
    fps_suave = 0.0  # média móvel: o FPS "cru" de cada frame pula demais para ler
    print("Câmera aberta. Pressione 'q' ou ESC para sair, 's' para salvar um print.")

    try:
        while True:
            inicio = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                print("Falha ao ler frame da câmera; encerrando.")
                break

            resultado = modelo.predict(
                frame, device="cpu", conf=CONFIANCA_CAMERA, imgsz=IMGSZ_CAMERA, verbose=False
            )[0]
            quadro = resultado.plot(line_width=LINHA_CAMERA, conf=MOSTRAR_CONFIANCA)

            # FPS = 1 / tempo total do ciclo (leitura + inferência + desenho).
            fps_atual = 1.0 / max(time.perf_counter() - inicio, 1e-6)
            fps_suave = fps_atual if fps_suave == 0 else 0.9 * fps_suave + 0.1 * fps_atual
            texto = f"FPS: {fps_suave:.1f} | Objetos: {len(resultado.boxes)}"
            cv2.putText(quadro, texto, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow(JANELA, quadro)

            tecla = cv2.waitKey(1) & 0xFF  # waitKey(1) também é o que atualiza a janela
            if tecla in (ord("q"), 27):  # 27 = ESC
                break
            if tecla == ord("s"):
                arquivo = Path.cwd() / f"camera_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(str(arquivo), quadro)
                print(f"Print salvo em: {arquivo}")
            # Fechar a janela no "X" não gera tecla; sem esta checagem o loop reabriria a janela.
            if cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        # Sempre libera a câmera, mesmo com erro ou Ctrl+C; senão ela fica "presa" para outros apps.
        cap.release()
        cv2.destroyAllWindows()


# --------------------------------- Principal --------------------------------
def main() -> None:
    entrada = (
        sys.argv[1]
        if len(sys.argv) > 1
        else input('URL, caminho da imagem ou camera: ').strip()
    )
    try:
        if entrada.lower() in ENTRADAS_CAMERA:
            detectar_camera()
        else:
            detectar_imagem(entrada)
    except requests.RequestException as e:
        print(f"Erro ao baixar a imagem: {e}")
    except (FileNotFoundError, ValueError, IOError) as e:
        print(f"Erro: {e}")


if __name__ == "__main__":
    main()