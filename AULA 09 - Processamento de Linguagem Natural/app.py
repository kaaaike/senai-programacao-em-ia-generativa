import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import requests
import streamlit as st
from ultralytics import YOLO

MODELOS = ["yolo26n.pt", "yolo26s.pt", "yolo26m.pt"]  # n = mais rápido; m = mais preciso e lento
RESOLUCOES = [320, 416, 480, 640, 960, 1280]  # múltiplos de 32, exigência do YOLO
TIMEOUT_DOWNLOAD = 15  # segundos
FALHAS_LEITURA_MAX = 30  # leituras seguidas que podem falhar antes de desistir (câmera "acordando")
MAX_DETECCOES = 50

MODO_CAMERA = "📷 Câmera"
MODO_URL = "🔗 URL"
MODO_CAMINHO = "📁 Caminho local"


@dataclass
class Parametros:
    conf: float
    imgsz: int
    linha: int
    mostrar_conf: bool
    mostrar_rotulos: bool
    obrigatorias: list[int] | None  # None = nenhuma obrigatória
    proibidas: list[int] | None  # None = nenhuma proibida


# ------------------------- Entrada e saída de imagens -----------------------
def eh_url(entrada: str) -> bool:
    return urlparse(entrada).scheme in ("http", "https")


def decodificar_bytes_imagem(dados: bytes) -> np.ndarray:
    imagem = cv2.imdecode(np.frombuffer(dados, dtype=np.uint8), cv2.IMREAD_COLOR)
    if imagem is None:
        raise ValueError("Não foi possível decodificar a imagem (formato inválido?).")
    return imagem


def carregar_imagem_url(url: str) -> np.ndarray:
    resp = requests.get(
        url, timeout=TIMEOUT_DOWNLOAD, headers={"User-Agent": "Mozilla/5.0"}
    )
    resp.raise_for_status()
    return decodificar_bytes_imagem(resp.content)


def nome_saida(origem: str) -> Path:
    caminho_limpo = urlparse(origem).path if eh_url(origem) else origem
    return Path.cwd() / f"{Path(caminho_limpo).stem or 'imagem'}_detectado.jpg"


def codificar_jpeg(imagem: np.ndarray, qualidade: int = 85) -> bytes:
    ok, buffer = cv2.imencode(".jpg", imagem, [int(cv2.IMWRITE_JPEG_QUALITY), qualidade])
    if not ok:
        raise IOError("Falha ao codificar a imagem em JPEG.")
    return buffer.tobytes()


def salvar_na_pasta(imagem: np.ndarray, destino: Path) -> None:
    destino.write_bytes(codificar_jpeg(imagem))


def abrir_camera(indice: int) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(indice, backend)
    if not cap.isOpened():
        raise IOError(
            f"Não foi possível abrir a câmera {indice}. "
            "Feche outros apps que usam a câmera (Teams, Zoom, navegador) e tente de novo."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def liberar_camera() -> None:
    cap = st.session_state.pop("camera_cap", None)
    st.session_state.pop("camera_indice", None)
    if cap is not None:
        cap.release()


def obter_camera(indice: int = 0) -> cv2.VideoCapture:
    if st.session_state.get("camera_indice") != indice:
        liberar_camera()
    cap = st.session_state.get("camera_cap")
    if cap is None or not cap.isOpened():
        cap = abrir_camera(indice)
        st.session_state["camera_cap"] = cap
        st.session_state["camera_indice"] = indice
    return cap


# --------------------------------- Detecção ---------------------------------
@st.cache_resource(show_spinner="Carregando modelo...")
def carregar_modelo(nome: str) -> YOLO:
    return YOLO(nome)


def detectar(modelo: YOLO, imagem: np.ndarray, p: Parametros) -> tuple[np.ndarray, Counter]:
    """Detecta tudo na imagem, desenha todas as caixas e devolve (imagem anotada, contagem)."""
    resultado = modelo.predict(
        imagem,
        device="cpu",
        conf=p.conf,
        imgsz=p.imgsz,
        max_det=MAX_DETECCOES,
        verbose=False,
    )[0]
    anotada = resultado.plot(
        line_width=p.linha, conf=p.mostrar_conf, labels=p.mostrar_rotulos
    )
    contagem = Counter(modelo.names[int(c)] for c in resultado.boxes.cls)
    return anotada, contagem


def avaliar_regras(modelo: YOLO, contagem: Counter, p: Parametros) -> list[tuple[bool, str]]:
    regras: list[tuple[bool, str]] = []

    if p.obrigatorias:
        for idx in p.obrigatorias:
            nome = modelo.names[idx]
            qtd = contagem.get(nome, 0)
            regras.append((qtd >= 1, f"Obrigatório: '{nome}' (encontrado: {qtd})"))

    if p.proibidas:
        for idx in p.proibidas:
            nome = modelo.names[idx]
            qtd = contagem.get(nome, 0)
            regras.append((qtd == 0, f"Proibido: '{nome}' (encontrado: {qtd})"))

    return regras


def exibir_validacao(regras: list[tuple[bool, str]]) -> None:
    if not regras:
        return
    if all(ok for ok, _ in regras):
        st.success("✅ **APROVADO** — todas as regras atendidas.")
    else:
        st.error("❌ **REPROVADO** — uma ou mais regras falharam.")
    for ok, msg in regras:
        st.write(f"{'🟢' if ok else '🔴'} {msg}")


# ------------------------------ Barra lateral -------------------------------
def painel_lateral(modo: str) -> tuple[YOLO, Parametros]:
    st.sidebar.title("⚙️ Parâmetros")

    nome_modelo = st.sidebar.selectbox(
        "Modelo",
        MODELOS,
        help="Maior = mais preciso, porém mais lento em CPU. Na primeira vez, o arquivo é baixado.",
    )
    try:
        modelo = carregar_modelo(nome_modelo)
    except Exception as e:
        st.sidebar.error(f"Erro ao carregar {nome_modelo}: {e}")
        st.stop()

    conf = st.sidebar.slider(
        "Confiança mínima",
        0.05,
        0.95,
        0.20,
        0.05,
        help="Baixa = mais detecções (e mais falsos positivos). Alta = só as mais certas.",
    )

    padrao = 480 if modo == MODO_CAMERA else 640
    imgsz = st.sidebar.selectbox(
        "Resolução de inferência",
        RESOLUCOES,
        index=RESOLUCOES.index(padrao),
        key=f"imgsz_{modo}",
        help="Menor = mais rápido e menos RAM. Maior = enxerga objetos menores.",
    )

    linha = st.sidebar.slider("Espessura da linha", 1, 6, 1)
    mostrar_conf = st.sidebar.checkbox("Mostrar confiança no rótulo", value=True)
    mostrar_rotulos = st.sidebar.checkbox("Mostrar rótulos", value=True)

    nomes_ordenados = sorted(modelo.names.values())

    obrigatorias_sel = st.sidebar.multiselect(
        "Objeto obrigatório (vazio = nenhum)",
        nomes_ordenados,
        key=f"obrig_{modo}",
    )
    proibidas_sel = st.sidebar.multiselect(
        "Objeto proibido (vazio = nenhum)",
        nomes_ordenados,
        key=f"proib_{modo}",
    )

    obrigatorias = [i for i, nome in modelo.names.items() if nome in obrigatorias_sel] or None
    proibidas = [i for i, nome in modelo.names.items() if nome in proibidas_sel] or None

    params = Parametros(
        conf=conf,
        imgsz=imgsz,
        linha=linha,
        mostrar_conf=mostrar_conf,
        mostrar_rotulos=mostrar_rotulos,
        obrigatorias=obrigatorias,
        proibidas=proibidas,
    )
    return modelo, params


# ------------------------------ Modos de fonte ------------------------------
def mostrar_resultado(
    chave: str, origem: str, imagem: np.ndarray, modelo: YOLO, p: Parametros
) -> None:
    anotada, contagem = detectar(modelo, imagem, p)
    regras = avaliar_regras(modelo, contagem, p)

    col_img, col_info = st.columns([3, 1])
    with col_img:
        st.image(anotada, channels="BGR", caption=f"Origem: {origem}")
        exibir_validacao(regras)
    with col_info:
        st.metric("Objetos detectados", sum(contagem.values()))
        if contagem:
            linhas = contagem.most_common()
            st.dataframe(
                {"Classe": [c for c, _ in linhas], "Qtd": [q for _, q in linhas]},
                hide_index=True,
            )
        destino = nome_saida(origem)
        st.download_button(
            "⬇️ Baixar imagem",
            data=codificar_jpeg(anotada),
            file_name=destino.name,
            mime="image/jpeg",
            key=f"download_{chave}",
        )
        if st.button("💾 Salvar na pasta do app", key=f"salvar_{chave}"):
            salvar_na_pasta(anotada, destino)
            st.success(f"Salva em: {destino}")


def modo_url(modelo: YOLO, p: Parametros) -> None:
    entrada = st.text_input("Link da imagem (http/https)", key="entrada_url").strip()

    if st.button("Carregar e detectar", key="carregar_url"):
        if not entrada:
            st.warning("Informe uma URL antes de clicar em **Carregar e detectar**.")
        elif not eh_url(entrada):
            st.warning("Informe um link válido começando com `http://` ou `https://`.")
        else:
            try:
                st.session_state["imagem_url"] = (entrada, carregar_imagem_url(entrada))
            except requests.RequestException as e:
                st.error(f"Erro ao baixar a imagem: {e}")
            except ValueError as e:
                st.error(f"Erro: {e}")

    carregada = st.session_state.get("imagem_url")
    if carregada:
        origem, imagem = carregada
        mostrar_resultado("url", origem, imagem, modelo, p)
    else:
        st.info("Informe a URL da imagem e clique em **Carregar e detectar**.")


def modo_arquivo_local(modelo: YOLO, p: Parametros) -> None:
    arquivo = st.file_uploader(
        "Selecione uma imagem do computador",
        type=["jpg", "jpeg", "png", "webp"],
        key="upload_arquivo_local",
    )

    if st.button("Carregar e detectar", key="carregar_caminho"):
        if arquivo is None:
            st.warning("Selecione um arquivo de imagem antes de clicar em **Carregar e detectar**.")
        else:
            try:
                imagem = decodificar_bytes_imagem(arquivo.getvalue())
                st.session_state["imagem_caminho"] = (arquivo.name, imagem)
            except ValueError as e:
                st.error(f"Erro: {e}")

    carregada = st.session_state.get("imagem_caminho")
    if carregada:
        origem, imagem = carregada
        mostrar_resultado("caminho", origem, imagem, modelo, p)
    else:
        st.info("Escolha uma imagem no computador e clique em **Carregar e detectar**.")


def modo_camera(modelo: YOLO, p: Parametros, indice: int = 0) -> None:
    ligar = st.toggle("Ligar câmera", key="ligar_camera")
    if not ligar:
        liberar_camera()
        st.info("Ative **Ligar câmera** para iniciar. Os parâmetros da barra lateral valem na hora.")
        return

    if st.button("📸 Salvar print na pasta do app"):
        quadro_salvo = st.session_state.get("ultimo_quadro")
        if quadro_salvo is None:
            st.warning("Ainda não há quadro para salvar.")
        else:
            destino = Path.cwd() / f"camera_{datetime.now():%Y%m%d_%H%M%S}.jpg"
            salvar_na_pasta(quadro_salvo, destino)
            st.success(f"Print salvo em: {destino}")

    try:
        cap = obter_camera(indice)
    except IOError as e:
        st.error(str(e))
        return

    area_video = st.empty()
    area_status = st.empty()
    area_regras = st.empty()
    fps_suave = 0.0
    falhas = 0

    while True:
        inicio = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            falhas += 1
            if falhas >= FALHAS_LEITURA_MAX:
                st.warning("A câmera parou de entregar quadros; desligue e ligue de novo.")
                liberar_camera()
                break
            time.sleep(0.05)
            continue
        falhas = 0

        quadro, contagem = detectar(modelo, frame, p)
        regras = avaliar_regras(modelo, contagem, p)
        st.session_state["ultimo_quadro"] = quadro

        fps_atual = 1.0 / max(time.perf_counter() - inicio, 1e-6)
        fps_suave = fps_atual if fps_suave == 0 else 0.9 * fps_suave + 0.1 * fps_atual

        area_video.image(quadro, channels="BGR", output_format="JPEG")
        area_status.caption(f"FPS: {fps_suave:.1f} | Objetos: {sum(contagem.values())}")
        with area_regras.container():
            exibir_validacao(regras)


# --------------------------------- Principal --------------------------------
def main() -> None:
    st.set_page_config(page_title="Detector YOLO26", page_icon="🎯", layout="wide")
    st.title("🎯 Detector de objetos")

    modo = st.radio(
        "Fonte",
        [MODO_CAMERA, MODO_URL, MODO_CAMINHO],
        horizontal=True,
        label_visibility="collapsed",
    )
    modelo, params = painel_lateral(modo)

    if modo != MODO_CAMERA:
        liberar_camera()

    if modo == MODO_CAMERA:
        modo_camera(modelo, params, 0)
    elif modo == MODO_URL:
        modo_url(modelo, params)
    else:
        modo_arquivo_local(modelo, params)


main()