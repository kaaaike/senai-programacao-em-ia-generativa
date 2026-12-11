"""
Central de suporte por voz: o cliente fala, o celularzinho responde.

Fluxo: microfone -> faster-whisper -> PLN (NLTK) -> base de conhecimento -> resposta
Chamados e mensagens ficam registrados em SQLite.

Instalar: pip install -U streamlit nltk numpy sounddevice faster-whisper "av<19"
Rodar:    streamlit run app_suporte.py
"""
import html
import queue
import re
import sqlite3
import threading
import unicodedata
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import nltk
import numpy as np
import sounddevice as sd
import streamlit as st
from faster_whisper import WhisperModel
from nltk.stem.snowball import SnowballStemmer
from nltk.tokenize import RegexpTokenizer

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000        # Taxa nativa esperada pelo Whisper
BLOCO_SEGUNDOS = 0.1       # Tamanho de cada bloco lido do microfone
LIMIAR_VOZ = 0.012         # Energia (RMS) acima disso = alguém falando; ajuste ao seu microfone
PAUSA_SEGUNDOS = 1.2       # Silêncio que marca o FIM da fala do cliente
MIN_FALA_SEGUNDOS = 0.6    # Fala menor que isso é ruído (clique, tosse) e é ignorada
MAX_FALA_SEGUNDOS = 20     # Teto de segurança caso o ambiente nunca fique em silêncio

MODEL_SIZE = "small"
DEVICE = "cpu"             # Para GPU: "cuda"
COMPUTE_TYPE = "int8"      # Para GPU: "float16"

DB_PATH = Path(__file__).with_name("suporte.db")
STATUS_FINAIS = {"resolvido", "escalado"}
PASTA_CHAMADOS = Path(__file__).with_name("chamados")   # onde "Salvar chamado" grava os .txt

# ---------------------------------------------------------------------------
# BASE DE CONHECIMENTO (edite aqui para ensinar novas respostas)
#   palavras : termos que o cliente costuma dizer (o PLN compara pelos radicais)
#   solucoes : passos oferecidos UM de cada vez, do mais simples ao mais custoso
# ---------------------------------------------------------------------------
BASE_CONHECIMENTO = {
    "servidor": {
        "titulo": "Erro no servidor",
        "palavras": [
            "servidor", "servidores", "servico", "indisponivel", "instavel",
            "sobrecarga", "sobrecarregado", "manutencao", "gateway", "offline",
        ],
        "solucoes": [
            "Aguarde 2 minutos e atualize a página (F5 ou Ctrl+F5). Erros de indisponibilidade costumam ser temporários.",
            "Abra o sistema em outro navegador ou em uma aba anônima, para descartar problemas de cache.",
            "Veja se outras pessoas da sua equipe têm o mesmo erro. Se sim, a falha está no servidor e não no seu equipamento.",
        ],
    },
    "rede": {
        "titulo": "Erro na rede",
        "palavras": [
            "rede", "internet", "conexao", "conectar", "wifi", "roteador", "modem",
            "dns", "vpn", "lento", "lentidao", "latencia", "ping", "sinal",
            "cabo", "desconectando", "oscilando",
        ],
        "solucoes": [
            "Reinicie o roteador/modem: tire da tomada por 30 segundos, ligue de novo e aguarde 2 minutos.",
            "Teste outro site ou aplicativo, e se possível outro aparelho na mesma rede. Assim vemos se o problema é geral ou só deste dispositivo.",
            "Se estiver no Wi-Fi, chegue mais perto do roteador ou use cabo de rede. Se usa VPN, desconecte e teste de novo.",
        ],
    },
    "requisicao": {
        "titulo": "Erro na requisição",
        "palavras": [
            "requisicao", "requisicoes", "request", "payload", "json", "parametro",
            "formulario", "endpoint", "api", "url", "token", "autenticacao",
            "permissao", "negado", "invalido", "cabecalho",
        ],
        "solucoes": [
            "Confira se o endereço (URL) e os dados enviados estão corretos, sem espaços ou caracteres sobrando.",
            "Saia da sua conta (logout), entre de novo e repita a operação. Isso renova sua autenticação e permissões.",
            "Limpe o cache do navegador (Ctrl+Shift+Del) ou teste em outro navegador e repita a operação.",
        ],
    },
}

# Códigos citados pelo cliente valem mais que palavras soltas na classificação.
CODIGOS_HTTP = {
    "500": ("servidor", "houve uma falha interna no servidor"),
    "502": ("servidor", "o servidor recebeu uma resposta inválida de outro servidor"),
    "503": ("servidor", "o servidor está temporariamente indisponível ou sobrecarregado"),
    "504": ("servidor", "o servidor demorou demais para responder"),
    "400": ("requisicao", "a requisição foi enviada com dados inválidos"),
    "401": ("requisicao", "falta uma autenticação válida"),
    "403": ("requisicao", "você não tem permissão para acessar esse recurso"),
    "404": ("requisicao", "o endereço ou recurso pedido não foi encontrado"),
    "408": ("requisicao", "a requisição demorou demais para ser enviada"),
    "429": ("requisicao", "foram feitas requisições demais em pouco tempo"),
}

# Intenções de acompanhamento, comparadas por palavra exata (sem acento).
PALAVRAS_SUCESSO = {"funcionou", "resolveu", "resolvido", "consegui", "normalizou", "voltou", "obrigado", "obrigada", "valeu"}
PALAVRAS_FALHA = {"continua", "persiste", "persistindo", "ainda", "igual"}
PALAVRAS_SUCESSO_NEGAVEIS = {"funcionou", "resolveu", "adiantou", "voltou", "consegui", "normalizou"}


# ---------------------------------------------------------------------------
# DOMÍNIO
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Mensagem:
    autor: str          # "cliente" | "suporte"
    texto: str
    criado_em: str      # ISO: 2026-12-11T15:30:42

    @property
    def hora(self) -> str:
        return self.criado_em[11:16]


@dataclass(frozen=True)
class Chamado:
    id: int
    protocolo: str
    categoria: str | None
    passo: int          # índice (0-based) da solução em andamento
    status: str         # aberto | em_atendimento | resolvido | escalado
    criado_em: str


@dataclass(frozen=True)
class Resposta:
    texto: str
    categoria: str | None
    passo: int
    status: str


# ---------------------------------------------------------------------------
# PERSISTÊNCIA (SQLite)
# ---------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS chamados (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    protocolo TEXT NOT NULL UNIQUE,
    categoria TEXT,
    passo INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'aberto',
    criado_em TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS mensagens (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chamado_id INTEGER NOT NULL REFERENCES chamados(id),
    autor TEXT NOT NULL,
    texto TEXT NOT NULL,
    criado_em TEXT NOT NULL
);
"""


def agora() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path):
        self.path = path
        with self._conn() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        # Uma conexão por operação: o sqlite3 não deixa compartilhar conexão entre
        # threads, e aqui escrevem a thread do microfone e a thread da tela.
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        try:
            with con:  # commit (ou rollback em caso de erro)
                yield con
        finally:
            con.close()

    def criar_chamado(self) -> Chamado:
        protocolo = f"CH-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"
        with self._conn() as con:
            cur = con.execute(
                "INSERT INTO chamados (protocolo, criado_em) VALUES (?, ?)", (protocolo, agora())
            )
            return self._chamado(con, cur.lastrowid)

    def obter_chamado(self, chamado_id: int) -> Chamado:
        with self._conn() as con:
            return self._chamado(con, chamado_id)

    @staticmethod
    def _chamado(con: sqlite3.Connection, chamado_id: int) -> Chamado:
        r = con.execute("SELECT * FROM chamados WHERE id = ?", (chamado_id,)).fetchone()
        return Chamado(r["id"], r["protocolo"], r["categoria"], r["passo"], r["status"], r["criado_em"])

    def atualizar_chamado(self, chamado_id: int, resposta: Resposta) -> None:
        with self._conn() as con:
            con.execute(
                "UPDATE chamados SET categoria = ?, passo = ?, status = ? WHERE id = ?",
                (resposta.categoria, resposta.passo, resposta.status, chamado_id),
            )

    def add_mensagem(self, chamado_id: int, autor: str, texto: str) -> None:
        with self._conn() as con:
            con.execute(
                "INSERT INTO mensagens (chamado_id, autor, texto, criado_em) VALUES (?, ?, ?, ?)",
                (chamado_id, autor, texto, agora()),
            )

    def listar_mensagens(self, chamado_id: int) -> list[Mensagem]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT autor, texto, criado_em FROM mensagens WHERE chamado_id = ? ORDER BY id",
                (chamado_id,),
            ).fetchall()
        return [Mensagem(r["autor"], r["texto"], r["criado_em"]) for r in rows]


# ---------------------------------------------------------------------------
# PLN (NLTK) + ATENDENTE
# ---------------------------------------------------------------------------
class ProcessadorPLN:
    """Normaliza o texto falado: minúsculas, sem acento, sem stopwords, radicais."""

    def __init__(self):
        self.tokenizador = RegexpTokenizer(r"\w+")        # não exige download de modelos
        self.stemmer = SnowballStemmer("portuguese")      # radicalização em PT-BR
        self.stopwords = self._carregar_stopwords()

    def _carregar_stopwords(self) -> set[str]:
        from nltk.corpus import stopwords

        nltk.download("stopwords", quiet=True)            # baixa uma vez, depois usa o cache local
        try:
            return {self._sem_acentos(p) for p in stopwords.words("portuguese")}
        except LookupError:                               # sem internet na 1ª execução
            return set()

    @staticmethod
    def _sem_acentos(texto: str) -> str:
        # Whisper devolve acentuado; a base de conhecimento é escrita sem acento.
        decomposto = unicodedata.normalize("NFKD", texto)
        return "".join(c for c in decomposto if not unicodedata.combining(c))

    def tokens(self, texto: str) -> list[str]:
        texto = self._sem_acentos(texto.lower())
        texto = re.sub(r"wi[\s-]?fi", "wifi", texto)       # "Wi-Fi" vira um único termo
        return self.tokenizador.tokenize(texto)

    def radicais(self, texto: str) -> set[str]:
        return {self.stemmer.stem(t) for t in self.tokens(texto) if t not in self.stopwords}


class Atendente:
    """Decide a resposta a partir do que o cliente falou e do estado do chamado."""

    def __init__(self, pln: ProcessadorPLN, base: dict):
        self.pln = pln
        self.base = base
        # Radicais das palavras-chave calculados uma vez: compara radical com radical,
        # então "servidores", "servidor" e "servidor's" caem no mesmo termo.
        self._indice = {cat: pln.radicais(" ".join(d["palavras"])) for cat, d in base.items()}

    def responder(self, chamado: Chamado, texto: str) -> Resposta:
        cat = chamado.categoria
        intencao = self._intencao(self.pln.tokens(texto))

        if cat and intencao == "sucesso":
            return Resposta(
                f"Que bom que deu certo! Chamado {chamado.protocolo} encerrado como resolvido. "
                "Se precisar, abra um novo atendimento. 😊",
                cat, chamado.passo, "resolvido",
            )

        if cat and intencao == "falha":
            proximo = chamado.passo + 1
            if proximo < len(self.base[cat]["solucoes"]):
                return Resposta(
                    self._texto_passo(cat, proximo, "Sem problemas, vamos para a próxima tentativa."),
                    cat, proximo, "em_atendimento",
                )
            # Acabaram as soluções conhecidas: escalar é melhor que repetir a mesma resposta.
            return Resposta(
                f"Sinto muito, não consegui resolver pelo atendimento automático. Encaminhei o chamado "
                f"{chamado.protocolo} para a equipe técnica, que entrará em contato. Obrigado pela paciência!",
                cat, chamado.passo, "escalado",
            )

        nova_cat, codigo = self._classificar(texto)
        if nova_cat and nova_cat != cat:
            titulo = self.base[nova_cat]["titulo"].lower()
            detalhe = f" O código {codigo} indica que {CODIGOS_HTTP[codigo][1]}." if codigo else ""
            return Resposta(
                self._texto_passo(nova_cat, 0, f"Entendi, parece ser um {titulo}.{detalhe}"),
                nova_cat, 0, "em_atendimento",
            )

        if cat:  # chamado em andamento e a fala não trouxe nada novo
            return Resposta(
                'Não entendi bem. O passo anterior funcionou? Diga "funcionou" ou "não funcionou", '
                "ou descreva outro problema.",
                cat, chamado.passo, chamado.status,
            )
        return Resposta(
            "Não consegui identificar o problema. Pode descrever de outra forma? Atendo erros de servidor "
            "(ex.: erro 503), de rede (ex.: sem internet) e de requisição (ex.: erro 404).",
            None, 0, "aberto",
        )

    def _texto_passo(self, cat: str, idx: int, intro: str) -> str:
        solucoes = self.base[cat]["solucoes"]
        return f"{intro}\n\nPasso {idx + 1} de {len(solucoes)}: {solucoes[idx]}\n\nMe avise se funcionou ou não."

    def _classificar(self, texto: str) -> tuple[str | None, str | None]:
        """Pontua cada categoria: 1 ponto por radical em comum, 3 por código HTTP citado."""
        pontos = {cat: len(self.pln.radicais(texto) & radicais) for cat, radicais in self._indice.items()}
        codigo = None
        for token in self.pln.tokens(texto):
            if token in CODIGOS_HTTP:
                pontos[CODIGOS_HTTP[token][0]] += 3
                codigo = codigo or token

        ranking = sorted(pontos.items(), key=lambda p: p[1], reverse=True)
        if ranking[0][1] == 0 or ranking[0][1] == ranking[1][1]:   # nada achado ou empate: não chuta
            return None, None
        return ranking[0][0], codigo

    @staticmethod
    def _intencao(tokens: list[str]) -> str | None:
        # Usa tokens brutos (com "não"): o filtro de stopwords apagaria a negação.
        t = set(tokens)
        falhou = ("nao" in t and bool(t & PALAVRAS_SUCESSO_NEGAVEIS)) or bool(t & PALAVRAS_FALHA)
        if falhou:
            return "falha"
        return "sucesso" if t & PALAVRAS_SUCESSO else None


# ---------------------------------------------------------------------------
# MICROFONE + WHISPER (thread em background)
# ---------------------------------------------------------------------------
class Transcriber:
    """Captura o microfone, detecta o fim de cada fala e entrega o texto via callback."""

    def __init__(self, on_text: Callable[[str], None]):
        self._on_text = on_text
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._model: WhisperModel | None = None
        self.status = "parado"

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        self._stop_event.clear()               # idempotente: "Iniciar" logo após "Parar" retoma a thread
        if not self.running:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def _run(self) -> None:
        try:
            if self._model is None:
                self.status = "carregando modelo..."
                self._model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)

            fila: queue.Queue = queue.Queue()

            def on_audio(indata, frames, time_info, status):
                fila.put(indata.copy())        # callback só enfileira: o microfone nunca para

            pre_roll: deque = deque(maxlen=3)  # ~300 ms antes da voz, para não cortar a 1ª sílaba
            fala: list[np.ndarray] = []
            falando, amostras, silencio = False, 0, 0
            self.status = "ouvindo..."

            with sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                blocksize=int(SAMPLE_RATE * BLOCO_SEGUNDOS), callback=on_audio,
            ):
                while not self._stop_event.is_set():
                    try:
                        bloco = fila.get(timeout=0.2)   # timeout para reagir ao stop
                    except queue.Empty:
                        continue

                    tem_voz = float(np.sqrt(np.mean(bloco ** 2))) > LIMIAR_VOZ

                    if not falando:
                        if tem_voz:
                            falando, silencio = True, 0
                            fala = list(pre_roll) + [bloco]
                            amostras = sum(len(b) for b in fala)
                        else:
                            pre_roll.append(bloco)
                        continue

                    fala.append(bloco)
                    amostras += len(bloco)
                    silencio = 0 if tem_voz else silencio + len(bloco)

                    # Fim de turno: pausa depois da fala (ou teto de segurança).
                    if silencio >= PAUSA_SEGUNDOS * SAMPLE_RATE or amostras >= MAX_FALA_SEGUNDOS * SAMPLE_RATE:
                        if amostras >= MIN_FALA_SEGUNDOS * SAMPLE_RATE:
                            self._transcrever(np.squeeze(np.concatenate(fala)))
                        fala, falando, amostras, silencio = [], False, 0, 0
                        pre_roll.clear()
        except Exception as exc:  # microfone ausente, driver, modelo...
            self.status = f"erro: {exc}"
        else:
            self.status = "parado"

    def _transcrever(self, audio: np.ndarray) -> None:
        self.status = "transcrevendo..."
        # vad_filter evita que o Whisper invente frases em trechos sem fala.
        segments, _ = self._model.transcribe(audio, language="pt", vad_filter=True)
        texto = " ".join(seg.text.strip() for seg in segments).strip()
        if texto:
            self._on_text(texto)
        self.status = "ouvindo..."


# ---------------------------------------------------------------------------
# ORQUESTRAÇÃO: liga microfone, atendente e banco
# ---------------------------------------------------------------------------
class SupportSession:
    def __init__(self, db: Database, atendente: Atendente):
        self.db = db
        self.atendente = atendente
        self.chamado_id: int | None = None
        self._lock = threading.Lock()          # a fala (thread do mic) e o botão Novo (tela) mexem no mesmo chamado
        self.transcriber = Transcriber(on_text=self._cliente_falou)

    def novo_atendimento(self) -> None:
        with self._lock:
            chamado = self.db.criar_chamado()
            self.chamado_id = chamado.id
            # A 1ª mensagem do atendimento é sempre o protocolo.
            self.db.add_mensagem(
                chamado.id, "suporte",
                f"Olá! Você está no suporte técnico. Seu protocolo é {chamado.protocolo}.\n\n"
                "Descreva o seu problema que vou te ajudar.",
            )
        self.transcriber.start()

    def parar_microfone(self) -> None:
        self.transcriber.stop()

    def _cliente_falou(self, texto: str) -> None:
        with self._lock:
            if self.chamado_id is None:
                return
            chamado = self.db.obter_chamado(self.chamado_id)
            if chamado.status in STATUS_FINAIS:    # fala que chegou depois do encerramento
                return
            self.db.add_mensagem(chamado.id, "cliente", texto)
            resposta = self.atendente.responder(chamado, texto)
            self.db.atualizar_chamado(chamado.id, resposta)
            self.db.add_mensagem(chamado.id, "suporte", resposta.texto)
            if resposta.status in STATUS_FINAIS:
                self.transcriber.stop()            # chamado encerrado: para de ouvir

    def visao(self) -> tuple[Chamado | None, list[Mensagem], str]:
        """Tudo que a tela precisa: chamado, mensagens e a linha de status do cabeçalho."""
        if self.chamado_id is None:
            return None, [], "Aguardando atendimento"
        chamado = self.db.obter_chamado(self.chamado_id)
        if chamado.status in STATUS_FINAIS:
            estado = f"encerrado ({chamado.status})"
        else:
            estado = self.transcriber.status
        return chamado, self.db.listar_mensagens(chamado.id), f"{chamado.protocolo} • {estado}"

    def exportar_chamado(self) -> str:
        chamado, mensagens, _ = self.visao()
        if chamado is None:
            return "Nenhum atendimento iniciado."
        titulo = self.atendente.base[chamado.categoria]["titulo"] if chamado.categoria else "não identificada"
        linhas = [
            f"Protocolo: {chamado.protocolo}",
            f"Categoria: {titulo}",
            f"Status: {chamado.status}",
            f"Aberto em: {chamado.criado_em.replace('T', ' ')}",
            "-" * 40,
        ]
        for m in mensagens:
            quem = "Cliente" if m.autor == "cliente" else "Suporte"
            linhas.append(f"[{m.criado_em.replace('T', ' ')}] {quem}: {m.texto}")
        return "\n".join(linhas)

    def salvar_chamado(self) -> Path | None:
        chamado, _, _ = self.visao()
        if chamado is None:
            return None
        PASTA_CHAMADOS.mkdir(exist_ok=True)                # cria a pasta na primeira vez
        caminho = PASTA_CHAMADOS / f"{chamado.protocolo}.txt"
        caminho.write_text(self.exportar_chamado(), encoding="utf-8")
        return caminho


@st.cache_resource
def get_session() -> SupportSession:
    # Um único objeto para o processo: evita vários microfones/threads a cada rerun.
    return SupportSession(Database(DB_PATH), Atendente(ProcessadorPLN(), BASE_CONHECIMENTO))


# ---------------------------------------------------------------------------
# UI: o "celularzinho"
# ---------------------------------------------------------------------------
PHONE_CSS = """
<style>
.phone{width:340px;height:640px;margin:0 auto;border:10px solid #1c1c1e;border-radius:44px;
background:#efeae2;display:flex;flex-direction:column;overflow:hidden;position:relative;
box-shadow:0 20px 50px rgba(0,0,0,.35);font-family:-apple-system,"Segoe UI",Roboto,sans-serif}
.notch{position:absolute;top:0;left:50%;transform:translateX(-50%);width:120px;height:22px;
background:#1c1c1e;border-radius:0 0 16px 16px;z-index:2}
.wa-header{background:#008069;color:#fff;padding:30px 14px 10px;display:flex;align-items:center;gap:10px}
.avatar{width:38px;height:38px;border-radius:50%;background:#25d366;display:flex;
align-items:center;justify-content:center;font-size:18px}
.wa-title{font-weight:600;font-size:15px;color:#fff}
.wa-subtitle{font-size:11px;color:#d9fdd3}
.wa-chat{flex:1;display:flex;flex-direction:column-reverse;gap:6px;padding:12px;overflow-y:auto}
.bubble{max-width:82%;color:#111b21;padding:6px 9px 4px 10px;font-size:14px;line-height:1.35;
word-wrap:break-word;box-shadow:0 1px 1px rgba(0,0,0,.13)}
.bubble.cliente{align-self:flex-end;background:#d9fdd3;border-radius:10px 0 10px 10px}
.bubble.suporte{align-self:flex-start;background:#ffffff;border-radius:0 10px 10px 10px}
.bubble .time{display:block;text-align:right;font-size:10px;color:#667781;margin-top:2px}
.empty{align-self:center;background:#fff3c5;color:#54656f;font-size:12px;padding:6px 10px;
border-radius:8px;text-align:center}
.wa-footer{background:#f0f2f5;padding:8px 12px;display:flex;align-items:center;gap:8px}
.fake-input{flex:1;background:#fff;border-radius:20px;padding:8px 12px;font-size:13px;color:#667781}
.mic{width:36px;height:36px;border-radius:50%;background:#00a884;display:flex;
align-items:center;justify-content:center;font-size:16px}
.mic.live{animation:pulse 1.2s infinite}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(0,168,132,.6)}70%{box-shadow:0 0 0 10px rgba(0,168,132,0)}100%{box-shadow:0 0 0 0 rgba(0,168,132,0)}}
</style>
"""


def build_phone_html(mensagens: list[Mensagem], status_line: str, live: bool) -> str:
    # `column-reverse` no chat mantém o scroll na última mensagem sem JS:
    # por isso o HTML vai da mensagem mais nova para a mais antiga.
    if mensagens:
        bolhas = "".join(
            # Escapa o texto (fala transcrita é conteúdo externo) e só então troca \n por <br>.
            f'<div class="bubble {m.autor}">{html.escape(m.texto).replace(chr(10), "<br>")}'
            f'<span class="time">{m.hora}</span></div>'
            for m in reversed(mensagens)
        )
    else:
        bolhas = '<div class="empty">Clique em "Novo atendimento" para começar 🎧</div>'

    mic_class = "mic live" if live else "mic"
    # Sem indentação nem linhas em branco: o Markdown trataria como bloco de código.
    return (
        '<div class="phone"><div class="notch"></div>'
        '<div class="wa-header"><div class="avatar">🎧</div><div>'
        '<div class="wa-title">Suporte Técnico</div>'
        f'<div class="wa-subtitle">{html.escape(status_line)}</div></div></div>'
        f'<div class="wa-chat">{bolhas}</div>'
        '<div class="wa-footer"><div class="fake-input">Fale pelo microfone...</div>'
        f'<div class="{mic_class}">🎤</div></div></div>'
    )


# Fragmento com run_every: só o celular reexecuta a cada 1s para trazer mensagens novas.
@st.fragment(run_every=1.0)
def render_phone(session: SupportSession) -> None:
    _, mensagens, status_line = session.visao()
    st.markdown(
        build_phone_html(mensagens, status_line, session.transcriber.running),
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="Suporte por voz", page_icon="🎧", layout="centered")
    st.markdown(PHONE_CSS, unsafe_allow_html=True)

    session = get_session()

    col_novo, col_parar = st.columns(2)
    if col_novo.button("📞 Novo atendimento", use_container_width=True):
        session.novo_atendimento()
    if col_parar.button("⏹️ Parar microfone", use_container_width=True):
        session.parar_microfone()

    # Lê o chamado DEPOIS dos cliques, para refletir um atendimento recém-criado.
    chamado, _, _ = session.visao()

    col_salvar, col_baixar = st.columns(2)
    if col_salvar.button("💾 Salvar chamado", disabled=chamado is None, use_container_width=True):
        st.toast(f"Chamado salvo em {session.salvar_chamado()}")

    # data como função: o texto é gerado no CLIQUE, então traz o chamado mais
    # recente mesmo com o celular se atualizando sozinho em segundo plano.
    col_baixar.download_button(
        "⬇️ Baixar chamado",
        data=session.exportar_chamado,
        file_name=f"{chamado.protocolo if chamado else 'chamado'}.txt",
        mime="text/plain",
        on_click="ignore",                      # o clique não dispara rerun da página
        disabled=chamado is None,
        use_container_width=True,
    )

    render_phone(session)


if __name__ == "__main__":
    main()