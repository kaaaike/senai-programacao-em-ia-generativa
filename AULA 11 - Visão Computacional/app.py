"""Agendamento de salão: Streamlit + SQLite + NLTK + Groq (teste local)."""
import hashlib
import hmac
import json
import os
import random
import re
import sqlite3
import uuid
from datetime import date, datetime, timedelta
from functools import lru_cache

import nltk
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer
from nltk.tokenize import RegexpTokenizer
import time

os.environ["TZ"] = "America/Sao_Paulo"  # servidores rodam em UTC; sem isso "hoje" e horários passados saem errados
if hasattr(time, "tzset"):  # no Windows local não existe e não é necessário
    time.tzset()

load_dotenv()  # lê o .env local; no Render as variáveis vêm do painel    

# ───────────────────────── Configuração ─────────────────────────
DB_PATH = "salao.db"
TELEFONE = os.environ.get("SALAO_TELEFONE", "(11) 99999-9999")
ADMIN_EMAIL = "admin@salao.com"
ADMIN_SENHA="admin123"
MODELO_GROQ = "openai/gpt-oss-120b"
ABERTURA, FECHAMENTO, PASSO = 9 * 60, 18 * 60, 30  # expediente em minutos; grade de 30 min
DIAS_ABERTOS = {0, 1, 2, 3, 4, 5}                    # seg–sáb
DIAS_A_FRENTE = 60
ALEATORIO = 0  # id fictício usado para "Profissional aleatório"
DEBUG = os.environ.get("SALAO_DEBUG", "1") == "1"  # mostra a causa de falhas do Groq; use 0 em produção
DIAS_PT = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]
SALAO_DEBUG=0
PYTHON_VERSION="3.12.8"

SCHEMA = """
CREATE TABLE IF NOT EXISTS usuarios(
    id INTEGER PRIMARY KEY, nome TEXT NOT NULL, email TEXT UNIQUE NOT NULL,
    senha TEXT NOT NULL, perfil TEXT NOT NULL DEFAULT 'cliente', telefone TEXT);
CREATE TABLE IF NOT EXISTS funcionarios(
    id INTEGER PRIMARY KEY, nome TEXT NOT NULL, ativo INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS servicos(
    id INTEGER PRIMARY KEY, nome TEXT NOT NULL,
    duracao_min INTEGER NOT NULL DEFAULT 30, ativo INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS funcionario_servico(
    funcionario_id INTEGER, servico_id INTEGER, PRIMARY KEY(funcionario_id, servico_id));
CREATE TABLE IF NOT EXISTS agendamentos(
    id INTEGER PRIMARY KEY, cliente_id INTEGER NOT NULL, funcionario_id INTEGER NOT NULL,
    servico_id INTEGER NOT NULL, data TEXT NOT NULL, inicio_min INTEGER NOT NULL,
    fim_min INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'confirmado', criado_em TEXT NOT NULL,
    motivo_cancelamento TEXT, cancelado_em TEXT);
"""


# ───────────────────────── Utilitários ─────────────────────────
def hhmm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


def para_min(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def br(iso):
    return date.fromisoformat(iso).strftime("%d/%m/%Y")


def apenas_digitos(s):
    return re.sub(r"\D", "", s or "")


def hash_senha(senha, salt=None):
    """PBKDF2 com salt: nunca guardamos senha em texto puro."""
    salt = salt or os.urandom(16).hex()
    h = hashlib.pbkdf2_hmac("sha256", senha.encode(), bytes.fromhex(salt), 200_000).hex()
    return f"{salt}${h}"


def confere_senha(senha, guardado):
    salt = guardado.split("$")[0]
    return hmac.compare_digest(hash_senha(senha, salt), guardado)


# ───────────────────────── Banco de dados ─────────────────────────
def conectar():
    # autocommit: a transação explícita só existe em agendar(), onde a corrida importa
    con = sqlite3.connect(DB_PATH, isolation_level=None)
    con.row_factory = sqlite3.Row
    return con


def q(sql, p=()):
    con = conectar()
    try:
        return con.execute(sql, p).fetchall()
    finally:
        con.close()


def run(sql, p=()):
    con = conectar()
    try:
        return con.execute(sql, p).lastrowid
    finally:
        con.close()


@st.cache_resource
def iniciar_banco():
    con = conectar()
    con.executescript(SCHEMA)
    con.close()
    for tabela, col in (("usuarios", "telefone"), ("agendamentos", "motivo_cancelamento"),
                        ("agendamentos", "cancelado_em")):  # migra bancos criados antes
        if col not in {r["name"] for r in q(f"PRAGMA table_info({tabela})")}:
            run(f"ALTER TABLE {tabela} ADD COLUMN {col} TEXT")
    if not q("SELECT 1 FROM usuarios WHERE perfil='admin'"):
        run("INSERT INTO usuarios(nome,email,senha,perfil) VALUES('Administrador',?,?,'admin')",
            (ADMIN_EMAIL, hash_senha(ADMIN_SENHA)))
    if not q("SELECT 1 FROM servicos"):  # serviços iniciais da empresa (30 min cada)
        for nome in ("Corte de cabelo", "Unhas", "Sobrancelha", "Micro em sobrancelhas"):
            run("INSERT INTO servicos(nome, duracao_min) VALUES(?, 30)", (nome,))
    return True


def profissionais_do_servico(serv_id):
    return q("""SELECT f.* FROM funcionarios f JOIN funcionario_servico fs ON fs.funcionario_id=f.id
                WHERE fs.servico_id=? AND f.ativo=1 ORDER BY f.nome""", (serv_id,))


def servicos_do_profissional(func_id):
    return q("""SELECT s.* FROM servicos s JOIN funcionario_servico fs ON fs.servico_id=s.id
                WHERE fs.funcionario_id=? AND s.ativo=1 ORDER BY s.nome""", (func_id,))


# ───────────────────────── Regras da agenda ─────────────────────────
def proximos_dias(n):
    hoje = date.today()
    return [(hoje + timedelta(i)).isoformat() for i in range(n)
            if (hoje + timedelta(i)).weekday() in DIAS_ABERTOS]


def lacunas(func_id, dia):
    """Intervalos livres do profissional no dia. Daqui sai a regra 'o serviço cabe?'."""
    d = date.fromisoformat(dia)
    if d.weekday() not in DIAS_ABERTOS:
        return []
    cursor = ABERTURA
    if d == date.today():  # não oferece horários que já passaram
        agora = datetime.now()
        cursor = max(cursor, (agora.hour * 60 + agora.minute) // PASSO * PASSO + PASSO)
    livres = []
    for o in q("""SELECT inicio_min, fim_min FROM agendamentos
                  WHERE funcionario_id=? AND data=? AND status='confirmado'
                  ORDER BY inicio_min""", (func_id, dia)):
        if o["inicio_min"] > cursor:
            livres.append((cursor, o["inicio_min"]))
        cursor = max(cursor, o["fim_min"])
    if cursor < FECHAMENTO:
        livres.append((cursor, FECHAMENTO))
    return livres


def horarios_livres(func_id, dia, duracao):
    """Inícios possíveis: o serviço inteiro precisa caber dentro de uma lacuna."""
    return [t for ini, fim in lacunas(func_id, dia) for t in range(ini, fim - duracao + 1, PASSO)]


def consultar(serv, profs, datas, horario):
    """Cruza o pedido com a agenda e classifica o caso:
    ok | ocupado (data tem vaga, horário não) | nao_cabe (lacunas menores que o serviço) | sem_horario."""
    dur = serv["duracao_min"]

    def livres(dias):
        achados = ((d, p, t) for d in dias for p in profs for t in horarios_livres(p["id"], d, dur))
        return sorted(achados, key=lambda x: (x[0], x[1]["nome"], x[2]))

    na_data = livres(datas)
    exatos = [x for x in na_data if horario is None or x[2] == horario]
    if exatos:
        return "ok", exatos
    if na_data:
        return "ocupado", na_data
    # sem vaga nas datas pedidas: busca alternativas e separa "lacuna pequena" de "agenda cheia"
    alternativas = livres(proximos_dias(14))
    agora = datetime.now()
    if set(datas) == {date.today().isoformat()} and agora.hour * 60 + agora.minute >= FECHAMENTO:
        return "encerrado", alternativas  # hoje já passou do expediente
    cabe_algo = any(lacunas(p["id"], d) for d in datas for p in profs)
    return ("nao_cabe" if cabe_algo else "sem_horario"), alternativas


def agendar(cliente_id, func_id, serv_id, dia, inicio):
    """Reserva com checagem de conflito dentro de uma transação (evita duplo agendamento)."""
    agora = datetime.now()
    if dia == date.today().isoformat() and inicio <= agora.hour * 60 + agora.minute:
        return None  # horário que já passou
    dur = q("SELECT duracao_min FROM servicos WHERE id=?", (serv_id,))[0]["duracao_min"]
    con = conectar()
    try:
        con.execute("BEGIN IMMEDIATE")  # trava escrita até o COMMIT
        conflito = con.execute(
            """SELECT 1 FROM agendamentos WHERE funcionario_id=? AND data=? AND status='confirmado'
               AND inicio_min < ? AND fim_min > ?""", (func_id, dia, inicio + dur, inicio)).fetchone()
        if conflito:
            con.execute("ROLLBACK")
            return None
        cur = con.execute(
            """INSERT INTO agendamentos(cliente_id, funcionario_id, servico_id, data, inicio_min, fim_min, criado_em)
               VALUES(?,?,?,?,?,?,?)""",
            (cliente_id, func_id, serv_id, dia, inicio, inicio + dur, datetime.now().isoformat()))
        con.execute("COMMIT")
        return cur.lastrowid
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    finally:
        con.close()


def agendar_aleatorio(cliente_id, serv_id, dia, inicio):
    """Sorteia entre os profissionais do serviço que estão livres nesse horário."""
    dur = q("SELECT duracao_min FROM servicos WHERE id=?", (serv_id,))[0]["duracao_min"]
    candidatos = [p for p in profissionais_do_servico(serv_id) if inicio in horarios_livres(p["id"], dia, dur)]
    random.shuffle(candidatos)
    for p in candidatos:  # se alguém ocupar o horário no meio do caminho, tenta o próximo
        ag = agendar(cliente_id, p["id"], serv_id, dia, inicio)
        if ag:
            return ag
    return None


def cancelar(ag_id, motivo, cliente_id=None):
    """Cancela guardando o motivo. A vaga reabre sozinha: a agenda só conta status 'confirmado'."""
    run("""UPDATE agendamentos SET status='cancelado', motivo_cancelamento=?, cancelado_em=?
           WHERE id=? AND status='confirmado' AND (? IS NULL OR cliente_id=?)""",
        (motivo, datetime.now().isoformat(), ag_id, cliente_id, cliente_id))


def cliente_id_para(user):
    """Conta: usa o id logado. Convidado: cria um registro leve com nome e telefone informados."""
    if user["perfil"] != "convidado":
        return user["id"]
    nome = st.session_state.get("g_nome", "").strip()
    tel = apenas_digitos(st.session_state.get("g_tel"))
    if not nome or len(tel) < 10:
        st.warning("Informe seu nome e telefone com DDD no menu lateral para agendar.")
        return None
    return run("INSERT INTO usuarios(nome,email,senha,perfil,telefone) VALUES(?,?,?,'convidado',?)",
               (nome, f"convidado-{uuid.uuid4().hex}@local", "!", tel))  # senha inválida: não faz login


def detalhes(ag_id):
    return q("""SELECT a.*, f.nome AS profissional, s.nome AS servico, s.duracao_min, u.nome AS cliente,
                u.perfil AS perfil_cliente
                FROM agendamentos a JOIN funcionarios f ON f.id=a.funcionario_id
                JOIN servicos s ON s.id=a.servico_id JOIN usuarios u ON u.id=a.cliente_id
                WHERE a.id=?""", (ag_id,))[0]


def texto_detalhes(a):
    d = date.fromisoformat(a["data"])
    aviso = ("\n\nGuarde o número do agendamento: com ele e seu telefone você consulta ou cancela "
             "em *Consultar/cancelar*.") if a["perfil_cliente"] == "convidado" else ""
    return (f"**Agendamento confirmado (nº {a['id']})**\n\n"
            f"- Cliente: {a['cliente']}\n- Profissional: {a['profissional']}\n"
            f"- Serviço: {a['servico']} ({a['duracao_min']} min)\n"
            f"- Data: {DIAS_PT[d.weekday()]}, {br(a['data'])}\n"
            f"- Horário: {hhmm(a['inicio_min'])} às {hhmm(a['fim_min'])}" + aviso)


# ───────────────────────── Mensagens (soluções por tipo de caso) ─────────────────────────
def resumo(opcoes, limite=8, anonimo=False, max_horas=8):
    """Agrupa horários por dia/profissional; no modo aleatório não revela o profissional."""
    grupos = {}
    for d, p, t in opcoes:
        grupos.setdefault((d, "" if anonimo else p["nome"]), set()).add(t)
    linhas = []
    for (d, nome), horas in list(grupos.items())[:limite]:
        dt = date.fromisoformat(d)
        quem = f" — {nome}" if nome else ""
        horas = sorted(horas)
        resto = f" (+{len(horas) - max_horas})" if len(horas) > max_horas else ""
        linhas.append(f"- {DIAS_PT[dt.weekday()][:3]} {dt:%d/%m}{quem}: "
                      f"{', '.join(hhmm(h) for h in horas[:max_horas])}{resto}")
    return "\n".join(linhas)


def montar_mensagem(status, serv, opcoes, anonimo=False):
    """Resposta determinística (fonte da verdade). Sem alternativa → telefone da empresa."""
    base = {
        "ok": f"Tenho estes horários para {serv['nome']} ({serv['duracao_min']} min):",
        "ocupado": f"Esse horário não está livre nessa(s) data(s), mas para {serv['nome']} tenho:",
        "nao_cabe": f"{serv['nome']} leva {serv['duracao_min']} min e as lacunas livres nas datas pedidas são menores que isso.",
        "sem_horario": "Não há horários livres nas datas pedidas.",
        "encerrado": "O expediente de hoje já encerrou.",
    }[status]
    if not opcoes:
        return f"{base}\nPara resolver por telefone, ligue para {TELEFONE}."
    alternativa = status in ("nao_cabe", "sem_horario", "encerrado")
    extra = "\nAs próximas opções disponíveis são:" if alternativa else ""
    lista = resumo(opcoes, 3, anonimo, 6) if alternativa else resumo(opcoes, anonimo=anonimo)
    return f"{base}{extra}\n{lista}"


# ───────────────────────── PLN (NLTK) ─────────────────────────
INTENCOES = {  # palavras-chave por intenção; comparadas por radical (stem)
    "ligar": "telefone ligar ligação contato atendente whatsapp humano",
    "saudacao": "oi olá bom dia boa tarde boa noite",
    "duracao": "demora demorado duração tempo cabe lacuna longo",
    "ocupado": "ocupado ocupada reservado marcado indisponível",
    "sem_horario": "lotado lotada cheia vaga esgotado",
}


@st.cache_resource
def carregar_nlp():
    for pacote in ("stopwords", "rslp"):
        nltk.download(pacote, quiet=True)
    # mantém negações/intensificadores, que carregam significado nas reclamações
    stop = set(stopwords.words("portuguese")) - {"não", "sem", "nem", "já", "muito", "mais"}
    return stop, RSLPStemmer(), RegexpTokenizer(r"\w+")


@lru_cache(maxsize=512)
def radicais(texto):
    stop, stem, tok = carregar_nlp()
    return frozenset(stem.stem(t) for t in tok.tokenize(texto.lower()) if t not in stop)


def intencao_nltk(texto):
    rad = radicais(texto)
    placar = {k: len(rad & radicais(frase)) for k, frase in INTENCOES.items()}
    melhor = max(placar, key=placar.get)
    return melhor if placar[melhor] else "agendar"


# ───────────────────────── Groq ─────────────────────────
@st.cache_resource
def cliente_groq():
    chave = os.environ.get("GROQ_API_KEY")  # nunca no código: variável de ambiente
    return Groq(api_key=chave) if chave else None


def perguntar_groq(sistema, usuario, json_mode=False):
    cli = cliente_groq()
    if cli is None:
        raise RuntimeError("GROQ_API_KEY não definida")
    extra = {"response_format": {"type": "json_object"}} if json_mode else {}
    r = cli.chat.completions.create(
        model=MODELO_GROQ, temperature=0.2, **extra,
        messages=[{"role": "system", "content": sistema}, {"role": "user", "content": usuario}])
    return r.choices[0].message.content or ""


def extrair_pedido(texto, servicos, funcs):
    """LLM só entende o texto (serviço, datas, horário). Quem decide a disponibilidade é o banco."""
    hoje = date.today()
    sistema = (
        f"Extraia o pedido de agendamento da mensagem. Hoje é {hoje.isoformat()} ({DIAS_PT[hoje.weekday()]}). "
        f"Serviços: {[s['nome'] for s in servicos]}. Profissionais: {[f['nome'] for f in funcs]}. "
        'Responda SOMENTE um JSON: {"servico": nome exato da lista ou null, "profissional": nome exato da lista '
        'ou null, "datas": [datas YYYY-MM-DD citadas, resolvendo "amanhã", "sexta" etc.], '
        '"horario": "HH:MM" em 24h ou null, "aleatorio": true se o cliente aceita qualquer profissional, senão false}.')
    achado = re.search(r"\{.*\}", perguntar_groq(sistema, texto, json_mode=True), re.S)
    try:
        return json.loads(achado.group()) if achado else {}
    except json.JSONDecodeError:
        return {}


def reescrever(texto, base, dica):
    """LLM só redige; os fatos vêm da mensagem base (consultada no banco)."""
    sistema = ("Você é a atendente virtual de um salão (cabelo, unhas, sobrancelha e micro em sobrancelhas). "
               "Reescreva a MENSAGEM_BASE em português, cordial, em no máximo 6 linhas. Use SOMENTE datas, "
               "horários e profissionais que estão na MENSAGEM_BASE; nunca invente. Mantenha o telefone se aparecer.")
    return perguntar_groq(sistema, f"Cliente disse: {texto}\nIntenção detectada: {dica}\n\nMENSAGEM_BASE:\n{base}")


def datas_validas(lista):
    ok = set()
    for s in lista if isinstance(lista, list) else []:
        try:
            d = date.fromisoformat(str(s))
        except ValueError:
            continue
        if date.today() <= d <= date.today() + timedelta(DIAS_A_FRENTE):
            ok.add(d.isoformat())
    return sorted(ok)


def achar(nome, lista):
    nome = (nome or "").casefold().strip()
    if not nome:
        return None
    exato = next((x for x in lista if x["nome"].casefold() == nome), None)
    return exato or next((x for x in lista if nome in x["nome"].casefold() or x["nome"].casefold() in nome), None)


def responder(texto):
    """Chat: NLTK (intenção) → Groq (extrai pedido) → SQLite (verdade) → Groq (redige)."""
    intencao = intencao_nltk(texto)
    if intencao == "ligar":
        return f"Claro! Nosso telefone é {TELEFONE}.", []
    if intencao == "saudacao" and len(texto.split()) <= 3:
        return "Olá! Diga o serviço, os dias e o horário que prefere e eu confiro a agenda.", []

    servicos = q("SELECT * FROM servicos WHERE ativo=1 ORDER BY nome")
    funcs = q("SELECT * FROM funcionarios WHERE ativo=1 ORDER BY nome")
    try:
        novo = extrair_pedido(texto, servicos, funcs)
    except Exception as e:
        print(f"[Groq] {type(e).__name__}: {e}")  # também aparece no terminal do Streamlit
        causa = f"\n\n`{type(e).__name__}: {str(e)[:200]}`" if DEBUG else ""
        return f"Meu assistente está indisponível agora. Use o menu Agendar ou ligue para {TELEFONE}.{causa}", []

    ped = st.session_state.pedido  # acumula o pedido entre mensagens ("corte" ... "sexta às 10h")
    if novo.get("aleatorio"):  # "tanto faz o profissional" substitui a escolha anterior
        ped["aleatorio"] = True
        ped.pop("profissional", None)
    for k in ("servico", "profissional", "horario"):
        if novo.get(k):
            ped[k] = novo[k]
            if k == "profissional":
                ped["aleatorio"] = False
    if datas_validas(novo.get("datas")):
        ped["datas"] = datas_validas(novo["datas"])

    escolhido = achar(ped.get("profissional"), funcs)
    serv = achar(ped.get("servico"), servicos)
    if not serv:  # oferece só o que faz sentido: serviços do profissional citado, ou os que alguém realiza
        if escolhido:
            oferta = servicos_do_profissional(escolhido["id"])
            if not oferta:
                return f"{escolhido['nome']} ainda não tem serviços cadastrados. Ligue para {TELEFONE}.", []
            return f"Com {escolhido['nome']} temos: {', '.join(s['nome'] for s in oferta)}. Qual você quer?", []
        oferta = [s for s in servicos if profissionais_do_servico(s["id"])]
        return f"Qual serviço você quer? Temos: {', '.join(s['nome'] for s in oferta)}.", []
    profs = profissionais_do_servico(serv["id"])
    if not profs:
        return f"No momento nenhum profissional atende {serv['nome']}. Ligue para {TELEFONE}.", []
    if escolhido:
        if escolhido["id"] not in {p["id"] for p in profs}:
            return f"{escolhido['nome']} não realiza {serv['nome']}. Quem realiza: {', '.join(p['nome'] for p in profs)}.", []
        profs = [escolhido]
    aleatorio = bool(ped.get("aleatorio")) and not escolhido

    datas = ped.get("datas") or proximos_dias(7)
    horario = para_min(ped["horario"]) if re.fullmatch(r"\d{1,2}:\d{2}", ped.get("horario") or "") else None
    status, opcoes = consultar(serv, profs, datas, horario)

    base = montar_mensagem(status, serv, opcoes, aleatorio)
    if opcoes:
        base += "\nToque em um horário abaixo para agendar."
    try:
        dica = intencao if intencao in ("ocupado", "sem_horario", "duracao") else "agendar"
        final = reescrever(texto, base, dica)
    except Exception as e:
        print(f"[Groq/redação] {type(e).__name__}: {e}")
        final = base  # sem Groq, a resposta determinística continua correta
    if aleatorio:  # um botão por data/horário; o profissional só é sorteado no clique
        unicos = sorted({(d, t) for d, _, t in opcoes})[:6]
        botoes = [(d, ALEATORIO, "profissional aleatório", serv["id"], t) for d, t in unicos]
    else:
        botoes = [(d, p["id"], p["nome"], serv["id"], t) for d, p, t in opcoes[:6]]
    return final, botoes


# ───────────────────────── Telas ─────────────────────────
def tela_login():
    st.title("💇 Agendamento do Salão")
    entrar, criar, sem_conta = st.tabs(["Entrar", "Criar conta de cliente", "Continuar sem conta"])
    with entrar:
        with st.form("login"):
            email = st.text_input("E-mail")
            senha = st.text_input("Senha", type="password")
            if st.form_submit_button("Entrar"):
                u = q("SELECT * FROM usuarios WHERE email=? AND perfil!='convidado'", (email.strip().lower(),))
                if u and confere_senha(senha, u[0]["senha"]):
                    st.session_state.user = {k: u[0][k] for k in ("id", "nome", "email", "perfil")}
                    st.rerun()
                st.error("E-mail ou senha inválidos.")
        if "ADMIN_SENHA" not in os.environ:
            st.caption(f"Teste local — admin: {ADMIN_EMAIL} / {ADMIN_SENHA}")
    with criar:
        with st.form("cadastro"):
            nome = st.text_input("Nome")
            email = st.text_input("E-mail", key="cad_email")
            senha = st.text_input("Senha (mín. 6 caracteres)", type="password", key="cad_senha")
            tel = st.text_input("Telefone com DDD (opcional)")
            if st.form_submit_button("Criar conta"):
                if not (nome.strip() and "@" in email and len(senha) >= 6):
                    st.warning("Preencha nome, e-mail válido e senha com 6+ caracteres.")
                else:
                    try:
                        run("INSERT INTO usuarios(nome,email,senha,telefone) VALUES(?,?,?,?)",
                            (nome.strip(), email.strip().lower(), hash_senha(senha), apenas_digitos(tel) or None))
                        st.success("Conta criada! Vá para a aba Entrar.")
                    except sqlite3.IntegrityError:
                        st.error("Esse e-mail já está cadastrado.")
    with sem_conta:
        st.write("Agende só com nome e telefone, sem senha. Sem conta não há histórico: "
                 "guarde o número do agendamento para consultar ou cancelar depois.")
        if st.button("Continuar sem conta"):
            st.session_state.user = {"id": None, "nome": "Convidado", "email": "", "perfil": "convidado"}
            st.rerun()


def lista_agendamentos(linhas, restringir=False, prefixo="a"):
    """Lista com cancelamento. Motivo obrigatório; `restringir` limita ao dono do agendamento."""
    if not linhas:
        st.info("Nenhum agendamento.")
    hoje = date.today().isoformat()
    for a in linhas:
        c1, c2 = st.columns([5, 1])
        tel = f" · 📞 {a['telefone']}" if a["telefone"] else ""
        marca = " · ❌ cancelado" if a["status"] == "cancelado" else ""
        c1.write(f"**nº {a['id']} · {br(a['data'])} {hhmm(a['inicio_min'])}–{hhmm(a['fim_min'])}** · "
                 f"{a['profissional']} · {a['servico']} · {a['cliente']}{tel}{marca}")
        if a["motivo_cancelamento"]:
            c1.caption(f"Motivo do cancelamento: {a['motivo_cancelamento']}")
        if a["status"] == "confirmado" and a["data"] >= hoje:
            with c2.popover("Cancelar"):
                motivo = st.text_area("Motivo do cancelamento (obrigatório)", key=f"mt{prefixo}{a['id']}")
                if st.button("Confirmar cancelamento", key=f"ok{prefixo}{a['id']}"):
                    if len(motivo.strip()) < 5:
                        st.warning("Informe o motivo (mínimo 5 caracteres).")
                    else:
                        cancelar(a["id"], motivo.strip(), a["cliente_id"] if restringir else None)
                        st.rerun()


SQL_AGENDA = """SELECT a.id, a.cliente_id, a.data, a.inicio_min, a.fim_min, a.status, a.motivo_cancelamento,
                f.nome AS profissional, s.nome AS servico, u.nome AS cliente, u.telefone
                FROM agendamentos a JOIN funcionarios f ON f.id=a.funcionario_id
                JOIN servicos s ON s.id=a.servico_id JOIN usuarios u ON u.id=a.cliente_id
                WHERE """


def painel_admin():
    st.header("Painel do administrador")
    t_func, t_serv, t_vinc, t_agenda = st.tabs(["Profissionais", "Serviços", "Quem faz o quê", "Agenda"])

    with t_func:
        with st.form("novo_func", clear_on_submit=True):
            nome = st.text_input("Nome do profissional")
            if st.form_submit_button("Cadastrar") and nome.strip():
                run("INSERT INTO funcionarios(nome) VALUES(?)", (nome.strip(),))
                st.rerun()
        for f in q("SELECT * FROM funcionarios WHERE ativo=1 ORDER BY nome"):
            c1, c2 = st.columns([4, 1])
            c1.write(f["nome"])
            if c2.button("Desativar", key=f"df{f['id']}"):  # desativa em vez de apagar: preserva histórico
                run("UPDATE funcionarios SET ativo=0 WHERE id=?", (f["id"],))
                st.rerun()

    with t_serv:
        with st.form("novo_serv", clear_on_submit=True):
            nome = st.text_input("Nome do serviço")
            dur = st.number_input("Duração (minutos)", min_value=30, max_value=480, step=30, value=30)
            if st.form_submit_button("Cadastrar") and nome.strip():
                run("INSERT INTO servicos(nome, duracao_min) VALUES(?,?)", (nome.strip(), int(dur)))
                st.rerun()
        for s in q("SELECT * FROM servicos WHERE ativo=1 ORDER BY nome"):
            c1, c2 = st.columns([4, 1])
            c1.write(f"{s['nome']} — {s['duracao_min']} min")
            if c2.button("Desativar", key=f"ds{s['id']}"):
                run("UPDATE servicos SET ativo=0 WHERE id=?", (s["id"],))
                st.rerun()

    with t_vinc:
        funcs = {f["id"]: f["nome"] for f in q("SELECT * FROM funcionarios WHERE ativo=1 ORDER BY nome")}
        servs = {s["id"]: s["nome"] for s in q("SELECT * FROM servicos WHERE ativo=1 ORDER BY nome")}
        if not funcs or not servs:
            st.info("Cadastre profissionais e serviços primeiro.")
        else:
            fid = st.selectbox("Profissional", list(funcs), format_func=funcs.get)
            atuais = [s["id"] for s in servicos_do_profissional(fid)]
            sel = st.multiselect("Serviços que realiza", list(servs), default=atuais,
                                 format_func=servs.get, key=f"vinc{fid}")
            if st.button("Salvar"):
                run("DELETE FROM funcionario_servico WHERE funcionario_id=?", (fid,))
                for sid in sel:
                    run("INSERT INTO funcionario_servico VALUES(?,?)", (fid, sid))
                st.success("Salvo.")

    with t_agenda:
        dia = st.date_input("Dia", value=date.today(), key="ag_dia")
        lista_agendamentos(q(SQL_AGENDA + "a.data=? ORDER BY f.nome, a.inicio_min", (dia.isoformat(),)), prefixo="adm")


def aba_formulario(user):
    funcs = {f["id"]: f["nome"] for f in q("SELECT * FROM funcionarios WHERE ativo=1 ORDER BY nome")}
    if not funcs:
        st.info("Ainda não há profissionais cadastrados.")
        return
    # ordem: profissional (ou sorteio) → serviço → data → horário
    fid = st.selectbox("Profissional", [ALEATORIO] + list(funcs),
                       format_func=lambda i: "🎲 Profissional aleatório" if i == ALEATORIO else funcs[i])
    if fid == ALEATORIO:
        servs = {s["id"]: s for s in q("""SELECT DISTINCT s.* FROM servicos s
                 JOIN funcionario_servico fs ON fs.servico_id=s.id JOIN funcionarios f ON f.id=fs.funcionario_id
                 WHERE s.ativo=1 AND f.ativo=1 ORDER BY s.nome""")}
    else:
        servs = {s["id"]: s for s in servicos_do_profissional(fid)}
    if not servs:
        st.warning(f"Não há serviços disponíveis para essa escolha. Ligue para {TELEFONE}.")
        return
    sid = st.selectbox("Serviço", list(servs), key=f"srv{fid}",
                       format_func=lambda i: f"{servs[i]['nome']} ({servs[i]['duracao_min']} min)")
    serv = servs[sid]
    profs = profissionais_do_servico(sid) if fid == ALEATORIO else q("SELECT * FROM funcionarios WHERE id=?", (fid,))
    hoje = date.today()
    dia = st.date_input("Data", value=hoje, min_value=hoje, max_value=hoje + timedelta(DIAS_A_FRENTE)).isoformat()
    # no modo aleatório, a lista é a união dos horários de quem realiza o serviço
    livres = sorted({t for p in profs for t in horarios_livres(p["id"], dia, serv["duracao_min"])})
    if not livres:  # mostra o motivo (agenda cheia, lacuna pequena...) e as alternativas
        status, opcoes = consultar(serv, profs, [dia], None)
        st.info(montar_mensagem(status, serv, opcoes, anonimo=fid == ALEATORIO))
        return
    hora = st.selectbox("Horário", livres, format_func=hhmm)
    if st.button("Confirmar agendamento", type="primary"):
        cid = cliente_id_para(user)
        if cid:
            ag = agendar_aleatorio(cid, sid, dia, hora) if fid == ALEATORIO else agendar(cid, fid, sid, dia, hora)
            if ag:
                st.success(texto_detalhes(detalhes(ag)))
            else:
                st.error("Esse horário acabou de ser ocupado. Escolha outro.")


def aba_chat(user):
    st.session_state.setdefault("chat", [{"role": "assistant", "content":
        "Olá! Diga o serviço, os dias e o horário que prefere e eu confiro a agenda. "
        "Ex.: *quero sobrancelha sexta ou sábado às 10h*."}])
    st.session_state.setdefault("pedido", {})
    st.session_state.setdefault("opcoes_chat", [])

    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    for i, (d, fid, fnome, sid, t) in enumerate(st.session_state.opcoes_chat):
        if st.button(f"📅 {date.fromisoformat(d):%d/%m} às {hhmm(t)} · {fnome}", key=f"opc{i}"):
            cid = cliente_id_para(user)
            if cid:
                ag = agendar_aleatorio(cid, sid, d, t) if fid == ALEATORIO else agendar(cid, fid, sid, d, t)
                msg = ("✅ " + texto_detalhes(detalhes(ag))) if ag else \
                    "Esse horário acabou de ser ocupado. Me diga outro dia ou horário que eu confiro de novo."
                st.session_state.chat.append({"role": "assistant", "content": msg})
                st.session_state.opcoes_chat, st.session_state.pedido = [], {}
                st.rerun()

    if texto := st.chat_input("Escreva sua mensagem"):
        st.session_state.chat.append({"role": "user", "content": texto})
        with st.spinner("Consultando a agenda..."):
            resposta, botoes = responder(texto)
        st.session_state.chat.append({"role": "assistant", "content": resposta})
        st.session_state.opcoes_chat = botoes
        st.rerun()

    if st.sidebar.button("Nova conversa"):
        for k in ("chat", "pedido", "opcoes_chat"):
            st.session_state.pop(k, None)
        st.rerun()


def aba_meus(user):
    linhas = q(SQL_AGENDA + "a.cliente_id=? ORDER BY a.data DESC, a.inicio_min DESC", (user["id"],))
    hoje = date.today().isoformat()
    proximos = [a for a in linhas if a["status"] == "confirmado" and a["data"] >= hoje]
    ids = {a["id"] for a in proximos}
    st.subheader("Próximos")
    lista_agendamentos(proximos[::-1], restringir=True, prefixo="mp")
    st.subheader("Histórico")
    lista_agendamentos([a for a in linhas if a["id"] not in ids], restringir=True, prefixo="mh")


def aba_consulta(user):
    """Convidado: número do agendamento + telefone funcionam como 'senha'."""
    num = st.number_input("Número do agendamento", min_value=1, step=1)
    tel = st.text_input("Telefone usado no agendamento")
    if st.button("Buscar"):
        st.session_state.busca = (int(num), apenas_digitos(tel))
    if busca := st.session_state.get("busca"):  # guardado para o cancelamento sobreviver ao rerun
        linhas = q(SQL_AGENDA + "a.id=? AND u.telefone=? AND u.perfil='convidado'", busca)
        if linhas:
            lista_agendamentos(linhas, restringir=True, prefixo="cv")
        else:
            st.error("Não encontramos um agendamento com esses dados.")


def painel_cliente(user):
    convidado = user["perfil"] == "convidado"
    paginas = {"Agendar": aba_formulario, "Assistente": aba_chat}
    paginas["Consultar/cancelar" if convidado else "Meus agendamentos"] = aba_consulta if convidado else aba_meus
    pagina = st.sidebar.radio("Menu", list(paginas))
    st.header(pagina)
    paginas[pagina](user)


def main():
    st.set_page_config(page_title="Agendamento do Salão", page_icon="💇")
    iniciar_banco()
    user = st.session_state.get("user")
    if not user:
        return tela_login()
    with st.sidebar:
        st.write(f"👤 {user['nome']} ({user['perfil']})")
        if user["perfil"] == "convidado":  # dados mínimos para agendar sem conta
            st.text_input("Seu nome", key="g_nome")
            st.text_input("Telefone com DDD", key="g_tel")
        if st.button("Sair"):
            st.session_state.clear()
            st.rerun()
    if user["perfil"] == "admin":
        painel_admin()
    else:
        painel_cliente(user)

if __name__ == "__main__":
    main()