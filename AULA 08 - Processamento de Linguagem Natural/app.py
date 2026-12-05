"""
Análise de sentimentos por palavras-chave (PT-BR e EN).

Fluxo: formulário -> classificador -> grava no SQLite -> redireciona para a
página inicial, que mostra o resultado e o histórico.

Rodar:  python app.py   e abrir http://127.0.0.1:5000
"""
import re
import sqlite3
import unicodedata
from datetime import datetime
from pathlib import Path

from flask import Flask, g, redirect, render_template, request, url_for

# O banco fica ao lado do app.py, independente de onde o comando for executado.
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "sentimentos.db"

MAX_CHARS = 1000        # limite do comentário, evita lixo e textos gigantes
HISTORICO_LIMITE = 50   # quantas linhas recentes exibir na tela

app = Flask(__name__)


# --------------------------------------------------------------------------
# 1) Classificador
# --------------------------------------------------------------------------
def normalizar(texto: str) -> str:
    """Minúsculas + remoção de acentos.

    Por quê: "péssimo", "Pessimo" e "PÉSSIMO" precisam cair na mesma chave.
    Sem isso o léxico teria que listar cada variação de acento/caixa.
    """
    sem_acento = unicodedata.normalize("NFKD", texto)
    sem_acento = "".join(c for c in sem_acento if not unicodedata.combining(c))
    return sem_acento.lower()


def tokenizar(texto: str) -> list[str]:
    """Quebra em palavras. \\w+ já ignora pontuação e emojis."""
    return re.findall(r"\w+", normalizar(texto))


def _lexico(palavras: str) -> frozenset[str]:
    """Normaliza o léxico na carga, assim posso escrevê-lo com acentos."""
    return frozenset(normalizar(p) for p in palavras.split())


# Léxicos separados por polaridade. Para ampliar, basta acrescentar palavras.
POSITIVAS = _lexico("""
    bom boa otimo otima excelente ideal perfeito perfeita maravilhoso maravilhosa
    incrivel fantastico fantastica adorei amei gostei adoro amo gosto recomendo
    satisfeito satisfeita feliz rapido rapida eficiente atencioso atenciosa
    educado educada top legal bacana show melhor sensacional impecavel
    good great excellent amazing awesome fantastic wonderful perfect love loved
    like liked happy satisfied recommend recommended best nice fast helpful
    easy friendly nice
""")

NEGATIVAS = _lexico("""
    ruim pessimo pessima horrivel terrivel infelizmente odiei odeio detestei decepcionado
    decepcionada decepcionante insatisfeito insatisfeita lento lenta demora
    demorou demorado atraso atrasou atrasado problema defeito defeituoso
    quebrado quebrou caro pior lixo droga fraude golpe enganado grosseiro
    grosseira mal impactado erroneas transtornos
    bad terrible awful horrible hate hated worst poor slow broken disappointed
    disappointing useless expensive problem defective scam rude late refund
""")

# Invariante: uma palavra nos dois léxicos geraria empate silencioso.
# Falhar na inicialização é melhor do que classificar errado em produção.
assert not (POSITIVAS & NEGATIVAS), f"Palavras duplicadas: {POSITIVAS & NEGATIVAS}"


def analisar(texto: str) -> dict:
    """Conta ocorrências de cada polaridade e decide o rótulo.

    Regra de negócio:
      - mais positivas que negativas -> Positivo
      - mais negativas que positivas -> Negativo
      - sem palavras-chave ou empate  -> Neutro
    Negação é ignorada de propósito ("não gostei" conta como positivo).
    """
    tokens = tokenizar(texto)
    positivas = [t for t in tokens if t in POSITIVAS]
    negativas = [t for t in tokens if t in NEGATIVAS]

    if len(positivas) > len(negativas):
        rotulo = "Positivo"
    elif len(negativas) > len(positivas):
        rotulo = "Negativo"
    else:
        rotulo = "Neutro"

    return {"rotulo": rotulo, "positivas": positivas, "negativas": negativas}


# --------------------------------------------------------------------------
# 2) Persistência (sqlite3 puro, uma tabela com 4 colunas)
# --------------------------------------------------------------------------
def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS comentarios (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                input     TEXT NOT NULL,
                output    TEXT NOT NULL
            )
            """
        )


def get_db() -> sqlite3.Connection:
    """Uma conexão por requisição (o sqlite3 não gosta de conexão entre threads)."""
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def fechar_db(_erro) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


# --------------------------------------------------------------------------
# 3) Rotas
# --------------------------------------------------------------------------
def renderizar_pagina(resultado=None, erro=None, texto="", status=200):
    db = get_db()
    historico = db.execute(
        "SELECT id, timestamp, input, output FROM comentarios ORDER BY id DESC LIMIT ?",
        (HISTORICO_LIMITE,),
    ).fetchall()

    # Totais para o time de marketing ver a "temperatura" geral de relance.
    totais = {"Positivo": 0, "Negativo": 0, "Neutro": 0}
    for linha in db.execute("SELECT output, COUNT(*) AS n FROM comentarios GROUP BY output"):
        totais[linha["output"]] = linha["n"]

    html = render_template(
        "index.html",
        resultado=resultado,
        erro=erro,
        texto=texto,
        historico=historico,
        totais=totais,
        max_chars=MAX_CHARS,
    )
    return html, status


@app.get("/")
def index():
    resultado = None
    ultimo_id = request.args.get("ultimo", type=int)
    if ultimo_id:
        linha = get_db().execute(
            "SELECT input, output FROM comentarios WHERE id = ?", (ultimo_id,)
        ).fetchone()
        if linha:
            # Reaplico o classificador só para listar as palavras encontradas
            # (elas não são gravadas: a tabela tem apenas 4 colunas).
            detalhes = analisar(linha["input"])
            resultado = {
                "rotulo": linha["output"],
                "classe": linha["output"].lower(),
                "positivas": detalhes["positivas"],
                "negativas": detalhes["negativas"],
            }
    return renderizar_pagina(resultado=resultado)


@app.post("/analisar")
def analisar_comentario():
    texto = request.form.get("comentario", "").strip()

    if not texto:
        return renderizar_pagina(erro="Escreva um comentário para analisar.", status=400)
    if len(texto) > MAX_CHARS:
        return renderizar_pagina(
            erro=f"O comentário tem {len(texto)} caracteres. O limite é {MAX_CHARS}.",
            texto=texto,
            status=400,
        )

    rotulo = analisar(texto)["rotulo"]

    db = get_db()
    cursor = db.execute(
        "INSERT INTO comentarios (timestamp, input, output) VALUES (?, ?, ?)",
        (datetime.now().isoformat(timespec="seconds"), texto, rotulo),
    )
    db.commit()

    # Post/Redirect/Get: evita reenviar o formulário (e duplicar o registro)
    # quando o usuário atualiza a página.
    return redirect(url_for("index", ultimo=cursor.lastrowid))


init_db()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)