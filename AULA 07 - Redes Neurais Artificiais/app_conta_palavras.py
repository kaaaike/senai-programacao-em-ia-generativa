import hashlib
import io
import re
from collections import Counter
from functools import lru_cache

import pandas as pd
import streamlit as st
from nltk.stem.snowball import SnowballStemmer
from nltk.util import bigrams as gerar_bigramas

# --------------------------------------------------------------------------- #
# Configuração da página
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Frequência de Palavras | Análise de Avaliações",
    page_icon="📊",
    layout="wide",
)

# --------------------------------------------------------------------------- #
# Regras de negócio: tokenização e stopwords
# --------------------------------------------------------------------------- #

# Stopwords = palavras muito comuns (artigos, preposições...) que dominariam o
# ranking sem trazer informação sobre o comportamento do cliente.
STOPWORDS_PT = {
    "a", "à", "ao", "aos", "as", "às", "até", "com", "como", "da", "das", "de",
    "dela", "dele", "deles", "depois", "do", "dos", "e", "é", "ela", "ele",
    "eles", "em", "entre", "era", "essa", "esse", "esta", "está", "estão",
    "estar", "estou", "eu", "foi", "for", "foram", "há", "isso", "isto", "já",
    "mais", "mas", "me", "mesmo", "meu", "minha", "muito", "na", "nas", "nem",
    "no", "nos", "nós", "não", "o", "os", "ou", "para", "pela", "pelas", "pelo",
    "pelos", "por", "qual", "quando", "que", "quem", "se", "sem", "ser", "seu",
    "sua", "são", "só", "também", "te", "tem", "têm", "um", "uma", "umas",
    "uns", "você", "vocês", "vai", "vamos", "ter", "sobre",
    "aqui", "tudo", "todos", "toda", "todo", "pode", "podem", "poderia",
    "nosso", "nossa", "nossos", "nossas", "seus", "suas", "meus", "minhas",
}

# URLs e e-mails são removidos ANTES de tokenizar: "http://site.xyz/abc" não deve
# virar as "palavras" http, site, xyz, abc no ranking.
URL_RE = re.compile(r"https?://\S+|www\.\S+|\S+@\S+\.\S+")

# Token = sequência de LETRAS (inclui acentuadas), aceitando hífen interno
# ("sexta-feira"). Números e símbolos ficam de fora: não são "palavras".
TOKEN_RE = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", re.UNICODE)


def tokenizar(texto: str) -> list[str]:
    """Converte um texto em lista de palavras normalizadas (minúsculas)."""
    # casefold() é a versão "agressiva" do lower(): trata melhor casos Unicode.
    texto = URL_RE.sub(" ", str(texto).casefold())
    return TOKEN_RE.findall(texto)


# O Snowball é um stemmer baseado em regras: não baixa corpus nem modelo, o que
# mantém o deploy leve e previsível (diferente de RSLP/spaCy, que exigem dados).
_STEMMER = SnowballStemmer("portuguese")


@lru_cache(maxsize=None)
def radical(palavra: str) -> str:
    """Radical da palavra. O cache evita recalcular o mesmo stem a cada interação."""
    return _STEMMER.stem(palavra)


# --------------------------------------------------------------------------- #
# Sentimento por léxico
# --------------------------------------------------------------------------- #
# Abordagem deliberadamente simples e explicável: um dicionário de palavras com
# polaridade conhecida. Não exige modelo treinado nem download, e o usuário
# consegue auditar PORQUE a base foi classificada como boa ou ruim.
# Limitação: mede o tom das palavras, não a intenção da mensagem (um golpe pode
# usar palavras "positivas"). O léxico abaixo é um ponto de partida: amplie-o
# com o vocabulário real das avaliações da empresa.

LEXICO_POSITIVO = {
    "bom", "boa", "bons", "boas", "ótimo", "ótima", "ótimos", "ótimas", "excelente",
    "excelentes", "perfeito", "perfeita", "maravilhoso", "maravilhosa", "incrível",
    "adorei", "adoro", "amei", "amo", "gostei", "gosto", "gostar", "recomendo",
    "recomendar", "satisfeito", "satisfeita", "satisfatório", "feliz", "rápido",
    "rápida", "ágil", "eficiente", "eficaz", "atencioso", "atenciosa", "educado",
    "educada", "cordial", "gentil", "simpático", "simpática", "prestativo",
    "prestativa", "competente", "confiável", "seguro", "segura", "qualidade",
    "sensacional", "fantástico", "espetacular", "agradável", "confortável",
    "prático", "útil", "parabéns", "sucesso", "excelência", "melhor", "melhores",
    "superou", "resolveu", "resolvido", "solução", "tranquilo", "fácil", "pontual",
    "impecável", "lindo", "linda", "legal", "bem", "positivo", "positiva",
    "elogio", "agradeço", "show",
}

LEXICO_NEGATIVO = {
    "ruim", "ruins", "péssimo", "péssima", "péssimos", "péssimas", "horrível",
    "terrível", "odiei", "detestei", "detesto", "decepcionado", "decepcionada",
    "decepcionante", "decepção", "insatisfeito", "insatisfeita", "insatisfatório",
    "lento", "lenta", "demora", "demorou", "demorado", "atraso", "atrasou",
    "atrasado", "atrasada", "problema", "problemas", "defeito", "defeituoso",
    "quebrado", "quebrou", "erro", "errado", "errada", "falha", "falhou",
    "indevida", "indevido", "mal", "má", "mau", "pior", "piores", "caro",
    "reclamação", "reclamar", "reclamei", "desrespeito", "grosseiro", "grosseira",
    "rude", "ineficiente", "difícil", "complicado", "confuso", "burocrático",
    "cansativo", "frustrante", "frustrado", "frustrada", "irritado", "irritante",
    "lamentável", "inaceitável", "absurdo", "triste", "tristeza", "fraude", "golpe",
    "enganoso", "enganado", "prejuízo", "negativo", "negativa", "negado",
}

# Negadores invertem a polaridade de uma palavra de sentimento próxima
# ("não gostei", "sem problema"). Olhamos até 2 palavras para trás.
NEGADORES = {"não", "nunca", "jamais", "nem", "sem", "nada"}
JANELA_NEGACAO = 2

# "Bom dia/boa tarde/boa noite" são saudações, não avaliação. Sem esta regra, a
# palavra "bom" inflaria o índice em qualquer base de e-mails corporativos.
SAUDACOES = {"dia", "dias", "tarde", "noite"}

# O léxico é comparado por RADICAL, então "ótimo/ótima/ótimos" ou
# "gostei/gostar" casam com uma única entrada. Se um radical cair nos dois
# lados (ambíguo), removemos dos dois: melhor ignorar do que errar o sinal.
RADICAIS_POSITIVOS = {radical(p) for p in LEXICO_POSITIVO}
RADICAIS_NEGATIVOS = {radical(p) for p in LEXICO_NEGATIVO}
_AMBIGUOS = RADICAIS_POSITIVOS & RADICAIS_NEGATIVOS
RADICAIS_POSITIVOS -= _AMBIGUOS
RADICAIS_NEGATIVOS -= _AMBIGUOS


def polaridade_base(palavra: str) -> str | None:
    """'positivo', 'negativo' ou None, antes de considerar negação."""
    rad = radical(palavra)
    if rad in RADICAIS_POSITIVOS:
        return "positivo"
    if rad in RADICAIS_NEGATIVOS:
        return "negativo"
    return None


def analisar_sentimento(palavras: list[str]) -> list[tuple[str, str, str]]:
    """
    Retorna (negador, palavra, polaridade_final) para cada palavra de sentimento.
    Roda sobre a lista COMPLETA de tokens (com stopwords), pois a ordem e os
    negadores como "não" só fazem sentido no contexto da frase.
    """
    achados = []
    for i, palavra in enumerate(palavras):
        polaridade = polaridade_base(palavra)
        if polaridade is None:
            continue
        proxima = palavras[i + 1] if i + 1 < len(palavras) else ""
        if palavra in {"bom", "boa"} and proxima in SAUDACOES:
            continue  # saudação, não sentimento
        negador = next(
            (p for p in reversed(palavras[max(0, i - JANELA_NEGACAO):i]) if p in NEGADORES), ""
        )
        if negador:
            polaridade = "negativo" if polaridade == "positivo" else "positivo"
        achados.append((negador, palavra, polaridade))
    return achados


def calcular_saude(sentimento: Counter) -> dict:
    """
    Resume a base em um índice de 0 a 100 = % de ocorrências positivas entre as
    de sentimento (50 = equilíbrio). Faixas e emojis ficam centralizados aqui.
    """
    positivos = sum(q for (_, _, pol), q in sentimento.items() if pol == "positivo")
    negativos = sum(q for (_, _, pol), q in sentimento.items() if pol == "negativo")
    total = positivos + negativos
    if total == 0:
        return {"positivos": 0, "negativos": 0, "indice": None, "emoji": "😶", "rotulo": "Sem dados de sentimento"}

    indice = round(100 * positivos / total, 1)
    if indice >= 70:
        emoji, rotulo = "😄", "Saudável: predominam termos positivos"
    elif indice >= 55:
        emoji, rotulo = "🙂", "Levemente positiva"
    elif indice > 45:
        emoji, rotulo = "😐", "Equilibrada"
    elif indice > 30:
        emoji, rotulo = "🙁", "Levemente negativa"
    else:
        emoji, rotulo = "😢", "Crítica: predominam termos negativos"
    return {"positivos": positivos, "negativos": negativos, "indice": indice, "emoji": emoji, "rotulo": rotulo}


def filtrar_unigramas(contagem: Counter, remover_stopwords: bool, tamanho_minimo: int) -> Counter:
    """Filtros de exibição para palavras isoladas (chaves são tuplas de 1 palavra)."""
    return Counter(
        {
            forma: qtd
            for forma, qtd in contagem.items()
            if len(forma[0]) >= tamanho_minimo
            and not (remover_stopwords and forma[0] in STOPWORDS_PT)
        }
    )


def filtrar_bigramas(contagem: Counter, tamanho_minimo: int) -> Counter:
    """Filtro de tamanho mínimo para bigramas (stopwords já saíram na gravação)."""
    return Counter(
        {forma: qtd for forma, qtd in contagem.items() if all(len(p) >= tamanho_minimo for p in forma)}
    )


def agrupar_termos(contagem: Counter, usar_stemming: bool) -> dict[str, dict]:
    """
    Consolida a contagem bruta em termos de exibição.

    Com stemming, formas que compartilham o mesmo radical são somadas. O rótulo
    mostrado é a forma MAIS FREQUENTE do grupo (ex.: "entrega", não "entreg"),
    e as demais formas ficam em `variantes` para dar transparência ao usuário.
    """
    grupos: dict[tuple, Counter] = {}
    for forma, qtd in contagem.items():
        chave = tuple(radical(p) for p in forma) if usar_stemming else forma
        grupos.setdefault(chave, Counter())[forma] += qtd

    resultado = {}
    for formas in grupos.values():
        rotulo = " ".join(formas.most_common(1)[0][0])
        resultado[rotulo] = {
            "total": sum(formas.values()),
            "variantes": [" ".join(f) for f, _ in formas.most_common()],
        }
    return resultado


# --------------------------------------------------------------------------- #
# Estado em memória (substitui o banco de dados)
# --------------------------------------------------------------------------- #

def inicializar_estado() -> None:
    """Cria as chaves do estado apenas na primeira execução da sessão."""
    st.session_state.setdefault("contagem", Counter())          # (palavra,) -> ocorrências (bruto)
    st.session_state.setdefault("bigramas", Counter())          # (palavra1, palavra2) -> ocorrências
    st.session_state.setdefault("sentimento", Counter())        # (negador, palavra, polaridade) -> ocorrências
    st.session_state.setdefault("total_frases", 0)              # frases já contabilizadas
    st.session_state.setdefault("assinaturas", set())           # arquivos já processados
    st.session_state.setdefault("historico_manual", [])         # últimas frases digitadas


def registrar_frases(frases: list[str]) -> int:
    """Soma as palavras das frases na contagem acumulada. Retorna nº de frases válidas."""
    validas = 0
    for frase in frases:
        palavras = tokenizar(frase)
        if palavras:  # ignora linhas vazias ou só com números/símbolos
            st.session_state["contagem"].update((p,) for p in palavras)
            # Bigramas são formados APÓS remover stopwords: assim "atendimento foi
            # rápido" gera ("atendimento", "rápido"), uma expressão útil. Sem isso,
            # os pares dominantes seriam "de a", "que o" etc.
            relevantes = [p for p in palavras if p not in STOPWORDS_PT and len(p) >= 2]
            st.session_state["bigramas"].update(gerar_bigramas(relevantes))
            # Sentimento é calculado na gravação porque depende da ordem das
            # palavras (negação), informação que a contagem de unigramas perde.
            st.session_state["sentimento"].update(analisar_sentimento(palavras))
            validas += 1
    st.session_state["total_frases"] += validas
    return validas


def limpar_memoria() -> None:
    """Zera toda a contagem (usado pelo botão de reinício)."""
    st.session_state["contagem"] = Counter()
    st.session_state["bigramas"] = Counter()
    st.session_state["sentimento"] = Counter()
    st.session_state["total_frases"] = 0
    st.session_state["assinaturas"] = set()
    st.session_state["historico_manual"] = []


# --------------------------------------------------------------------------- #
# Leitura de arquivos
# --------------------------------------------------------------------------- #

def decodificar(conteudo: bytes) -> str:
    """Tenta UTF-8 e, se falhar, Latin-1 (comum em exports do Excel no Brasil)."""
    try:
        return conteudo.decode("utf-8-sig")
    except UnicodeDecodeError:
        return conteudo.decode("latin-1")


@st.cache_data(show_spinner=False)
def carregar_csv(conteudo: bytes) -> pd.DataFrame:
    """Lê o CSV uma única vez por conteúdo (cache evita reler a cada interação)."""
    # sep=None + engine="python" detecta automaticamente vírgula ou ponto e vírgula.
    return pd.read_csv(io.StringIO(decodificar(conteudo)), sep=None, engine="python")


def assinatura_arquivo(nome: str, conteudo: bytes, coluna: str | None) -> str:
    """Identificador único do arquivo+coluna, para impedir contagem em duplicidade."""
    return f"{nome}:{coluna}:{hashlib.md5(conteudo).hexdigest()}"


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #

def render_sidebar() -> tuple[int, bool, int, bool]:
    """Configurações de exibição. Não alteram a contagem, apenas o que é mostrado."""
    st.sidebar.header("Configurações")
    top_n = st.sidebar.slider("Tamanho do ranking (Top N)", 5, 30, 10)
    remover_stop = st.sidebar.checkbox("Ignorar palavras comuns (stopwords)", value=True)
    tamanho_min = st.sidebar.slider("Tamanho mínimo da palavra", 1, 6, 3)
    usar_stemming = st.sidebar.checkbox(
        "Agrupar variações da mesma palavra (stemming)",
        value=True,
        help="Soma 'entrega', 'entregas' e 'entregou' em um único termo.",
    )
    st.sidebar.divider()
    if st.sidebar.button("Limpar toda a memória", type="secondary", use_container_width=True):
        limpar_memoria()
        st.rerun()
    st.sidebar.caption(
        "Os dados ficam apenas na memória desta sessão. "
        "Ao recarregar a página, a contagem é reiniciada."
    )
    return top_n, remover_stop, tamanho_min, usar_stemming


def render_entrada_arquivo() -> None:
    st.subheader("1. Enviar arquivo")
    arquivo = st.file_uploader("Arquivo CSV ou TXT com as frases", type=["csv", "txt"])
    if arquivo is None:
        return

    conteudo = arquivo.getvalue()
    coluna = None

    if arquivo.name.lower().endswith(".csv"):
        try:
            df = carregar_csv(conteudo)
        except Exception as erro:  # arquivo malformado: informar sem derrubar o app
            st.error(f"Não foi possível ler o CSV: {erro}")
            return
        colunas_texto = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        if not colunas_texto:
            st.error("Nenhuma coluna de texto encontrada no arquivo.")
            return
        # Sugere a coluna "texto" quando existir; senão, a primeira coluna de texto.
        indice = colunas_texto.index("texto") if "texto" in colunas_texto else 0
        coluna = st.selectbox("Coluna que contém as frases", colunas_texto, index=indice)
        frases = df[coluna].dropna().astype(str).tolist()
    else:
        frases = [linha for linha in decodificar(conteudo).splitlines() if linha.strip()]

    st.caption(f"{len(frases)} frases encontradas no arquivo.")

    if st.button("Contabilizar arquivo", type="primary"):
        assinatura = assinatura_arquivo(arquivo.name, conteudo, coluna)
        if assinatura in st.session_state["assinaturas"]:
            st.warning("Este arquivo já foi contabilizado nesta sessão.")
        else:
            validas = registrar_frases(frases)
            st.session_state["assinaturas"].add(assinatura)
            st.success(f"{validas} frases adicionadas à contagem.")


def render_entrada_manual() -> None:
    st.subheader("2. Digitar frases")
    # clear_on_submit limpa a caixa após enviar; o form evita reexecução a cada tecla.
    with st.form("form_frase", clear_on_submit=True):
        texto = st.text_area(
            "Escreva uma ou mais frases (uma por linha)",
            height=120,
            placeholder="Ex.: O atendimento foi rápido e a entrega chegou antes do prazo.",
        )
        enviado = st.form_submit_button("Adicionar à contagem", type="primary")

    if enviado:
        frases = [linha for linha in texto.splitlines() if linha.strip()]
        if not frases:
            st.warning("Digite ao menos uma frase.")
        else:
            validas = registrar_frases(frases)
            st.session_state["historico_manual"] = (frases + st.session_state["historico_manual"])[:20]
            st.success(f"{validas} frase(s) adicionada(s) à contagem.")

    if st.session_state["historico_manual"]:
        with st.expander("Últimas frases digitadas"):
            for frase in st.session_state["historico_manual"]:
                st.write(f"• {frase}")


def montar_ranking(grupos: dict[str, dict], top_n: int) -> pd.DataFrame:
    """Ordena os termos por frequência e monta a tabela do Top N."""
    total = sum(g["total"] for g in grupos.values())
    ordenados = sorted(grupos.items(), key=lambda item: item[1]["total"], reverse=True)[:top_n]
    return pd.DataFrame(
        [
            {
                "Posição": pos,
                "Termo": termo,
                "Ocorrências": dados["total"],
                "% do total": round(100 * dados["total"] / total, 2),
                # Mostra as formas agrupadas (só quando há mais de uma) para transparência.
                "Variações agrupadas": ", ".join(dados["variantes"][:5]) if len(dados["variantes"]) > 1 else "",
            }
            for pos, (termo, dados) in enumerate(ordenados, start=1)
        ]
    )


def render_tabela(grupos: dict[str, dict], top_n: int, rotulo: str, arquivo: str) -> None:
    """Tabela + gráfico + download de um ranking (usado para palavras e bigramas)."""
    if not grupos:
        st.info("Nenhum termo contabilizado ainda. Envie um arquivo ou digite uma frase.")
        return

    ranking = montar_ranking(grupos, top_n)
    st.dataframe(ranking, hide_index=True, use_container_width=True)
    # sort="-Ocorrências" mantém as barras em ordem decrescente (e não alfabética).
    st.bar_chart(ranking, x="Termo", y="Ocorrências", sort="-Ocorrências")

    # Exporta a lista COMPLETA (não só o Top N) para análises externas.
    completo = pd.DataFrame(
        sorted(((t, d["total"]) for t, d in grupos.items()), key=lambda x: x[1], reverse=True),
        columns=[rotulo, "Ocorrências"],
    )
    st.download_button(
        f"Baixar {rotulo.lower()} completos (CSV)",
        data=completo.to_csv(index=False).encode("utf-8-sig"),
        file_name=arquivo,
        mime="text/csv",
        key=f"download_{arquivo}",
    )


def render_saude(usar_stemming: bool) -> None:
    """Medidor de emojis com a saúde (sentimento) da base de palavras acumulada."""
    sentimento = st.session_state["sentimento"]
    saude = calcular_saude(sentimento)

    if saude["indice"] is None:
        st.info("Nenhuma palavra de sentimento identificada ainda. Envie um arquivo ou digite frases.")
        return

    st.markdown(f"### {saude['emoji']} {saude['rotulo']}")

    # Barra em degradê (vermelho -> verde) com o emoji posicionado no índice.
    # O marcador é limitado a 4%-96% para não ser cortado nas bordas.
    posicao = min(max(saude["indice"], 4), 96)
    st.markdown(
        f"""
        <div style="position:relative;height:16px;border-radius:8px;margin:56px 4px 6px;
                    background:linear-gradient(90deg,#e74c3c 0%,#f1c40f 50%,#2ecc71 100%);">
            <div style="position:absolute;left:{posicao}%;top:-46px;transform:translateX(-50%);
                        font-size:38px;line-height:1;">{saude['emoji']}</div>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:22px;margin:0 2px;">
            <span>😢</span><span>😐</span><span>😄</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Índice de saúde", f"{saude['indice']:.0f}/100")
    c2.metric("Ocorrências positivas", saude["positivos"])
    c3.metric("Ocorrências negativas", saude["negativos"])
    if saude["positivos"] + saude["negativos"] < 10:
        st.caption("⚠️ Amostra pequena: poucas palavras de sentimento. Interprete com cautela.")

    # Transparência: quais palavras puxam o índice para cada lado.
    def termos_por_polaridade(polaridade: str) -> dict:
        contagem = Counter(
            {((neg, pal) if neg else (pal,)): q for (neg, pal, pol), q in sentimento.items() if pol == polaridade}
        )
        return agrupar_termos(contagem, usar_stemming)

    esquerda, direita = st.columns(2)
    for coluna, titulo, polaridade in ((esquerda, "😄 Principais termos positivos", "positivo"),
                                       (direita, "😢 Principais termos negativos", "negativo")):
        with coluna:
            st.markdown(f"**{titulo}**")
            grupos = termos_por_polaridade(polaridade)
            if grupos:
                st.dataframe(montar_ranking(grupos, 5)[["Termo", "Ocorrências"]], hide_index=True, use_container_width=True)
            else:
                st.caption("Nenhum termo.")

    st.caption(
        "Análise por dicionário de palavras: mede o tom do vocabulário, não a intenção da mensagem. "
        "Negações como 'não gostei' invertem o sinal."
    )


def render_ranking(top_n: int, remover_stop: bool, tamanho_min: int, usar_stemming: bool) -> None:
    st.subheader(f"Ranking: {top_n} termos mais frequentes")

    # Contagem bruta -> filtros -> agrupamento por radical. Tudo na hora de exibir.
    palavras = agrupar_termos(
        filtrar_unigramas(st.session_state["contagem"], remover_stop, tamanho_min), usar_stemming
    )
    expressoes = agrupar_termos(
        filtrar_bigramas(st.session_state["bigramas"], tamanho_min), usar_stemming
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Frases contabilizadas", st.session_state["total_frases"])
    col2.metric("Palavras (após filtros)", sum(g["total"] for g in palavras.values()))
    col3.metric("Termos distintos", len(palavras))

    aba_palavras, aba_expressoes, aba_saude = st.tabs(["Palavras", "Expressões (bigramas)", "Saúde da base 😊"])
    with aba_palavras:
        render_tabela(palavras, top_n, "Palavras", "frequencia_palavras.csv")
    with aba_expressoes:
        st.caption("Pares de palavras vizinhas, sem stopwords. Revelam o contexto das palavras mais citadas.")
        render_tabela(expressoes, top_n, "Expressões", "frequencia_expressoes.csv")
    with aba_saude:
        render_saude(usar_stemming)


def main() -> None:
    inicializar_estado()
    st.title("📊 Frequência de Palavras em Avaliações")
    st.caption("Identifique os termos mais recorrentes para entender padrões de comportamento dos clientes.")

    top_n, remover_stop, tamanho_min, usar_stemming = render_sidebar()

    esquerda, direita = st.columns([1, 1.2], gap="large")
    with esquerda:
        render_entrada_arquivo()
        st.divider()
        render_entrada_manual()
    with direita:
        render_ranking(top_n, remover_stop, tamanho_min, usar_stemming)


if __name__ == "__main__":
    main()