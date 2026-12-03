import math
import os

# Silencia logs verbosos do TensorFlow ANTES de importá-lo (precisa vir primeiro).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import streamlit as st
import tensorflow as tf  # type: ignore
from dataclasses import dataclass


# =============================================================================
# 1. POLÍTICA DE CRÉDITO
# Centralizar os parâmetros evita "números mágicos" espalhados pelo código:
# mudou a regra de negócio, muda em um único ponto (e o modelo é retreinado).
# =============================================================================
@dataclass(frozen=True)
class PoliticaCredito:
    idade_min: int = 18
    idade_max: int = 75
    renda_minima: float = 1621.00      # 1 salário mínimo — ajuste conforme o ano vigente
    comprometimento_max: float = 0.30  # parcela <= 30% da renda
    entrada_min_pct: float = 0.05      # entrada >= 5% do valor do veículo
    prazo_min: int = 12
    prazo_max: int = 60
    corte_score: float = 0.50          # probabilidade mínima do modelo para aprovar


POLITICA = PoliticaCredito()

# Nome da regra de quitação (constante para evitar divergência de texto entre as funções).
REGRA_QUITACAO = "Parcela quita o valor financiado?"


# =============================================================================
# 2. PROMPT COSTAR (especificação da política)
# Na opção A o COSTAR não é enviado a um LLM: ele é a "fonte da verdade"
# legível por humanos das regras que o modelo aprende e que o guardrail aplica.
# =============================================================================
COSTAR = f"""
**C — Contexto:** Banco avalia pedidos de financiamento de veículos de clientes
pessoa física, em geral jovens em primeira contratação de crédito.

**O — Objetivo:** Informar se o crédito é APROVADO ou NEGADO. Em caso de negativa,
indicar o motivo e sugerir uma parcela menor (e/ou entrada mínima) que enquadre
a proposta na política.

**S — Estilo:** Parecer técnico, objetivo e rastreável: cada decisão lista as
regras atendidas e as não atendidas.

**T — Tom:** Corporativo, neutro e profissional.

**A — Audiência:** Funcionários do banco (analistas e atendimento), que
comunicarão o resultado ao cliente.

**R — Resposta:** Decisão (Aprovado/Negado), score, tabela de regras,
motivos da negativa e sugestões acionáveis.

**Regras de negócio vigentes**
1. Idade entre {POLITICA.idade_min} e {POLITICA.idade_max} anos.
2. Renda mensal mínima de R$ {POLITICA.renda_minima:,.2f}.
3. Parcela limitada a {POLITICA.comprometimento_max:.0%} da renda mensal.
4. Entrada mínima de {POLITICA.entrada_min_pct:.0%} do valor do veículo.
5. Prazo entre {POLITICA.prazo_min} e {POLITICA.prazo_max} meses.
6. Parcela x prazo deve quitar o valor financiado (considerando apenas o principal, sem juros).
"""


# =============================================================================
# Utilitários
# =============================================================================
def brl(valor: float) -> str:
    """Formata em Real brasileiro (1.234,56) sem depender de locale do servidor."""
    texto = f"{valor:,.2f}"
    return "R$ " + texto.replace(",", "X").replace(".", ",").replace("X", ".")


def floor_centavos(valor: float) -> float:
    """Arredonda PARA BAIXO: nunca sugerimos parcela acima do limite permitido."""
    return math.floor(valor * 100) / 100


# =============================================================================
# 3. DADOS SINTÉTICOS + FEATURES
# Não há base real: geramos perfis aleatórios e rotulamos com a política.
# A rede neural aprende a fronteira de decisão a partir desses exemplos.
# =============================================================================
def montar_features(idade, renda, valor_veiculo, entrada, prazo, parcela) -> np.ndarray:
    """
    Converte os dados brutos em features normalizadas (0..~1).
    Usamos RAZÕES (comprometimento, % de entrada) em vez de valores absolutos
    porque são elas que carregam o significado de negócio e facilitam o
    aprendizado da rede com poucos neurônios.
    """
    renda = np.maximum(np.asarray(renda, dtype=float), 1.0)
    valor_veiculo = np.maximum(np.asarray(valor_veiculo, dtype=float), 1.0)
    comprometimento = np.clip(np.asarray(parcela, dtype=float) / renda, 0, 1.5)
    pct_entrada = np.clip(np.asarray(entrada, dtype=float) / valor_veiculo, 0, 1)
    # Cobertura: quanto do valor financiado a soma das parcelas paga (1.0 = quita exatamente).
    # Sem essa feature a rede não "enxergaria" a regra de quitação e não conseguiria aprendê-la.
    financiado = np.maximum(valor_veiculo - np.asarray(entrada, dtype=float), 1.0)
    cobertura = np.clip(np.asarray(parcela, dtype=float) * np.asarray(prazo, dtype=float) / financiado, 0, 2)
    return np.column_stack([
        np.asarray(idade, dtype=float) / 100.0,
        np.clip(renda, 0, 30000) / 30000.0,
        comprometimento / 1.5,
        pct_entrada,
        np.asarray(prazo, dtype=float) / 60.0,
        cobertura / 2.0,
    ]).astype("float32")


def avaliar_regras(idade, renda, valor_veiculo, entrada, prazo, parcela, p=POLITICA) -> dict:
    """Regras duras da política. Retorna {nome_da_regra: True/False (atende?)}."""
    return {
        "Idade dentro da faixa permitida": p.idade_min <= idade <= p.idade_max,
        "Renda mínima": renda >= p.renda_minima,
        "Comprometimento de renda": renda > 0 and (parcela / renda) <= p.comprometimento_max,
        "Entrada mínima": entrada >= p.entrada_min_pct * valor_veiculo,
        "Prazo permitido": p.prazo_min <= prazo <= p.prazo_max,
        # round(..., 2) evita falso negativo por ponto flutuante (ex.: 18899.999999 vs 18900.00).
        REGRA_QUITACAO: round(parcela * prazo, 2) >= round(valor_veiculo - entrada, 2),
    }


def gerar_base_sintetica(n: int = 20000, seed: int = 42):
    """Gera n propostas fictícias e o rótulo (1 = aprovada) segundo a política."""
    rng = np.random.default_rng(seed)  # seed fixa => treino reprodutível
    idade = rng.integers(16, 81, n)
    renda = np.clip(rng.lognormal(mean=8.1, sigma=0.5, size=n), 800, 25000)
    valor_veiculo = rng.uniform(8000, 45000, n)
    entrada = valor_veiculo * rng.uniform(0.0, 0.40, n)
    prazo = rng.integers(POLITICA.prazo_min, POLITICA.prazo_max + 1, n)
    # Parcela até ~50% da renda para que haja bons exemplos de aprovação e negativa.
    parcela = renda * rng.uniform(0.05, 0.50, n)

    y = np.array([
        all(avaliar_regras(i, r, v, e, pz, pc).values())
        for i, r, v, e, pz, pc in zip(idade, renda, valor_veiculo, entrada, prazo, parcela)
    ], dtype="float32")
    return montar_features(idade, renda, valor_veiculo, entrada, prazo, parcela), y


# =============================================================================
# 4. MODELO TENSORFLOW
# @st.cache_resource: treina UMA vez por processo do servidor. Sem isso, o
# Streamlit reexecutaria o script (e o treino) a cada interação do usuário.
# =============================================================================
@st.cache_resource(show_spinner="Inicializando modelo de crédito...")
def carregar_modelo() -> tf.keras.Model:
    tf.keras.utils.set_random_seed(42)
    X, y = gerar_base_sintetica()
    modelo = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X.shape[1],)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),  # saída = probabilidade de aprovação
    ])
    modelo.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="binary_crossentropy")
    modelo.fit(X, y, epochs=25, batch_size=256, validation_split=0.1, verbose=0)
    return modelo


# =============================================================================
# 5. DECISÃO
# Estratégia em duas camadas:
#   - O MODELO produz o score (probabilidade).
#   - O GUARDRAIL (regras duras) impede aprovar algo que viole a política,
#     mesmo que a rede erre perto das fronteiras. Em crédito, o erro do modelo
#     não pode virar exceção de política.
# =============================================================================
def decidir(modelo, idade, renda, valor_veiculo, entrada, prazo, parcela) -> dict:
    p = POLITICA
    x = montar_features([idade], [renda], [valor_veiculo], [entrada], [prazo], [parcela])
    score = float(modelo.predict(x, verbose=0)[0][0])
    regras = avaliar_regras(idade, renda, valor_veiculo, entrada, prazo, parcela)
    regras_ok = all(regras.values())

    # Regra de score: a rede neural pode reprovar mesmo com todas as regras
    # de financiamento atendidas.
    score_ok = score >= p.corte_score
    aprovado = regras_ok and score_ok

    # Motivos explícitos: o analista precisa saber QUAL etapa negou a proposta.
    motivos = []
    for nome, ok in regras.items():
        if not ok:
            motivos.append(f"Regra não atendida: **{nome}**.")
    if not score_ok:
        if regras_ok:
            motivos.append(
                f"Todas as regras da política foram atendidas, porém o **score"
                f"({score:.0%}) ficou abaixo do mínimo exigido ({p.corte_score:.0%})**. "
                f"A rede neural avalia a proposta como um todo e considerou o risco acima do aceitável."
            )
        else:
            motivos.append(
                f"Score ({score:.0%}) abaixo do mínimo exigido ({p.corte_score:.0%})."
            )

    sugestoes = []
    if not aprovado:
        financiado = valor_veiculo - entrada

        if not regras["Entrada mínima"]:
            entrada_min = math.ceil(p.entrada_min_pct * valor_veiculo)
            sugestoes.append(f"Aumentar a entrada para, no mínimo, **{brl(entrada_min)}** "
                             f"({p.entrada_min_pct:.0%} do veículo).")

        if not regras[REGRA_QUITACAO]:
            parcela_min = math.ceil(financiado / prazo * 100) / 100  # arredonda PARA CIMA
            limite = floor_centavos(renda * p.comprometimento_max)
            if parcela_min <= limite:
                sugestoes.append(f"Aumentar a parcela para, no mínimo, **{brl(parcela_min)}** "
                                 f"para quitar o valor financiado em {prazo} meses (sem juros).")
            else:
                sugestoes.append(f"Para quitar o valor financiado em {prazo} meses seria necessária uma parcela de "
                                 f"**{brl(parcela_min)}**, acima do limite de {brl(limite)} "
                                 f"({p.comprometimento_max:.0%} da renda). Aumente a **entrada**, "
                                 f"o **prazo** ou escolha um veículo de menor valor.")

        if not regras["Comprometimento de renda"] and renda > 0:
            parcela_sug = floor_centavos(renda * p.comprometimento_max)
            sugestoes.append(f"Reduzir a parcela para até **{brl(parcela_sug)}** "
                             f"({p.comprometimento_max:.0%} da renda).")
            if parcela_sug > 0:
                prazo_nec = math.ceil(financiado / parcela_sug)
                if prazo_nec <= p.prazo_max:
                    sugestoes.append(f"Com essa parcela, o valor financiado seria quitado em cerca de "
                                     f"**{max(prazo_nec, p.prazo_min)} meses** (estimativa sem juros).")
                else:
                    sugestoes.append(f"Com essa parcela seriam necessários ~{prazo_nec} meses (acima do "
                                     f"máximo de {p.prazo_max}). Considere **aumentar a entrada** ou "
                                     f"escolher um veículo de menor valor.")

        # Caso limítrofe: política atendida, mas score abaixo do corte.
        # Este bloco fica FORA do "if" do comprometimento, senão nunca executaria.
        if regras_ok and not score_ok:
            sugestoes.append(
                "Proposta próxima dos limites da política. Aumente a entrada e/ou reduza a parcela "
                f"para ampliar a folga em relação ao mínimo de {p.entrada_min_pct:.0%} de entrada "
                f"e ao máximo de {p.comprometimento_max:.0%} de comprometimento da renda."
            )

    # O return fica no nível da função (4 espaços), FORA do "if not aprovado":
    # assim a função devolve o resultado tanto para propostas negadas quanto aprovadas.
    return {
        "aprovado": aprovado,
        "score": score,
        "score_ok": score_ok,
        "regras": regras,
        "motivos": motivos,
        "sugestoes": sugestoes,
    }


# =============================================================================
# 6. INTERFACE STREAMLIT
# =============================================================================
def main():
    st.set_page_config(page_title="Simulador de Crédito | Financiamento de Veículos",
                       page_icon="🚗", layout="wide")

    st.title("Simulador de Aprovação de Crédito")
    st.caption("Financiamento de veículos · Ferramenta de uso interno")

    modelo = carregar_modelo()

    # Barra lateral: transparência da política para o analista.
    with st.sidebar:
        st.header("Política de crédito")
        st.markdown(COSTAR)

    with st.form("form_credito"):
        st.subheader("Dados da proposta")
        c1, c2, c3 = st.columns(3)
        idade = c1.number_input("Idade do cliente (anos)", min_value=18, max_value=100, value=22, step=1)
        renda = c2.number_input("Renda mensal (R$)", min_value=0.0, value=3000.0, step=100.0, format="%.2f")
        valor_veiculo = c3.number_input("Valor do veículo (R$)", min_value=1000.0, value=18000.0, step=500.0, format="%.2f")

        c4, c5, c6 = st.columns(3)
        entrada = c4.number_input("Valor da entrada (R$)", min_value=0.0, value=1500.0, step=100.0, format="%.2f")
        prazo = c5.select_slider("Prazo (meses)", options=list(range(POLITICA.prazo_min, POLITICA.prazo_max + 1, 6)), value=36)
        parcela = c6.number_input("Valor da parcela desejada (R$)", min_value=0.0, value=700.0, step=50.0, format="%.2f")

        enviado = st.form_submit_button("Analisar crédito", type="primary")

    if not enviado:
        st.info("Preencha os dados e clique em **Analisar crédito**.")
        return

    # Validações de consistência ANTES de chamar o modelo (entrada inválida não deve virar "score").
    if renda <= 0 or parcela <= 0:
        st.error("Renda e parcela devem ser maiores que zero.")
        return
    if entrada >= valor_veiculo:
        st.error("A entrada deve ser menor que o valor do veículo.")
        return

    r = decidir(modelo, idade, renda, valor_veiculo, entrada, prazo, parcela)
    financiado = valor_veiculo - entrada

    st.subheader("Parecer")
    if r["aprovado"]:
        st.success("**CRÉDITO APROVADO** — a proposta atende à política de crédito.")
    else:
        st.error("**CRÉDITO NEGADO** — a proposta não foi aprovada.")
        st.markdown("**Motivo da negativa**")
        for m in r["motivos"]:
            st.markdown(f"- {m}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Score",
        f"{r['score']:.0%}",
        help=(
            "Probabilidade de aprovação estimada por uma rede neural (TensorFlow), "
            "treinada com dados sintéticos. A rede analisa a proposta como um todo e, "
            f"além de cumprir as regras da política, o score precisa ser de pelo menos "
            f"{POLITICA.corte_score:.0%} para aprovar. Por isso uma proposta pode atender "
            "a todas as regras e ainda assim ser negada, principalmente quando está "
            "próxima dos limites."
        ),
    )
    m2.metric("Comprometimento da renda", f"{parcela / renda:.1%}", help=f"Limite: {POLITICA.comprometimento_max:.0%}")
    m3.metric("Entrada / valor do veículo", f"{entrada / valor_veiculo:.1%}", help=f"Mínimo: {POLITICA.entrada_min_pct:.0%}")
    m4.metric("Valor financiado", brl(financiado))

    criterios = dict(r["regras"])
    criterios[f"Score (mínimo {POLITICA.corte_score:.0%})"] = r["score_ok"]

    st.markdown("**Verificação da análise**")
    st.table({
        "Critérios": list(criterios.keys()),
        "Situação": ["Atende" if ok else "Não atende" for ok in criterios.values()],
    })

    if r["sugestoes"]:
        st.markdown("**Sugestões para reenquadramento**")
        for s in r["sugestoes"]:
            st.markdown(f"- {s}")

    st.caption("Modelo treinado com dados sintéticos para fins de simulação.")


main()