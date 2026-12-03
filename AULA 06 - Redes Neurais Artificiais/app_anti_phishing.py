import re
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf 
from tensorflow.keras import layers, models # type: ignore

# ---------------------------------------------------------------------------
# CONFIGURAÇÕES
# ---------------------------------------------------------------------------
SEED = 42            # reprodutibilidade: mesmo treino -> mesmo resultado
MAX_TOKENS = 5000    # tamanho do vocabulário
MAX_LEN = 60         # tokens por mensagem (trunca/completa com padding)
MIN_LINHAS_CSV = 40  # abaixo disso o treino não tem valor estatístico algum

# ---------------------------------------------------------------------------
# 1) DADOS
# Base semente PEQUENA, só para a aplicação funcionar de ponta a ponta.
# Em produção, substitua por mensagens reais da empresa (veja o upload na sidebar).
# ---------------------------------------------------------------------------
SPAM_SEMENTE = [
    "Você acaba de ser sorteado, clique em http://sorteado.eu.bit e receba seu prêmio ou ligue para 11975810772 ou também http://sorteado.eu.exe sua senha é 123KHAH.",
    "URGENTE: sua conta bancária foi bloqueada. Clique aqui para verificar seus dados: http://bit.ly/seg-banco",
    "Parabéns! Você ganhou um iPhone 15. Resgate seu prêmio agora no link",
    "Seu CPF está irregular. Regularize hoje para evitar bloqueio: http://receita-regulariza.top",
    "Ganhe R$ 5.000 por semana trabalhando de casa, sem experiência. Cadastre-se já",
    "Última chance! Oferta exclusiva com 90% de desconto, compre agora antes que acabe",
    "Sua senha expira hoje. Confirme suas credenciais imediatamente para não perder o acesso",
    "Atividade suspeita detectada no seu cartão. Informe o número e o código de segurança para desbloquear",
    "Você foi selecionado para um empréstimo aprovado sem consulta ao SPC. Responda com seus dados",
    "Seu pacote está retido na alfândega. Pague a taxa de R$ 12,90 pelo link para liberar a entrega",
    "Clique aqui para receber seu bônus grátis de cassino. Aposte e ganhe dinheiro fácil",
    "Atualize seu cadastro do Netflix agora ou sua assinatura será cancelada em 24 horas",
    "Viagra e remédios baratos sem receita, entrega discreta, compre online",
    "Transferência pendente de R$ 3.480,00 em seu nome. Acesse o link para confirmar o recebimento",
    "Dear customer, your account has been suspended. Verify your password immediately at the link below",
    "Congratulations! You won a free gift card. Click now to claim your prize",
    "Aviso final: multa de trânsito em aberto. Pague hoje com desconto pelo link",
    "Seu Pix foi bloqueado por segurança. Valide sua identidade enviando foto do documento e senha",
    "Ganhe seguidores grátis e dinheiro rápido, clique no link e cadastre seu e-mail e senha",
    "Herança milionária aguardando você. Envie seus dados bancários para receber a transferência",
    "Sua conta de e-mail corporativo será desativada. Faça login agora para manter a caixa de entrada",
    "Promoção relâmpago!!! Compre 1 leve 3, só hoje, clique já e não perca",
    "Verifique sua conta Microsoft 365: acesso incomum detectado, confirme sua senha neste link",
    "RECEBA AGORA seu reembolso do imposto de renda, informe CPF e senha do gov.br",
    "Invista R$ 100 e receba R$ 1.000 em 24 horas, lucro garantido sem risco",
]

LEGITIMAS_SEMENTE = [
    "Oi time, a reunião de alinhamento do projeto foi remarcada para amanhã às 14h na sala 3",
    "Segue em anexo o relatório mensal de vendas para sua revisão",
    "Bom dia, poderia me enviar a planilha de custos atualizada até sexta-feira?",
    "Lembrete: o almoço de confraternização da equipe será na quinta, confirme sua presença",
    "Obrigado pelo retorno. Vamos agendar a call com o cliente para a próxima semana",
    "A nota fiscal do pedido 4521 foi emitida e já está disponível no sistema financeiro",
    "Pessoal, a sprint review acontece hoje às 16h. A pauta está no Confluence",
    "Seguem os ajustes solicitados no contrato. Fico à disposição para qualquer dúvida",
    "Parabéns pela entrega do projeto! O time ficou muito satisfeito com o resultado",
    "Pode revisar meu pull request quando tiver um tempo? Corrigi os pontos comentados",
    "O RH informa que o novo calendário de férias já está disponível na intranet",
    "Confirmo o recebimento do documento. Retorno com a análise até o fim do dia",
    "Vou me ausentar amanhã de manhã por uma consulta, retorno após o almoço",
    "Atenção time de TI: manutenção programada no servidor de homologação sábado às 22h",
    "Hi team, please find attached the agenda for tomorrow's planning meeting",
    "Thanks for your help yesterday, the deployment went smoothly",
    "Podemos conversar sobre o orçamento do próximo trimestre na terça-feira?",
    "Estou encaminhando a ata da reunião de ontem com os próximos passos de cada área",
    "O treinamento de segurança da informação começa segunda às 10h, link da sala no convite do calendário",
    "Bom dia! Preciso de ajuda para ajustar o relatório de conciliação, tem um horário livre hoje?",
    "Sua solicitação de acesso ao repositório foi aprovada pelo gestor",
    "Feliz aniversário! Toda a equipe deseja um dia incrível para você",
    "Segue o link da documentação interna da API para consulta durante o desenvolvimento",
    "Ficou pendente a validação do cenário de teste 12, consegue olhar hoje?",
    "Oi Carlos, você tem uma consulta às 10h do dia 05/12/2027. Compareça ao consultório e em caso de cancelamento, entre em contato com nossa equipe de Atendimento.",
    "Olá Marina, lembramos que sua consulta está agendada para amanhã às 14h. Em caso de imprevisto, entre em contato com nossa recepção.",
    "Bom dia, Sr. Paulo. Confirmamos seu retorno no consultório na sexta-feira às 9h30. Qualquer dúvida, fale com o Atendimento.",
    "Oi Camila, seu exame está marcado para segunda às 8h. Para remarcar, responda este e-mail ou ligue para a clínica.",
    "Prezado cliente, sua reunião de alinhamento está confirmada para quarta às 15h. Caso precise cancelar, avise a equipe com antecedência.",
    "Olá Rafael, sua visita técnica foi agendada para terça entre 10h e 12h. Para alterar a data, entre em contato com nosso suporte.",
    "Lembrete: sua aula experimental acontece amanhã às 18h. Em caso de cancelamento, avise a secretaria até o meio-dia.",
    "Oi Beatriz, sua consulta de retorno foi confirmada para o dia 12/12 às 11h. Chegue com 10 minutos de antecedência.",
    "Bom dia! Informamos que o atendimento de amanhã começará às 8h30. Em caso de dúvidas, a equipe está à disposição.",
    "Olá Paulo, lembramos que seu retorno está marcado para 12/01/2027 às 9h30. Se precisar remarcar, fale com nossa recepção."
    "Olá Gustavo, sua reunião de alinhamento com a equipe comercial está marcada para quarta, às 10h, na sala 4. Se não puder participar, avise com antecedência."
    "Olá Leandro, seu atendimento no balcão está marcado para 19/12/2026 às 10h. Leve seus documentos originais."
    "Oi André, lembramos da sua consulta odontológica às 14h do dia 09/01/2027. Em caso de cancelamento, avise nossa equipe de Atendimento com antecedência."
    "Oi Vanessa, sua consulta pré-natal acontece terça às 9h. Não esqueça de trazer a carteirinha da gestante."
    "Olá Sr. Antônio, sua consulta com o Dr. Henrique é na terça, dia 09/12, às 11h. Chegue com 10 minutos de antecedência."
    "Oi Tatiane, você tem uma consulta dermatológica às 15h30 do dia 06/02/2027. Compareça ao consultório sem maquiagem."
    "Parabéns! Você ganhou um check-up completo grátis. Responda com seus dados pessoais e do cartão para reservar sua consulta"
    "Oi Rafael, seu exame de sangue está agendado para 15/12/2026 às 7h. Venha em jejum de 8 horas e, para cancelar, ligue para a nossa central."
    "Bom dia, Camila. Sua consulta de rotina acontece amanhã às 8h no consultório. Em caso de imprevisto, avise nossa equipe de Atendimento."
    "Bom dia, Otávio. Confirmamos sua matrícula e o início das aulas para 02/02/2027. Em caso de dúvidas, a equipe de Atendimento responde de segunda a sexta."
    "Bom dia, Carla. Confirmamos a manutenção do seu equipamento para 17/12/2026 às 13h. Nossa equipe de Atendimento entrará em contato para qualquer ajuste."
]


def carregar_base_semente():
    """Retorna (textos, rótulos) com 1 = spam/phishing e 0 = legítima."""
    textos = SPAM_SEMENTE + LEGITIMAS_SEMENTE
    rotulos = [1] * len(SPAM_SEMENTE) + [0] * len(LEGITIMAS_SEMENTE)
    return tuple(textos), tuple(rotulos)


def carregar_base_csv(arquivo):
    """
    Lê um CSV com colunas 'texto' e 'rotulo' (spam/ham ou 1/0).
    Falha de forma explícita: dado ruim silencioso gera modelo ruim silencioso.
    """
    df = pd.read_csv(arquivo)
    if not {"texto", "rotulo"}.issubset(df.columns):
        raise ValueError("O CSV precisa ter as colunas 'texto' e 'rotulo'.")

    df = df.dropna(subset=["texto", "rotulo"])
    mapa = {"spam": 1, "phishing": 1, "1": 1, "ham": 0, "legitima": 0, "legítima": 0, "0": 0}
    df["rotulo"] = df["rotulo"].astype(str).str.strip().str.lower().map(mapa)
    df = df.dropna(subset=["rotulo"])

    if len(df) < MIN_LINHAS_CSV or df["rotulo"].nunique() < 2:
        raise ValueError(f"São necessárias ao menos {MIN_LINHAS_CSV} linhas e as duas classes.")
    return tuple(df["texto"].astype(str)), tuple(df["rotulo"].astype(int))


# ---------------------------------------------------------------------------
# 2) MODELO
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Treinando o modelo de classificação...")
def treinar_modelo(textos: tuple, rotulos: tuple):
    """
    Treina um classificador de texto. O cache (cache_resource) evita retreinar a
    cada interação: o Streamlit reexecuta o script inteiro a cada clique.
    Recebe tuplas porque o cache precisa de argumentos hasheáveis.
    """
    tf.keras.utils.set_random_seed(SEED)

    # Split treino/validação 80/20 embaralhado.
    indices = np.random.default_rng(SEED).permutation(len(textos))
    corte = int(len(textos) * 0.8)
    idx_treino, idx_val = indices[:corte], indices[corte:]

    def tensor_texto(idx):
        # Shape (n, 1): casa com Input(shape=(1,), dtype=string) do modelo.
        return tf.constant([[textos[i]] for i in idx])

    x_treino, x_val = tensor_texto(idx_treino), tensor_texto(idx_val)
    y_treino = np.array([rotulos[i] for i in idx_treino], dtype="float32")
    y_val = np.array([rotulos[i] for i in idx_val], dtype="float32")

    # O vocabulário é aprendido SÓ no treino, para não vazar informação da validação.
    vetorizador = layers.TextVectorization(
        max_tokens=MAX_TOKENS,
        output_sequence_length=MAX_LEN,
        standardize="lower_and_strip_punctuation",
    )
    vetorizador.adapt(tf.constant([textos[i] for i in idx_treino]))

    # Vetorizador DENTRO do modelo: a inferência recebe texto bruto, sem pré-processamento
    # duplicado na aplicação.
    modelo = models.Sequential(
        [
            layers.Input(shape=(1,), dtype=tf.string),
            vetorizador,
            layers.Embedding(MAX_TOKENS, 32),
            layers.GlobalAveragePooling1D(),  # média dos embeddings: leve e eficaz p/ textos curtos
            layers.Dense(16, activation="relu"),
            layers.Dropout(0.3),              # regularização: a base é pequena, overfitting é o risco real
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    modelo.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    modelo.fit(x_treino, y_treino, epochs=40, batch_size=8, verbose=0)

    _, acuracia_val = modelo.evaluate(x_val, y_val, verbose=0)
    info = {"treino": len(idx_treino), "validacao": len(idx_val), "acuracia_val": float(acuracia_val)}
    return modelo, info


def prever(modelo, texto: str) -> float:
    """Probabilidade (0 a 1) de a mensagem ser spam/phishing."""
    saida = modelo(tf.constant([[texto]]), training=False)
    return float(saida.numpy()[0][0])


# ---------------------------------------------------------------------------
# 3) REGRAS EXPLICÁVEIS (camada anti-phishing)
# O modelo diz "quanto"; as regras dizem "por quê".
# ---------------------------------------------------------------------------
ENCURTADORES = ("bit.ly", "tinyurl", "t.co", "goo.gl", "is.gd", "cutt.ly", "rb.gy")
TLDS_SUSPEITOS = (".top", ".xyz", ".click", ".zip", ".tk", ".icu")
PALAVRAS_URGENCIA = ("urgente", "imediatamente", "última chance", "ultima chance", "agora", "hoje",
                     "24 horas", "bloqueada", "bloqueado", "suspensa", "suspended", "expira", "immediately")
PALAVRAS_CREDENCIAIS = ("senha", "password", "cpf", "cartão", "cartao", "código de segurança",
                        "credenciais", "login", "dados bancários", "dados bancarios", "gov.br")


def analisar_indicadores(texto: str) -> list[str]:
    """Lista de sinais de risco encontrados, em linguagem de negócio."""
    t = texto.lower()
    sinais = []

    urls = re.findall(r"https?://\S+|www\.\S+", t)
    if urls:
        sinais.append(f"Contém {len(urls)} link(s) — confira o destino antes de clicar.")
    if any(e in u for u in urls for e in ENCURTADORES):
        sinais.append("Usa link encurtado, que esconde o destino real.")
    if any(u.rstrip("/").endswith(tld) or tld + "/" in u for u in urls for tld in TLDS_SUSPEITOS):
        sinais.append("Link com domínio de extensão frequentemente usada em golpes.")
    if any(p in t for p in PALAVRAS_URGENCIA):
        sinais.append("Linguagem de urgência ou ameaça de bloqueio.")
    if any(p in t for p in PALAVRAS_CREDENCIAIS):
        sinais.append("Menciona senhas, documentos ou dados bancários.")
    if texto.count("!") >= 3 or (len(texto) > 20 and sum(c.isupper() for c in texto) / len(texto) > 0.4):
        sinais.append("Excesso de exclamações ou de letras maiúsculas.")
    return sinais


# ---------------------------------------------------------------------------
# 4) INTERFACE
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Verificador de Spam e Phishing", page_icon="🛡️", layout="centered")

    # --- Sidebar: configuração e fonte de dados ---
    with st.sidebar:
        st.header("Configurações")
        limiar = st.slider(
            "Sensibilidade (limiar de spam)", 0.30, 0.90, 0.50, 0.05,
            help="Menor = mais rigoroso (mais alertas, mais falsos positivos). "
                 "Maior = mais permissivo (menos alertas, mais risco de deixar passar).",
        )
        st.subheader("Base de treino (opcional)")
        arquivo = st.file_uploader("CSV com colunas 'texto' e 'rotulo'", type="csv")

    # --- Escolha da base: CSV da empresa ou semente ---
    try:
        textos, rotulos = carregar_base_csv(arquivo) if arquivo else carregar_base_semente()
        origem = "CSV da empresa" if arquivo else "base semente (demonstração)"
    except Exception as erro:  # mostra o motivo e cai na semente em vez de quebrar a tela
        st.sidebar.error(f"CSV inválido: {erro}")
        textos, rotulos = carregar_base_semente()
        origem = "base semente (demonstração)"

    modelo, info = treinar_modelo(textos, rotulos)

    with st.sidebar:
        st.caption(
            f"Base: {origem}\n\nTreino: {info['treino']} · Validação: {info['validacao']}\n\n"
            f"Acurácia na validação: {info['acuracia_val']:.0%}"
        )
        if origem.startswith("base semente"):
            st.warning("Modelo de demonstração. Para uso real, carregue mensagens reais da empresa.")

    # --- Área principal ---
    st.title("🛡️ Verificador de Spam e Phishing")
    st.write("Cole o conteúdo da mensagem de e-mail abaixo para analisar se ela é spam ou tentativa de phishing.")

    mensagem = st.text_area("Mensagem", height=200, placeholder="Cole aqui o texto do e-mail...")

    if st.button("Analisar mensagem", type="primary"):
        if not mensagem.strip():
            st.warning("Informe o texto da mensagem para análise.")
            return

        prob = prever(modelo, mensagem)
        sinais = analisar_indicadores(mensagem)

        # Faixa de incerteza de ±0,15 em torno do limiar: o modelo não deve "fingir certeza".
        if prob >= limiar + 0.15:
            st.error("🚨 **SPAM / POSSÍVEL PHISHING** — não clique em links nem responda.")
        elif prob >= limiar - 0.15:
            st.warning("⚠️ **INCONCLUSIVO** — encaminhe para revisão da equipe de segurança.")
        else:
            st.success("✅ **Mensagem aparentemente legítima.**")

        st.progress(min(max(prob, 0.0), 1.0), text=f"Probabilidade de spam: {prob:.0%}")

        # Modelo "tranquilo" + vários sinais de risco = revisão humana.
        if prob < limiar and len(sinais) >= 3:
            st.warning("O modelo considerou a mensagem segura, mas há vários sinais de risco. Revise manualmente.")

        st.subheader("Indicadores encontrados")
        if sinais:
            for s in sinais:
                st.markdown(f"- {s}")
        else:
            st.write("Nenhum indicador de risco identificado.")

    st.caption("Ferramenta de apoio à decisão. Em caso de dúvida, acione a área de Segurança da Informação.")


if __name__ == "__main__":
    main()