import logging
from datetime import datetime, time, timedelta
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==============================================================================
# 1. CONFIGURAÇÃO DE LOGS E PÁGINA
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s"
)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Sales AI | Previsão de Vendas",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# 2. EXCEÇÕES CUSTOMIZADAS (TRATAMENTO DE ERROS ESPECÍFICOS)
# ==============================================================================
class SchemaValidationError(Exception):
    """Erro disparado quando as colunas do CSV não correspondem ao esperado."""
    pass

class DataIntegrityError(Exception):
    """Erro disparado quando há valores nulos, insuficientes ou tipos inválidos."""
    pass

# ==============================================================================
# 3. FUNÇÕES DE PROCESSAMENTO, TIMESTAMP E MACHINE LEARNING
# ==============================================================================
def formatar_ms(ts: pd.Timestamp) -> str:
    """Formata um Timestamp exibindo milissegundos de .000 a .999."""
    ms = ts.microsecond // 1000
    return f"{ts.strftime('%Y-%m-%d %H:%M:%S')}.{ms:03d}"

def anexar_timestamps(df: pd.DataFrame, data_base_mes_1: datetime.date) -> pd.DataFrame:
    """Gera timestamps reais por mês calendário a partir da data do Mês 1."""
    df_ts = df.sort_values(by="mes").reset_index(drop=True).copy()
    base_dt = datetime.combine(data_base_mes_1, time(0, 0, 0, 0))
    df_ts["timestamp"] = [
        pd.Timestamp(base_dt) + pd.DateOffset(months=int(m) - 1)
        for m in df_ts["mes"]
    ]
    return df_ts

def carregar_e_validar_dados(arquivo_upload) -> pd.DataFrame:
    """Lê o arquivo CSV, valida colunas, tipos de dados e integridade."""
    try:
        df = pd.read_csv(arquivo_upload)
        logger.info("Arquivo CSV lido com sucesso.")
    except Exception as e:
        logger.error(f"Falha na leitura física do CSV: {e}")
        raise ValueError(f"Não foi possível ler o arquivo. Verifique se é um CSV válido (separado por vírgulas). Detalhe técnico: {e}")

    # Limpeza básica nos nomes das colunas
    df.columns = [col.strip().lower() for col in df.columns]

    # Validação 1: Colunas obrigatórias
    colunas_esperadas = {'vendas', 'mes'}
    if not colunas_esperadas.issubset(set(df.columns)):
        faltantes = colunas_esperadas - set(df.columns)
        msg = f"Colunas obrigatórias ausentes: {faltantes}. O arquivo deve conter exatamente 'vendas' e 'mes'."
        logger.error(msg)
        raise SchemaValidationError(msg)

    # Validação 2: Conversão numérica e valores nulos
    try:
        df['vendas'] = pd.to_numeric(df['vendas'], errors='raise')
        df['mes'] = pd.to_numeric(df['mes'], errors='raise').astype(int)
    except ValueError as e:
        msg = "As colunas 'vendas' e 'mes' devem conter apenas valores numéricos (ex: 100, 1)."
        logger.error(f"{msg} | Erro: {e}")
        raise DataIntegrityError(msg)

    if df[['vendas', 'mes']].isnull().any().any():
        msg = "O arquivo contém células vazias ou nulas nas colunas 'vendas' ou 'mes'."
        logger.error(msg)
        raise DataIntegrityError(msg)

    # Validação 3: Quantidade mínima de dados para regressão
    if len(df) < 2:
        msg = "São necessários pelo menos 2 registros históricos para treinar o modelo preditivo."
        logger.error(msg)
        raise DataIntegrityError(msg)

    # Ordena por mês para garantir consistência temporal
    df = df.sort_values(by='mes').reset_index(drop=True)
    return df

def treinar_e_prever(df: pd.DataFrame, meses_futuros: int):
    """Treina o modelo de Regressão Linear e gera métricas e previsões."""
    X = df[['mes']].values
    y = df['vendas'].values

    modelo = LinearRegression()
    modelo.fit(X, y)

    # Predição nos dados de treino para cálculo de métricas
    y_pred_treino = modelo.predict(X)

    metricas = {
        "r2": r2_score(y, y_pred_treino),
        "mae": mean_absolute_error(y, y_pred_treino),
        "rmse": np.sqrt(mean_squared_error(y, y_pred_treino)),
        "coeficiente": modelo.coef_[0],
        "intercepto": modelo.intercept_
    }

    # Geração de meses futuros
    ultimo_mes = int(df['mes'].max())
    futuros_X = np.array([[ultimo_mes + i] for i in range(1, meses_futuros + 1)])
    previsoes_y = modelo.predict(futuros_X)

    df_futuro = pd.DataFrame({
        'mes': futuros_X.flatten(),
        'vendas_previstas': previsoes_y,
        'tipo': 'Previsão (IA)'
    })

    return df_futuro, metricas

# ==============================================================================
# 4. INTERFACE DO USUÁRIO (STREAMLIT)
# ==============================================================================
def main():
    st.title("📊 Plataforma Inteligente de Previsão de Vendas")
    st.markdown("Faça o upload do seu histórico de vendas em CSV para treinar um modelo de **Regressão Linear** e projetar cenários futuros.")

    # --- BARRA LATERAL (CONTROLES E UPLOAD) ---
    with st.sidebar:
        st.header("1. Ingestão de Dados")

        # Botão para baixar CSV modelo
        csv_exemplo = "vendas,mes\n100,1\n200,2\n300,3\n400,4\n500,5\n600,6\n700,7\n800,8"
        st.download_button(
            label="📥 Baixar CSV Modelo",
            data=csv_exemplo,
            file_name="vendas_exemplo.csv",
            mime="text/csv",
            help="Baixe um arquivo formatado corretamente para testar a plataforma."
        )

        arquivo_upload = st.file_uploader("Selecione o arquivo CSV", type=["csv"])

        st.divider()
        st.header("2. Parâmetros do Modelo")
        horizonte_previsao = st.slider(
            "Horizonte de Previsão (Meses)",
            min_value=1,
            max_value=24,
            value=4,
            help="Quantidade de meses futuros que a IA irá projetar."
        )

    # --- FLUXO PRINCIPAL ---
    if arquivo_upload is None:
        st.info("👈 Utilize o menu lateral para fazer o upload do arquivo CSV ou baixe o arquivo modelo para começar.")
        return

    # Processamento com captura de Logs e Alertas Visuais
    try:
        df_historico = carregar_e_validar_dados(arquivo_upload)
        df_previsao, metricas = treinar_e_prever(df_historico, horizonte_previsao)

    except SchemaValidationError as e:
        st.error(f"🚨 **Erro de Estrutura no Arquivo (Schema):** {e}")
        st.warning("💡 **Dica de Correção:** Certifique-se de que a primeira linha do seu CSV seja exatamente `vendas,mes`.")
        return
    except DataIntegrityError as e:
        st.error(f"🚨 **Erro de Integridade dos Dados:** {e}")
        st.warning("💡 **Dica de Correção:** Remova linhas em branco, textos ou caracteres especiais das colunas numéricas.")
        return
    except Exception as e:
        st.error(f"💥 **Erro Crítico Inesperado na Aplicação:** {e}")
        logger.exception("Erro não mapeado durante a execução.")
        return

    # --- SELETOR DE PERÍODO (CALENDÁRIO + HORÁRIO COM MILISSEGUNDOS) ---
    st.subheader("⏱️ Filtro Temporal (Calendário + Horário com Milissegundos)")

    col_base, _ = st.columns([1.5, 2.5])
    with col_base:
        data_base = st.date_input(
            "Data de referência para o Mês 1:",
            value=datetime(2026, 1, 1).date(),
            help="Define qual data corresponde ao primeiro mês da série."
        )

    df_com_ts = anexar_timestamps(df_historico, data_base)
    min_ts = df_com_ts["timestamp"].min()
    max_ts = df_com_ts["timestamp"].max()

    st.markdown("**Início do período**")
    c1, c2, c2_ms = st.columns([2, 1.3, 0.7])
    with c1:
        data_ini = st.date_input(
            "Data inicial",
            value=min_ts.date(),
            min_value=min_ts.date(),
            max_value=max_ts.date(),
            key="data_ini"
        )
    with c2:
        hora_ini = st.time_input(
            "Hora inicial (HH:MM:SS)",
            value=time(0, 0, 0),
            step=timedelta(seconds=1),
            key="hora_ini"
        )
    with c2_ms:
        ms_ini = st.number_input(
            "ms inicial",
            min_value=0,
            max_value=999,
            value=0,
            step=1,
            key="ms_ini"
        )

    st.markdown("**Fim do período**")
    c3, c4, c4_ms = st.columns([2, 1.3, 0.7])
    with c3:
        data_fim = st.date_input(
            "Data final",
            value=max_ts.date(),
            min_value=min_ts.date(),
            max_value=max_ts.date(),
            key="data_fim"
        )
    with c4:
        hora_fim = st.time_input(
            "Hora final (HH:MM:SS)",
            value=time(23, 59, 59),
            step=timedelta(seconds=1),
            key="hora_fim"
        )
    with c4_ms:
        ms_fim = st.number_input(
            "ms final",
            min_value=0,
            max_value=999,
            value=999,
            step=1,
            key="ms_fim"
        )

    hora_ini_exata = hora_ini.replace(microsecond=int(ms_ini) * 1000)
    hora_fim_exata = hora_fim.replace(microsecond=int(ms_fim) * 1000)

    dt_inicio = pd.Timestamp.combine(data_ini, hora_ini_exata)
    dt_fim = pd.Timestamp.combine(data_fim, hora_fim_exata)

    if dt_inicio > dt_fim:
        st.error("🚨 A data/hora inicial não pode ser maior que a data/hora final.")
        st.stop()

    df_filtrado = df_com_ts[
        (df_com_ts["timestamp"] >= dt_inicio) &
        (df_com_ts["timestamp"] <= dt_fim)
    ].copy()

    st.info(
        f"**Intervalo ativo:** `{formatar_ms(dt_inicio)}` até `{formatar_ms(dt_fim)}` "
        f"| **Registros:** {len(df_filtrado)}"
    )

    if df_filtrado.empty:
        st.warning("⚠️ Nenhum registro encontrado dentro do intervalo de data e hora selecionado.")
        st.stop()

    st.divider()

    # ==========================================================================
    # DASHBOARD 1: KPIs E QUALIDADE DO MODELO DE MACHINE LEARNING
    # ==========================================================================
    st.subheader("1. Métricas de Performance e Acurácia do Modelo")
    st.caption(
        "**Descrição:** Este painel apresenta os indicadores financeiros do período selecionado e a confiabilidade "
        "matemática do algoritmo. O **R² (Coeficiente de Determinação)** indica o quão bem a reta explica os dados "
        "(1.00 = ajuste perfeito), enquanto o **MAE** mostra o erro médio absoluto em unidades de venda."
    )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    total_vendas_periodo = df_filtrado['vendas'].sum()
    media_vendas_periodo = df_filtrado['vendas'].mean()
    proxima_venda = df_previsao['vendas_previstas'].iloc[0]

    kpi1.metric("Total de Vendas (Período)", f"R$ {total_vendas_periodo:,.2f}")
    kpi2.metric("Média Mensal (Período)", f"R$ {media_vendas_periodo:,.2f}")
    kpi3.metric(f"Previsão Mês {int(df_previsao['mes'].iloc[0])}", f"R$ {proxima_venda:,.2f}", delta=f"+R$ {metricas['coeficiente']:,.2f}/mês")
    kpi4.metric("Acurácia do Modelo (R²)", f"{metricas['r2']:.2%}", help=f"Erro Médio Absoluto (MAE): {metricas['mae']:.2f}")

    st.divider()

    # ==========================================================================
    # DASHBOARD 2: PROJEÇÃO TEMPORAL (HISTÓRICO VS PREVISÃO)
    # ==========================================================================
    st.subheader("2. Curva de Tendência e Projeção Futura")
    st.caption(
        "**Descrição:** Visualização comparativa entre o histórico real filtrado (linha sólida azul) e a projeção "
        "gerada pelo modelo de Inteligência Artificial para os próximos meses (linha tracejada laranja). "
        "Permite identificar visualmente a velocidade de crescimento das receitas."
    )

    fig_projecao = go.Figure()

    # Dados Históricos
    fig_projecao.add_trace(go.Scatter(
        x=df_filtrado['mes'],
        y=df_filtrado['vendas'],
        mode='lines+markers',
        name='Vendas Reais (Histórico)',
        line=dict(color='#1f77b4', width=3),
        marker=dict(size=8)
    ))

    # Dados Previstos
    fig_projecao.add_trace(go.Scatter(
        x=df_previsao['mes'],
        y=df_previsao['vendas_previstas'],
        mode='lines+markers',
        name='Previsão (Scikit-Learn)',
        line=dict(color='#ff7f0e', width=3, dash='dash'),
        marker=dict(size=8, symbol='diamond')
    ))

    fig_projecao.update_layout(
        xaxis_title="Mês de Referência",
        yaxis_title="Volume de Vendas",
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_projecao, use_container_width=True)

    # ==========================================================================
    # DASHBOARD 3: ANÁLISE DE CRESCIMENTO E DADOS TABULARES
    # ==========================================================================
    col_dash3, col_dash4 = st.columns([3, 2])

    with col_dash3:
        st.subheader("3. Variação Percentual Mensal (MoM)")
        st.caption(
            "**Descrição:** Mede a taxa de crescimento percentual de um mês em relação ao mês imediatamente anterior (*Month-over-Month*). "
            "Útil para detectar desacelerações mesmo quando o volume total continua subindo."
        )

        df_filtrado = df_filtrado.copy()
        df_filtrado['crescimento_pct'] = df_filtrado['vendas'].pct_change() * 100

        fig_bar = px.bar(
            df_filtrado.dropna(),
            x='mes',
            y='crescimento_pct',
            labels={'mes': 'Mês', 'crescimento_pct': 'Crescimento (%)'},
            text_auto='.1f',
            color_discrete_sequence=['#2ca02c']
        )
        fig_bar.update_layout(template="plotly_white")
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_dash4:
        st.subheader("4. Tabela de Projeções")
        st.caption(
            "**Descrição:** Detalhamento numérico das previsões geradas pelo modelo com seus respectivos *timestamps* estimados."
        )

        base_dt = datetime.combine(data_base, time(0, 0, 0, 0))
        ts_futuros = [
            pd.Timestamp(base_dt) + pd.DateOffset(months=int(m) - 1)
            for m in df_previsao['mes']
        ]

        df_exibicao = pd.DataFrame({
            'Mês': df_previsao['mes'],
            'Timestamp Estimado': [formatar_ms(ts) for ts in ts_futuros],
            'Venda Prevista': df_previsao['vendas_previstas']
        })

        st.dataframe(
            df_exibicao.style.format({'Venda Prevista': 'R$ {:,.2f}'}),
            use_container_width=True,
            hide_index=True
        )

if __name__ == "__main__":
    main()