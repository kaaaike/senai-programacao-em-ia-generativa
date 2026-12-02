import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.title("Previsão de Vendas")

# Dados: [Investimento em Marketing] -> Faturamento
dados_vendas = pd.DataFrame({
    'investimento': [100, 200, 300, 400, 500, 600],
    'faturamento': [1200, 2500, 3200, 4800, 5100, 6300]
})

# Criando e treinando o modelo
modelo_vendas = LinearRegression()
modelo_vendas.fit(dados_vendas[['investimento']], dados_vendas['faturamento'])

# Entrada do usuário (de R$ 1 a R$ 1000, começando em R$ 100)
inv_marketing = st.slider('Investimento em Marketing (R$)', 1, 1000, 100)

# Realizando a previsão
faturamento_previsto = modelo_vendas.predict([[inv_marketing]])

# Exibindo o resultado formatado
st.metric('Faturamento Previsto', f'R$ {faturamento_previsto[0]:,.2f}')