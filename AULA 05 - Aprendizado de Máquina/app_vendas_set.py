import streamlit as st    # interface grafica 
import pandas as pd       # tratamento de dados
from sklearn.linear_model import LinearRegression # o tipo de treinamento do modelo

st.title("Previsão de Vendas por mês")

# Dados utilizando DataFrame
# dados =  pd.DataFrame({
#     'vendas': [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000],
#     'mes': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
# })

# Dados utilizando a leitura de um CSV
dados = pd.read_csv('vendas.csv')

# Criando e treinando o modelo
modelo_vendas = LinearRegression()
modelo_vendas.fit(dados[['mes']], dados['vendas'])

# Entrada do mês:  1 (Janeiro) a 12 (Dezembro), começando em 7 (Setembro)
mes_vendas = st.slider('Mês', 1, 12, 7)

# Realizando a previsão
faturamento_previsto = modelo_vendas.predict([[mes_vendas]])

# Exibindo o resultado formatado
st.metric('Valor das vendas', f'R$ {faturamento_previsto[0]:,.2f}')