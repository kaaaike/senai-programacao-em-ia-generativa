import streamlit as st 
import random
import string
import datetime 

st.title("Conversor de F° e C°")

temperatura  = st.number_input('CONVERSOR DE TEMPERATURA')

if st.button('CONVERTER PARA F° PARA C°') and temperatura:
   calculo =  (temperatura * 1.8) + 32
   st.info(calculo)

if st.button('CONVERTER PARA C°PARA F°') and temperatura:
   calculo =  (temperatura - 32) / 1.8
   st.info(calculo)      

st.title("Gerador de Senha Aleatória")

tamanho = st.slider("Tamanho da senha", min_value=6, max_value=32, value=12)
incluir_maiusculas = st.checkbox("Incluir letras maiúsculas (A-Z)", value=True)
incluir_numeros = st.checkbox("Incluir números (0-9)", value=True)
incluir_simbolos = st.checkbox("Incluir símbolos (!@#$...)", value=True)

if st.button("Gerar senha"):
    caracteres = list(string.ascii_lowercase)

    if incluir_maiusculas:
        caracteres.extend(string.ascii_uppercase)
    if incluir_numeros:
        caracteres.extend(string.digits)
    if incluir_simbolos:
        caracteres.extend("!@#$%&*()-_=+")

    senha = "".join(random.choices(caracteres, k=tamanho))
    st.code(senha, language="text")



st.title("Cadastro simples")

nome = st.text_input('Nome: ')
endereco = st.text_input('Endereço: ')
idade  = st.number_input('Idade: ', value = 0)
curso = st.text_input('Curso: ')


if st.button('Cadastrar...'):
   st.info('Dados enviados')


st.title("Contador")
n =  0
# st.write(n)

x =  st.number_input('contador', value = 0)


st.title("Tabuada")
n =  st.number_input('Nº:  ')


for x in range(1,11):
   c = n * x
   st.write(n , 'x', x, '=', c)

st.write('PAR OU IMPAR')

n  =  st.number_input('nº:  ')

if n % 2 == 0:
   st.info('PAR')
else:
   st.info('IMPAR')


st.write('MÉDIA DE NOTAS')

n1 = st.number_input('1 >>')
n2 = st.number_input('2 >>')
n3 = st.number_input('3 >>')

media  = (n1+n2+n3)/3

st.info(media)


st.title("Sorteador de nomes")
nomes = st.text_area("Participantes (um por linha)")

if st.button("Realizar sorteio"):
    participantes = nomes.splitlines()
    dado = random.choices(participantes)
    st.write(dado)
