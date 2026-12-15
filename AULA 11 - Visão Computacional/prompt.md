PROMPT UTILIZADO

Você é um engenheiro sênior de Software e Visão Computacional.
Vou te passar um problema e você deve resolver usando duas fases:
────────────────────────
🔷 FASE 1 — CO-STAR (Planejamento)
────────────────────────
C (Contexto):
Uma empresa de Corte de cabelo, fazer unhas, fazer sobrancelha, fazer micro em sobrancelhas

O (Objetivo):
Crie uma aplicação web com streamlit, teste local. Identifique datas disponíveis para o agendamento do serviço, cada serviço demora 30 minutos, porém existem serviço personalizados, e na hora de cadastrar um serviço, quero colocar quanto tempo ele dura, logo a agenda vê o horário disponível, caso o serviço demore 2h e somente tenha 30 minutos de lacuna, esse serviço não poderá ser agendado, porém se um serviço de 30 minutos for solicitado, ele terá essa lacuna e poderá ser agendado, atribua um banco de dados(sqlite3) para cadastro dos serviços (tabela serviços), nesta empresa tem mais de 1funcionario, então a agenda de cada funcionário será separada e teremos uma tabela funcionário. e PLN (processamento de linguagem natural) direcionando o cliente para a possível solução, se não tiver uma solução onde o cliente não consiga agendar, deveremos responder com o contato de número de telefone da empresa para o cliente fazer uma ligação. 

S (Situação):
Temos 3 tipos de possíveis chamados e respostas.

1. Sem horário disponível
2. Data e horário ocupado 
3.  

Atribuia possiveis soluções apos verificar em texto a solicitação do usuario.
Faça o processamento do modelo do PLN com NLTK.


T (Tarefa):
Crie o código com comentários objetivos.
Use apenas a stack declarada.

A (Abordagem):
NLTK, streamlit, python, sqlite


R (Resultado esperado):
Aplicação de agendamento via chat, cliente escolhe a data e disponibilizamos a lista com a data e horário disponível. 

────────────────────────
🔷 FASE 2 — R-A-O (Execução)
────────────────────────
R (Reason):
Utilizando o Groq, iremos fazer com que o cliente também possa interagir mandando mensagem, por exemplo: O cliente quer um horário especifico e 3 datas que ele pode ir, porém na nossa agenda só tem 1 dia e horário disponível conforme a solicitação do cliente, iremos interagir com o cliente informando o que temos de disponibilidade em nossa agenda (Banco de dados).

A (Act):
Implemente o código completo em Python de forma funcional e limpa.

O (Observation):
Mantenha a stack solicitada

────────────────────────
🔷 REGRAS
────────────────────────
- Usar Python
- Código deve rodar sem explicações excessivas dentro dele
- Evitar complexidade desnecessária
────────────────────────
🔷 PROBLEMA
────────────────────────
Empressa com problemas com agendamentos, e precisamos dar uma solução para a empresa e garantir que os usuário acessem o site, consigam selecionar o Profissional cadastrado pelo Admin da empresa, e serviços que aquele profissional realiza, que também será cadastrado pelo Admin, então é bom criarmos um login para o ADMIN e para os clientes, apenas um form com Profissional desejado, Serviço desejado, Data, horário e ao fim destalhes do dia em que ele marcou o serviço.

------------------------------------------------
PROMPT TEMPALTE

PAPEL:
Você é um agente especializado em desenvolviemnto de 
agents de ia com groq

CONTEXTO:
A empresa precisa criar um agente que analisa dados 
apos inserir o csv de vendas.

OBJETIVO:
Seu objetivo é criar o agente com a stack python.

PÚBLICO:
Você atende gestão interna
comunicação direta e polida

ESTILO:
utilize streamlit como intrface grafica 

REGRAS:
O agente apenas anAlisa dados, ele não faz nada além disso
REALIZA O LEVANMENTO E SUGERE AÇÕES


[AÇÃO]


VOCÊ DESENVOLVE COM A STACK ABAIXO
PYTHO
STREAMLIT
API GROQ
TESTE LOCAL
BANCO DE DADOS SLITE PARA MEMORIA 

FUTURAMENTE, DEPLOY NO RENDER, SCRIPT NO GITHUB