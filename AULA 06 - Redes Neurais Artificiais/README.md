# 🛡️ Verificador de Spam e Phishing

Aplicação web interna para identificar se uma mensagem de e-mail é **spam / possível phishing** ou **legítima**. O usuário cola o texto da mensagem, e a aplicação devolve o veredito, a probabilidade e os **motivos** que levaram àquele resultado.

Desenvolvida em **Python**, com **Streamlit** (interface web) e **TensorFlow/Keras** (classificação de texto), em um único arquivo (`app_anti_phishing.py`).

---

## Sumário

- [Visão geral](#visão-geral)
- [Funcionalidades](#funcionalidades)
- [Como a aplicação decide](#como-a-aplicação-decide)
- [Sensibilidade (limiar de spam)](#sensibilidade-limiar-de-spam)
- [Base de treino](#base-de-treino)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Executar localmente](#executar-localmente)
- [Publicar no GitHub](#publicar-no-github)
- [Deploy no Render](#deploy-no-render)
- [Como usar](#como-usar)
- [Perguntas frequentes](#perguntas-frequentes)
- [Limitações conhecidas](#limitações-conhecidas)
- [Boas práticas de segurança e privacidade](#boas-práticas-de-segurança-e-privacidade)
- [Roadmap](#roadmap)

---

## Visão geral

| Item | Definição |
|---|---|
| **Objetivo** | Identificar mensagens de e-mail que são spam ou tentativa de phishing |
| **Público** | Funcionários da empresa (uso interno) |
| **Interface** | Aplicação web com Streamlit |
| **Tom** | Nível empresarial |
| **Modelo** | Rede neural de classificação de texto (TensorFlow/Keras) |
| **Hospedagem** | Render (serviço web Python) |
| **Código** | Um único arquivo (`app_anti_phishing.py`) + `requirements.txt` |

---

## Funcionalidades

- **Campo de texto** para colar a mensagem a ser analisada.
- **Veredito em três níveis:** spam / possível phishing, inconclusivo (revisão humana) ou aparentemente legítima.
- **Probabilidade de spam** exibida em barra de progresso.
- **Indicadores explicáveis:** lista dos sinais de risco encontrados (links, urgência, pedido de credenciais etc.).
- **Sensibilidade ajustável** por controle deslizante na barra lateral.
- **Upload opcional de CSV** para treinar o modelo com mensagens próprias da empresa (Aceita apenas um arquivo).
- **Modo demonstração:** funciona sem nenhum arquivo, usando uma base semente embutida no código.

---

## Como a aplicação decide

O resultado combina duas camadas complementares.

### 1. Modelo de rede neural (o "quanto")

Rede Keras que recebe o **texto bruto** e devolve a probabilidade de a mensagem ser spam:

```
Texto bruto
   → TextVectorization (vocabulário aprendido no treino)
   → Embedding (32 dimensões)
   → GlobalAveragePooling1D
   → Dense (16, ReLU) → Dropout (0,3)
   → Dense (1, sigmoid)  →  probabilidade de spam (0 a 1)
```

Decisões de projeto:

- O `TextVectorization` fica **dentro do modelo**, então a inferência recebe texto cru e não há pré-processamento duplicado entre treino e uso.
- O vocabulário é aprendido **apenas no conjunto de treino**, para não vazar informação da validação.
- O `Dropout` ajuda a controlar overfitting, que é o risco real em bases pequenas.
- O treino é cacheado com `st.cache_resource`, porque o Streamlit reexecuta o script inteiro a cada interação.

### 2. Regras explicáveis (o "porquê")

Uma camada de regras analisa o texto e lista os sinais de risco encontrados:

| Indicador | Exemplos |
|---|---|
| Presença de links | `http://...`, `www...` |
| Link encurtado | `bit.ly`, `tinyurl`, `t.co`, `cutt.ly` |
| Domínio suspeito | `.top`, `.xyz`, `.click`, `.zip`, `.tk` |
| Urgência ou ameaça | "urgente", "bloqueada", "expira", "24 horas" |
| Pedido de credenciais | "senha", "CPF", "cartão", "código de segurança" |
| Formatação agressiva | muitas exclamações ou excesso de maiúsculas |

Em ambiente corporativo, um veredito sem explicação é pouco útil. As regras mostram ao funcionário **por que** a mensagem é suspeita e funcionam mesmo quando o modelo está pouco treinado.

---

## Sensibilidade (limiar de spam)

O modelo devolve uma **probabilidade de 0 a 100%**. A sensibilidade define a partir de qual valor a mensagem é tratada como spam. O limiar cria três faixas, com margem de 15 pontos percentuais:

| Faixa | Condição | Resultado |
|---|---|---|
| Spam | probabilidade ≥ limiar + 0,15 | 🚨 Spam / possível phishing |
| Inconclusivo | limiar − 0,15 ≤ probabilidade < limiar + 0,15 | ⚠️ Encaminhar para revisão |
| Legítima | probabilidade < limiar − 0,15 | ✅ Aparentemente legítima |

Exemplos de faixas:

| Limiar | Spam a partir de | Inconclusivo | Legítima abaixo de |
|---|---|---|---|
| 0,30 (rigoroso) | 45% | 15% a 45% | 15% |
| 0,50 (padrão) | 65% | 35% a 65% | 35% |
| 0,80 (permissivo) | 95% | 65% a 95% | 65% |

**Regra extra:** se o modelo considerar a mensagem segura (abaixo do limiar), mas houver **3 ou mais indicadores de risco**, a aplicação alerta para revisão manual.

**Trade-off:**

- **Limiar menor:** mais alertas e mais falsos positivos (e-mails legítimos marcados como suspeitos).
- **Limiar maior:** menos alertas e mais falsos negativos (golpes que passam).

Em contexto anti-phishing, o falso negativo costuma custar mais. Uma faixa inicial razoável é **0,35 a 0,45**, ajustada depois de observar o uso com e-mails reais.

> A probabilidade do modelo não é calibrada. Com bases pequenas, os valores tendem a ser extremos (por exemplo, 3% ou 97%), e o controle de sensibilidade só mostra diferença perceptível com mais dados reais.

---

## Base de treino

### Sem upload (modo demonstração)

Se nenhum arquivo for enviado, a aplicação usa uma **base semente embutida** no código: 48 mensagens (24 spam e 24 legítimas). Serve para demonstrar o fluxo e testar o deploy. A barra lateral exibe um aviso de modelo de demonstração.

### Com upload de CSV

O CSV enviado na barra lateral **substitui** a base semente e o modelo é treinado novamente.

**Formato obrigatório:**

| Coluna | Descrição | Valores aceitos |
|---|---|---|
| `texto` | Conteúdo da mensagem | qualquer texto |
| `rotulo` | Classe da mensagem | `spam`, `phishing`, `1` / `ham`, `legitima`, `legítima`, `0` |

Exemplo:

```csv
texto,rotulo
"URGENTE: sua conta foi bloqueada. Clique em http://bit.ly/x e informe sua senha",spam
"Segue em anexo o relatório mensal de vendas para sua revisão",ham
```

**Validações aplicadas:**

- As colunas `texto` e `rotulo` devem existir.
- Linhas vazias ou com rótulo desconhecido são descartadas.
- São exigidas **ao menos 40 linhas** e **as duas classes** presentes.
- Se o CSV for inválido, a aplicação mostra o motivo e volta para a base semente, em vez de quebrar.

### Arquivo de exemplo incluído

O arquivo `base_treino_spam.csv` acompanha o projeto: **120 mensagens** (60 spam e 60 legítimas), em português e com algumas em inglês.

- **Spam e phishing:** golpes bancários, Pix, CPF e Receita Federal, falsas entregas e multas, TI corporativa e Office 365, prêmios, promoções e investimentos fraudulentos.
- **Legítimas:** rotina de uma empresa de marketing (campanhas, briefings, reuniões, relatórios, faturas, RH).
- **Casos difíceis de propósito:** mensagens legítimas com link, com as palavras "senha" ou "login" e com urgência, para o modelo não associar uma palavra isolada a spam.

> A base de exemplo é **sintética**. Para uso real, treine com mensagens reais da empresa, no mesmo formato.

---

## Estrutura do projeto

```
.
├── app.py                  # aplicação completa (dados, modelo, regras e interface)
├── requirements.txt        # dependências para instalação local e no Render
├── base_treino_spam.csv    # base de exemplo para upload (opcional)
├── .gitignore
└── README.md
```

Dentro do `app.py`, o código é organizado em camadas, como um MVC enxuto:

| Camada | Responsabilidade |
|---|---|
| **Dados** | Base semente e leitura/validação do CSV |
| **Modelo** | Construção, treino e inferência da rede Keras |
| **Regras** | Indicadores explicáveis de phishing |
| **Interface** | Telas e interação com o Streamlit |

---

## Executar localmente

**Pré-requisito:** Python **3.10 a 3.12**. O TensorFlow 2.16 não suporta o Python 3.13.

```bash
# 1. Criar e ativar o ambiente virtual
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Instalar as dependências
pip install -r requirements.txt

# 3. Executar
streamlit run app.py
```

A aplicação abre em `http://localhost:8501`.

### `requirements.txt`

```
streamlit==1.39.0
tensorflow-cpu==2.16.2
numpy==1.26.4
pandas==2.2.2
```

Usa-se `tensorflow-cpu` porque servidores de nuvem não têm GPU. O pacote é bem menor que o `tensorflow` completo, o que reduz tempo de build e consumo de memória.

---

## Publicar no GitHub

```bash
git init
printf ".venv/\n__pycache__/\n" > .gitignore
git add app.py requirements.txt base_treino_spam.csv README.md .gitignore
git commit -m "feat: verificador de spam e phishing com Streamlit e TensorFlow"
git branch -M main
git remote add origin https://github.com/SEU_USUARIO/SEU_REPO.git
git push -u origin main
```

> ⚠️ Se, no futuro, o CSV de treino contiver **mensagens reais** da empresa, **não o publique em repositório público**. Veja [Boas práticas de segurança e privacidade](#boas-práticas-de-segurança-e-privacidade).

---

## Deploy no Render

1. No Render, crie um **New → Web Service** e conecte o repositório do GitHub.
2. Configure:

| Campo | Valor |
|---|---|
| **Runtime** | Python 3 |
| **Build Command** | `pip install -r requirements.txt` |
| **Start Command** | `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true` |
| **Variável de ambiente** | `PYTHON_VERSION` = `3.11.9` |

3. Clique em **Create Web Service** e aguarde o build.

**Atenção à memória:** o plano gratuito do Render tem 512 MB, e o TensorFlow pode estourar esse limite. Se o deploy falhar com *Out of memory*, use o plano Starter.

**Comportamento do upload em produção:** o CSV enviado pela barra lateral vale **apenas para a sessão** de quem o enviou, e o servidor pode reiniciar. Para o app sempre abrir treinado com um CSV, uma opção é incluir o arquivo no repositório e fazer o app carregá-lo por padrão quando existir.

---

## Como usar

A aplicação tem **duas etapas independentes**:

| Etapa | Onde | Para quê |
|---|---|---|
| **Treino** | Upload do CSV (barra lateral) | Ensinar o modelo o que é spam e o que não é. Feito uma vez. |
| **Análise** | Caixa de texto (tela principal) | Verificar uma mensagem nova. Feito a cada e-mail suspeito. |

**Passo a passo:**

1. (Opcional) Envie o `base_treino_spam.csv` na barra lateral.
2. Ajuste a **sensibilidade**, se necessário.
3. Cole o texto do e-mail na caixa **Mensagem**.
4. Clique em **Analisar mensagem**.
5. Leia o veredito, a probabilidade e os indicadores encontrados.

### Exemplos para teste

Use mensagens **diferentes** das do CSV. Se você colar linhas que o modelo já viu no treino, ele acerta quase sempre, e isso não prova nada sobre mensagens novas.

**Spam esperado:**
```
Seu acesso ao sistema será bloqueado hoje. Confirme sua senha em http://acesso-rapido.top para continuar.
```

**Legítima esperada:**
```
Oi Carlos, segue o relatório de leads da semana. Podemos revisar na reunião de amanhã às 10h?
```

**Caso com vários indicadores:**
```
URGENTE!!! Você ganhou um prêmio. Clique agora em http://bit.ly/premio e informe seu CPF e senha.
```

---

## Perguntas frequentes

**O que colo na caixa de texto se já enviei o CSV?**
O texto de um e-mail novo que você quer verificar. O CSV serve só para o treino e não é consultado na análise.

**A aplicação funciona sem enviar nenhum arquivo?**
Sim. Ela usa a base semente embutida (48 mensagens). Funciona para demonstração, mas com menos vocabulário e menos casos difíceis. Mensagens com palavras desconhecidas tendem a cair na faixa inconclusiva. Os indicadores de risco funcionam igual nos dois modos, porque são regras fixas.

**Por que o app diz "inconclusivo"?**
A probabilidade ficou perto do limiar. Nesse caso o app não finge certeza e orienta encaminhar a mensagem para revisão da Segurança da Informação.

**O modelo é confiável?**
Ele é uma **ferramenta de apoio à decisão**, não um substituto da análise humana. A confiabilidade depende diretamente da qualidade e do volume dos dados de treino.

---

## Limitações conhecidas

- **Dados:** a base semente (48 mensagens) e a base de exemplo (120 mensagens) são pequenas e sintéticas. A acurácia de validação exibida usa poucos exemplos (cerca de 10 na semente e 24 no CSV de exemplo), então é apenas **indicativa**, sem valor estatístico.
- **Calibração:** as probabilidades tendem a ser extremas com bases pequenas.
- **Idioma:** o foco é português do Brasil, com cobertura limitada de inglês.
- **Escopo:** analisa apenas o **texto** da mensagem. Não verifica cabeçalhos do e-mail (SPF, DKIM, DMARC), anexos nem a reputação real dos links.
- **Persistência:** o modelo é treinado ao iniciar o servidor e não é salvo em disco.
- **Memória:** o TensorFlow exige recursos que podem ultrapassar o plano gratuito do Render.

---

## Boas práticas de segurança e privacidade

- E-mails reais podem conter **dados pessoais** de clientes e funcionários. Antes de usar mensagens reais no treino, defina quem terá acesso e onde o arquivo ficará guardado.
- **Não publique CSVs com mensagens reais** em repositórios públicos do GitHub.
- Anonimize ou remova dados pessoais (nomes, CPFs, e-mails, telefones) antes de treinar, sempre que possível.
- Em caso de dúvida sobre uma mensagem, acione a área de **Segurança da Informação**. A aplicação é um apoio, não a decisão final.

---

## Roadmap

Evolução incremental sugerida:

1. ✅ Validar o fluxo completo com a base semente e o CSV de exemplo.
2. ⬜ Treinar com **dados reais** da empresa e medir **precisão e recall**.
3. ⬜ Definir o limiar padrão com base no custo de falso negativo versus falso positivo.
4. ⬜ **Persistir o modelo** treinado (`.keras`) para o servidor não retreinar a cada deploy.
5. ⬜ Carregar o CSV padrão do repositório automaticamente na inicialização.
6. ⬜ Registrar as análises (observabilidade) e, se fizer sentido, expor uma **API**.
7. ⬜ Avaliar análise de cabeçalhos do e-mail e de reputação de URLs.

---

## Stack

![Python](https://img.shields.io/badge/Python-3.10--3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.39-red)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%20(CPU)-orange)
![Render](https://img.shields.io/badge/Deploy-Render-46E3B7)
