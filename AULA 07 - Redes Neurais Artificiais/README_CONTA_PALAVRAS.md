# Análise de Frequência de Palavras em Avaliações de Clientes

Aplicação web interna, feita em **Streamlit**, que identifica as palavras e expressões mais frequentes em avaliações de clientes e resume a "saúde" do vocabulário (sentimento positivo ou negativo) para apoiar a análise de padrões de comportamento.

O projeto é um arquivo único (`app.py`) e não usa banco de dados: tudo fica na memória da sessão.

## Funcionalidades

- **Upload de arquivo** (CSV ou TXT) com várias frases. A contagem é acumulada.
- **Digitação de frases avulsas**, que somam na mesma contagem do arquivo.
- **Ranking das N palavras mais frequentes** (padrão: 10), com tabela, gráfico de barras e download da lista completa em CSV.
- **Stemming (NLTK Snowball, português):** agrupa variações da mesma palavra ("entrega", "entregas", "entregou") em uma única linha. A coluna "Variações agrupadas" mostra o que foi somado.
- **Bigramas:** pares de palavras vizinhas, sem stopwords (por exemplo, "atendimento rápido"), que dão mais contexto que palavras soltas.
- **Saúde da base (sentimento):** medidor com emojis (😢 ↔ 😄) e índice de 0 a 100, com os termos positivos e negativos que mais influenciam o resultado.
- **Filtros na barra lateral:** tamanho do ranking, stopwords, tamanho mínimo da palavra e stemming.

## Requisitos

- Python 3.10 ou superior
- Dependências em `requirements.txt`: `streamlit`, `pandas` e `nltk`

## Execução local

```bash
# (opcional) criar e ativar um ambiente virtual
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

A aplicação abre em `http://localhost:8501`.

## Como usar

1. **Enviar arquivo:** selecione um CSV ou TXT e clique em **Contabilizar arquivo**.
   - No CSV, o app sugere a coluna `texto`; se ela não existir, usa a primeira coluna de texto. Você pode trocar a coluna no seletor.
   - No TXT, cada linha é tratada como uma frase.
2. **Digitar frases:** escreva uma ou mais frases (uma por linha) e clique em **Adicionar à contagem**. Elas continuam somando com o que já foi contabilizado.
3. **Analisar:** consulte as abas **Palavras**, **Expressões (bigramas)** e **Saúde da base**.
4. **Reiniciar:** use **Limpar toda a memória** na barra lateral para zerar tudo.

## Decisões de arquitetura

| Decisão | Motivo |
|---|---|
| Estado em `st.session_state`, sem banco de dados | Atende ao requisito de guardar frases e palavras apenas em memória. |
| Contagem **bruta** guardada; filtros e stemming aplicados só na exibição | Mudar um filtro não exige reprocessar arquivos nem redigitar frases. |
| Assinatura (hash) por arquivo | O Streamlit reexecuta o script a cada interação. Sem isso, o mesmo arquivo poderia ser contado duas vezes. |
| URLs e e-mails removidos antes da tokenização | Evita que pedaços de links ("http", "xyz") poluam o ranking. |
| Bigramas formados **depois** de remover stopwords | "atendimento foi rápido" gera "atendimento rápido", em vez de pares como "de a" ou "que o". |
| Sentimento por léxico (dicionário de palavras) | Leve, explicável e sem download de modelo. Dá para auditar por que a base saiu boa ou ruim. |
| Snowball em vez de RSLP ou spaCy | É baseado em regras e não exige corpus nem modelo, o que mantém o deploy leve. |

## Como o índice de saúde é calculado

O índice é a porcentagem de ocorrências positivas entre todas as ocorrências de sentimento identificadas (50 significa equilíbrio).

| Índice | Emoji | Leitura |
|---|---|---|
| 70 ou mais | 😄 | Saudável: predominam termos positivos |
| 55 a 70 | 🙂 | Levemente positiva |
| 45 a 55 | 😐 | Equilibrada |
| 30 a 45 | 🙁 | Levemente negativa |
| abaixo de 30 | 😢 | Crítica: predominam termos negativos |

Regras aplicadas:

- **Negação:** "não gostei", "não recomendo" e "sem problema" invertem a polaridade (janela de 2 palavras anteriores).
- **Saudações:** "bom dia", "boa tarde" e "boa noite" não contam como sentimento.
- **Radicais ambíguos:** radicais que aparecem nos dois lados do léxico são descartados.
- **Amostra pequena:** com menos de 10 ocorrências de sentimento, o app exibe um aviso de cautela.

## Limitações

- O sentimento mede o **tom do vocabulário, não a intenção** da mensagem. Textos de golpe podem usar palavras positivas ("parabéns", "fácil") e resultar em um índice alto.
- O léxico embutido é um ponto de partida. Para melhores resultados, amplie as listas `LEXICO_POSITIVO` e `LEXICO_NEGATIVO` com o vocabulário real das avaliações da empresa.
- O stemming corta por regra e pode juntar palavras de sentidos diferentes ou separar variações da mesma palavra.
- Cada sessão tem sua própria contagem. Os dados são perdidos ao recarregar a página ou reiniciar o servidor.

## Deploy no Render

1. Suba `app.py`, `requirements.txt` e este `README.md` no GitHub.
2. No Render, crie um **Web Service** (Python) apontando para o repositório.
3. Configure:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
4. Confirme que a versão do Python do serviço é 3.10 ou superior.

## Estrutura do projeto

```
.
├── app.py             # aplicação completa (lógica de NLP + interface)
├── requirements.txt   # dependências para instalação local e no servidor
└── README.md
```