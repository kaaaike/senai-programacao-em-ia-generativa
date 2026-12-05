# Análise de sentimentos por palavras-chave

Sistema simples para identificar rapidamente se comentários de clientes são **positivos**, **negativos** ou **neutros**, com base em listas de palavras-chave (português e inglês). Cada análise é gravada em um banco SQLite e exibida em um histórico na própria página.

## Stack

- Python 3.10 ou superior
- Flask
- sqlite3 (biblioteca padrão do Python)
- HTML e CSS (sem JavaScript)

## Estrutura do projeto

```
analise_sentimentos/
├── app.py                 # rotas, classificador e acesso ao banco
├── sentimentos.db         # criado automaticamente na primeira execução
├── templates/
│   └── index.html         # página única (formulário, resultado, histórico)
└── static/
    └── style.css          # estilos
```

> O Flask só encontra os arquivos se as pastas se chamarem exatamente `templates` e `static` e estiverem ao lado do `app.py`. Se aparecer o erro `TemplateNotFound: index.html`, confira essa estrutura.

## Como rodar (localhost)

Sem ambiente virtual, instalando o Flask direto no Python:

```
pip install flask
python app.py
```

Depois abra [http://127.0.0.1:5000](http://127.0.0.1:5000).

Para parar o servidor, use `Ctrl+C` no terminal.

## Como funciona

1. O texto é normalizado (minúsculas e sem acentos), então "ÓTIMO", "otimo" e "ótimo" são a mesma palavra.
2. O texto é quebrado em palavras e cada uma é comparada com os léxicos `POSITIVAS` e `NEGATIVAS`.
3. O rótulo é definido pela contagem de ocorrências:

| Situação | Resultado |
|---|---|
| Mais palavras positivas que negativas | Positivo |
| Mais palavras negativas que positivas | Negativo |
| Nenhuma palavra encontrada ou empate | Neutro |

4. O comentário e o rótulo são gravados no banco e a página mostra o resultado, as palavras que o definiram, os totais e as últimas 50 análises.

### Exemplos

| Comentário | Resultado |
|---|---|
| Atendimento ÓTIMO e entrega rápida! | Positivo |
| Produto péssimo, demorou demais e veio quebrado | Negativo |
| Recebi o pedido na terça | Neutro |
| Gostei do produto mas o suporte é lento | Neutro (empate 1 a 1) |
| Great product, fast delivery | Positivo |

## Banco de dados

Tabela `comentarios`, com 4 colunas:

| Coluna | Tipo | Descrição |
|---|---|---|
| `id` | INTEGER, chave primária | Identificador sequencial |
| `timestamp` | TEXT | Data e hora local da análise (ISO 8601, ex.: `2026-12-05T00:24:47`) |
| `input` | TEXT | Comentário enviado |
| `output` | TEXT | `Positivo`, `Negativo` ou `Neutro` |

Para consultar direto no terminal:

```
python -c "import sqlite3; print(sqlite3.connect('sentimentos.db').execute('SELECT * FROM comentarios ORDER BY id DESC LIMIT 10').fetchall())"
```

Para zerar o histórico, pare o servidor e apague o arquivo `sentimentos.db`. Ele é recriado na próxima execução.

## Rotas

| Método | Rota | O que faz |
|---|---|---|
| GET | `/` | Mostra formulário, totais e histórico. Com `?ultimo=<id>`, destaca o resultado dessa análise |
| POST | `/analisar` | Valida o comentário, classifica, grava e redireciona para `/` |

Validações: comentário vazio ou com mais de 1000 caracteres retorna erro 400 com mensagem na tela.

## Como ampliar o léxico

Edite as listas `POSITIVAS` e `NEGATIVAS` no `app.py`, separando as palavras por espaço. Pode escrever com acentos, pois o léxico é normalizado ao carregar. Uma palavra não pode estar nas duas listas: o app falha na inicialização se isso acontecer, para evitar classificação inconsistente.

## Limitações conhecidas

- **Negação é ignorada.** "Não gostei" conta como positivo, porque "gostei" é uma palavra positiva.
- **Só palavras exatas.** Não há lematização: variações que não estão na lista (por exemplo, "adoramos") não são reconhecidas até serem adicionadas.
- **Sem contexto ou ironia.** "Que ótimo, atrasou de novo" tem uma palavra positiva e uma negativa e vira Neutro.
- **PT e EN no mesmo léxico.** Comentários que misturam os idiomas são somados juntos.
- **Sem autenticação.** Feito para teste em localhost, não para publicação. Para uso real, desative o `debug=True` e use um servidor WSGI.

## Próximos passos possíveis

- Tratar negação simples (inverter a polaridade da palavra seguinte).
- Usar spaCy ou NLTK para lematização e reconhecer variações de uma mesma palavra.
- Criar a classe "Misto" para comentários com palavras dos dois lados.
- Mover o léxico para um arquivo editável pelo time, sem mexer no código.