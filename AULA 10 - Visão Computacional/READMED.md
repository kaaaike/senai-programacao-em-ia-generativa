# 🎧 Suporte por Voz

Aplicação web local que simula um atendimento de suporte técnico por áudio. O cliente fala no microfone, a fala é transcrita e o "celularzinho" responde em bolhas de mensagem, como uma conversa de WhatsApp, guiando o cliente até a solução.

## Funcionalidades

- Transcrição da fala em português com **faster-whisper**, rodando em CPU.
- Detecção automática do fim de cada fala: o atendente responde depois de uma pausa, não a cada trecho fixo.
- Identificação do problema com **PLN (NLTK)** em três tipos de chamado: erro no servidor, erro na rede e erro na requisição.
- Reconhecimento de códigos de erro citados pelo cliente (500, 503, 404 etc.).
- Atendimento passo a passo: se o cliente diz "não funcionou", vem a próxima solução; se as soluções acabam, o chamado é escalado.
- Protocolo enviado ao cliente na primeira mensagem de cada atendimento.
- Chamados e mensagens registrados em **SQLite**.
- Botões para **salvar** o chamado na pasta do projeto e **baixar** a conversa em `.txt`.

## Stack

Python 3.10+ · Streamlit · faster-whisper · NLTK · SQLite3 · NumPy · sounddevice

## Instalação

```bash
pip install -r requirements.txt
```

Na primeira execução o app baixa sozinho as stopwords do NLTK, então é preciso estar com internet nessa vez. Para baixar manualmente antes:

```bash
python -m nltk.downloader stopwords
```

O modelo Whisper (`small`) também é baixado na primeira vez que o microfone é iniciado.

## Como rodar

```bash
streamlit run app_suporte.py
```

1. Clique em **📞 Novo atendimento**. O suporte envia o protocolo e liga o microfone.
2. Descreva o problema falando, por exemplo: *"Estou com erro 503 no servidor e está aparecendo esse código na tela"*.
3. Siga os passos sugeridos e responda *"funcionou"* ou *"não funcionou"*.
4. Use **💾 Salvar chamado** ou **⬇️ Baixar chamado** para guardar a conversa.

## Como funciona

```
Microfone → detecção de fim de fala → faster-whisper → PLN (NLTK)
         → base de conhecimento → resposta no celularzinho → SQLite
```

| Etapa | Descrição |
|---|---|
| Captura | O microfone grava continuamente; o áudio nunca para enquanto o Whisper transcreve. |
| Fim de fala | Silêncio de `PAUSA_SEGUNDOS` depois da voz fecha o turno do cliente. |
| PLN | Texto em minúsculas, sem acentos e sem stopwords, reduzido aos radicais (stemmer Snowball em português). |
| Classificação | 1 ponto por radical em comum com a categoria e 3 pontos por código HTTP citado. Em caso de empate, o atendente pede para o cliente reformular. |
| Acompanhamento | Detecta sucesso ("funcionou", "obrigado") e falha ("não funcionou", "continua") para avançar ou encerrar o chamado. |

## Ensinando novas respostas

A base de conhecimento é o dicionário `BASE_CONHECIMENTO` no topo do `app_suporte.py`. Cada categoria tem:

- `palavras`: termos que o cliente costuma dizer (escritos sem acento).
- `solucoes`: passos oferecidos um de cada vez, do mais simples ao mais custoso.

Os códigos de erro ficam em `CODIGOS_HTTP`.

## Configuração

Constantes no início do `app_suporte.py`:

| Constante | Padrão | Para que serve |
|---|---|---|
| `LIMIAR_VOZ` | `0.012` | Energia mínima para considerar que há voz. Ajuste ao seu microfone. |
| `PAUSA_SEGUNDOS` | `1.2` | Silêncio que marca o fim da fala. |
| `MIN_FALA_SEGUNDOS` | `0.6` | Falas menores que isso são tratadas como ruído. |
| `MAX_FALA_SEGUNDOS` | `20` | Teto de segurança por fala. |
| `MODEL_SIZE` | `"small"` | Tamanho do modelo Whisper. |
| `DEVICE` / `COMPUTE_TYPE` | `"cpu"` / `"int8"` | Para GPU, use `"cuda"` e `"float16"`. |

## Arquivos gerados

```
.
├── app_suporte.py
├── requirements.txt
├── suporte.db        # banco SQLite (criado na 1ª execução)
└── chamados/         # conversas salvas, um .txt por protocolo
```

## Solução de problemas

- **O atendente não reage à minha fala:** reduza `LIMIAR_VOZ`; o microfone pode estar com volume baixo.
- **A fala é cortada no meio:** aumente `PAUSA_SEGUNDOS`.
- **Aparece `erro:` no cabeçalho do celular:** geralmente é microfone indisponível ou permissão negada no sistema.
- **Mudei a classe `Transcriber` ou `SupportSession` e nada mudou:** reinicie o `streamlit run`. O objeto da sessão fica em cache.

## Limitações

- O microfone capturado é o da **máquina que executa o Streamlit**. Para publicar na nuvem seria preciso capturar o áudio pelo navegador.
- A classificação é por palavras-chave: não entende contexto nem negações dentro do problema descrito.
- A sessão é única por processo, pensada para um operador testando localmente.