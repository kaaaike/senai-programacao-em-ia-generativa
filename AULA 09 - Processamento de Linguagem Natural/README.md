# Detector de Objetos com YOLO26 (CPU) — Interface Streamlit

Aplicação em Python com interface web (Streamlit) que detecta pessoas e objetos usando o modelo **YOLO26** (Ultralytics), rodando inteiramente em **CPU**, com validação por regras de **objeto obrigatório** e **objeto proibido** (simulação de triagem visual para marketing). Em uma única tela você escolhe a fonte da imagem e ajusta os parâmetros da detecção e das regras enquanto o app está rodando.

## Funcionalidades

- **Três fontes de imagem**, alternadas por botões na tela principal:
  - 📷 **Câmera:** vídeo em tempo real com contador de FPS, contagem de objetos e avaliação de regras ao vivo.
  - 🔗 **URL:** baixa a imagem de um link `http`/`https` (ex.: `https://www.pngkey.com/png/full/421-4219936_seja-nosso-cliente-mexendo-no-celular-png.png`).
  - 📁 **Caminho local:** upload de arquivo (`jpg`, `jpeg`, `png`, `webp`) direto do computador via `st.file_uploader`.
- **Validação por regras (obrigatório / proibido):**
  - **Objeto obrigatório:** aprova se cada classe selecionada aparecer pelo menos 1 vez (`qtd >= 1`).
  - **Objeto proibido:** aprova se cada classe selecionada não for detectada (`qtd == 0`).
  - Todas as detecções continuam sendo desenhadas e contabilizadas mesmo com regras ativas.
- **Parâmetros ajustáveis em tempo de execução**, na barra lateral: modelo, confiança mínima, resolução de inferência, espessura da linha, exibição de rótulo/confiança, objeto obrigatório e objeto proibido.
- Contagem de objetos por classe.
- Modo imagem: botão para **baixar** o resultado e botão para **salvar** `<nome>_detectado.jpg` na pasta onde o app foi iniciado.
- Modo câmera: botão para **salvar um print** do último quadro (`camera_AAAAMMDD_HHMMSS.jpg`) na pasta do app.
- Tratamento de erros para arquivo vazio/inválido, falha de download, câmera indisponível ou sem quadros e falha ao carregar o modelo.

## Requisitos

- Python **3.10 ou superior** (desenvolvido em Python 3.13, no Windows)
- Câmera conectada (somente para o modo câmera em ambiente local)
- Conexão com a internet na primeira execução e ao escolher um modelo pela primeira vez, para baixar os pesos (ficam em cache depois disso)

Dependências:

| Pacote | Uso |
|---|---|
| `streamlit` | Interface web (usa `st.toggle`, `st.file_uploader` e `st.session_state`) |
| `ultralytics` | Modelo YOLO26 e inferência (`MAX_DETECCOES = 50`, `device="cpu"`) |
| `opencv-python` / `opencv-python-headless` | Decodificação/codificação JPEG, captura da câmera e desenho |
| `requests` | Download de imagens por URL |
| `numpy` | Manipulação dos arrays de imagem |

## Instalação

Recomenda-se usar um ambiente virtual.

```powershell
# 1. Criar e ativar o ambiente virtual (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Instalar as dependências
pip install -U streamlit ultralytics opencv-python requests numpy
```

> O `-U` no `ultralytics` é importante: o YOLO26 só está disponível em versões recentes do pacote. Em ambientes de servidor sem interface gráfica (como o Render), utilize `opencv-python-headless` no `requirements.txt` no lugar de `opencv-python`.

## Como executar

```powershell
streamlit run app_streamlit.py
```

O navegador abre em `http://localhost:8501`. Para encerrar, use `Ctrl+C` no terminal.

## Como usar

### 📷 Câmera

1. Escolha **Câmera** na parte superior (usa sempre o índice `0`).
2. Ative o interruptor **Ligar câmera**.
3. Ajuste os parâmetros e regras na barra lateral; eles passam a valer imediatamente.
4. Use **📸 Salvar print na pasta do app** para guardar o último quadro.
5. Desative o interruptor (ou troque de fonte) para liberar a câmera.

### 🔗 URL e 📁 Caminho local

1. Escolha **URL** (ex.: `https://www.pngkey.com/png/full/421-4219936_seja-nosso-cliente-mexendo-no-celular-png.png`) ou **Caminho local** (selecione um arquivo no computador) e clique em **Carregar e detectar**.
2. Ajuste os parâmetros e regras: a imagem **não é baixada nem lida de novo**; só a detecção e a validação são refeitas.
3. Veja o veredito (`APROVADO` / `REPROVADO`) abaixo da imagem e use **⬇️ Baixar imagem** ou **💾 Salvar na pasta do app** para guardar o resultado.

## Parâmetros da barra lateral

| Controle | Padrão | Efeito |
|---|---|---|
| Modelo | `yolo26n.pt` | `n` é o mais rápido e econômico em CPU/RAM; `s` e `m` tendem a ser mais precisos e mais lentos. Baixado na primeira escolha |
| Confiança mínima | `0.20` | Baixa = mais detecções (e mais falsos positivos). Alta = só as mais certas |
| Resolução de inferência | `640` (imagem) / `480` (câmera) | Menor = mais rápido e menos RAM. Maior = enxerga objetos menores. Cada modo lembra do seu valor |
| Espessura da linha | `1` | Espessura das caixas desenhadas (1 a 6) |
| Mostrar confiança no rótulo | ligado | Desligue para deixar só o nome da classe |
| Mostrar rótulos | ligado | Desligue para ver só as caixas |
| Objeto obrigatório | vazio (nenhum) | Exige ao menos 1 ocorrência de cada classe escolhida para aprovar |
| Objeto proibido | vazio (nenhum) | Exige 0 ocorrências de cada classe escolhida para aprovar |

## Como funciona

O Streamlit **reexecuta o script inteiro a cada interação** com um widget. O código foi organizado em torno disso:

```text
radio (fonte) ─► painel_lateral() ─► modelo + Parametros
                                        │
         ┌──────────────────────────────┼───────────────────────────────┐
         ▼                              ▼                               ▼
   modo_camera()                 modo_url()                    modo_arquivo_local()
   loop: frame ─► detectar()     carrega 1x ─► session_state   carrega 1x ─► session_state
   + avaliar_regras()            a cada ajuste: detectar()     a cada ajuste: detectar()
   ─► st.empty()                 + avaliar_regras()            + avaliar_regras()
```

Decisões de projeto:

- **`@st.cache_resource` no modelo:** mantém o YOLO na memória entre as reexecuções. Sem isso, cada movimento de slider recarregaria o modelo do disco.
- **`session_state` para a imagem e a câmera:** guarda a imagem carregada (`imagem_url` / `imagem_caminho`) e mantém o `VideoCapture` (`camera_cap`) entre reexecuções, liberando-o ao desligar o toggle ou trocar de fonte.
- **`st.radio` em vez de `st.tabs`:** as abas executam o código de todas as abas a cada reexecução, e o loop da câmera bloquearia as demais.
- **`st.empty()` na câmera:** cada quadro substitui o anterior no mesmo lugar da tela, com atualização de FPS, status e validação de regras.
- **`MAX_DETECCOES = 50` e `device="cpu"`:** limita o número máximo de detecções por inferência e fixa a execução em CPU, ajudando na estabilidade e no controle de memória.
- **`dataclass Parametros`:** agrupa tudo o que o usuário ajusta, evitando passar vários argumentos soltos entre as funções.
- **`cv2.imdecode` + `Path.write_bytes`:** lê bytes em memória (upload e URL) e grava em disco de forma compatível com caminhos com acentos no Windows.
- **`cv2.CAP_DSHOW` no Windows:** abre a câmera mais rápido que o backend padrão.

## Limitações

- **A câmera é a da máquina que executa o Streamlit.** Funciona localmente com webcam disponível. Em servidores na nuvem sem webcam física (ex.: Render), o modo câmera não encontrará dispositivo de vídeo local.
- **Regras baseadas apenas em contagem de classes do modelo.** As regras checam presença (`>= 1`) ou ausência (`== 0`) das classes reconhecidas pelo modelo; não avaliam posição na tela, proporção, marca específica ou texto promocional.
- **Vocabulário fechado do modelo.** O YOLO26 é treinado no conjunto **COCO (80 classes)**; classes fora desse conjunto não são detectadas independentemente do limiar de confiança.
- **O desempenho (FPS e memória) depende da CPU e da RAM.** Modelos maiores (`yolo26s.pt`, `yolo26m.pt`) e resoluções altas (`960`, `1280`) consomem mais tempo e memória.

## Solução de problemas

| Sintoma | Causa provável | O que fazer |
|---|---|---|
| `Não foi possível abrir a câmera` | Câmera em uso por outro app ou indisponível no ambiente | Feche Teams/Zoom/navegador; teste em ambiente local com câmera disponível |
| `A câmera parou de entregar quadros` | Falhas consecutivas de leitura (`FALHAS_LEITURA_MAX = 30`) | Desligue e ligue o interruptor **Ligar câmera** novamente |
| Erro ao carregar o modelo na barra lateral | `ultralytics` desatualizado ou sem internet | `pip install -U ultralytics` e confira a conexão |
| Nada aparece no modo câmera | Interruptor desligado | Ative **Ligar câmera** |
| `Selecione um arquivo de imagem...` ou URL inválida | Nenhum arquivo enviado ou link fora de `http`/`https` | Selecione um arquivo (`jpg`, `jpeg`, `png`, `webp`) ou informe URL `http://`/`https://` |
| `Erro ao baixar a imagem` (ex.: HTTP 403) | O servidor bloqueia downloads automáticos ou expirou | Baixe a imagem manualmente e use **Caminho local** |
| FPS baixo ou consumo alto de memória | Modelo grande ou resolução alta em CPU | Use `yolo26n.pt` e reduza a resolução para `320` ou `480` |
| Peça reprovada inesperadamente | Classe proibida apareceu ou obrigatória não atingiu confiança | Ajuste **Confiança mínima** ou revise **Objeto obrigatório** e **Objeto proibido** |
| Imagem com muita poluição visual | Muitas caixas e rótulos | Reduza a espessura, desligue **Mostrar confiança**/**Mostrar rótulos** ou suba a confiança |

## Próximos passos

- Adicionar quantidade mínima/máxima por classe nas regras de validação.
- Treinar ou usar modelos especializados para demandas de marketing (ex.: logos, embalagens, banners ou elementos de marca).
- Adaptar captura de vídeo para navegador em nuvem (ex.: `streamlit-webrtc` ou `st.camera_input`).
- Separar a lógica de detecção e regras em módulos independentes com testes automatizados.

## Estrutura do projeto

```text
.
├── app_streamlit.py   # interface Streamlit, detecção e validação por regras (arquivo único)
├── requirements.txt   # dependências do projeto
└── README.md
```

## Licença e créditos

- Modelo e biblioteca: [Ultralytics](https://docs.ultralytics.com), distribuídos sob **AGPL-3.0**. Se você distribuir ou comercializar um produto baseado neles, confira as obrigações dessa licença (ou a licença Enterprise da Ultralytics).
- Interface: [Streamlit](https://streamlit.io).
- Processamento de imagem e vídeo: [OpenCV](https://opencv.org).