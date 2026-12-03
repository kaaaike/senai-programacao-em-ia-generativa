# Simulador de Aprovação de Crédito Bancário — Financiamento de Veículos

Aplicação **Streamlit** (arquivo único) de uso interno por funcionários do banco. O analista informa os dados da proposta de financiamento e a aplicação responde se o crédito foi **aprovado** ou **negado**, mostra o motivo da decisão e, em caso de negativa, sugere ajustes para reenquadrar a proposta na política.

> Modelo treinado com dados sintéticos para fins de simulação. Não substitui a análise de crédito oficial.

## Cenário

Um cliente quer financiar um veículo e precisa saber se o banco liberará o crédito. O funcionário preenche o formulário, a aplicação avalia a proposta e devolve um parecer rastreável.

## Template do projeto

| Item | Definição |
|---|---|
| Estilo | Aplicação Streamlit para web |
| Tom | Nível empresarial |
| Público | Funcionários da empresa |
| Stack | Python, Streamlit e TensorFlow |
| Entrega | Arquivo único, com `requirements.txt` para instalação no servidor em nuvem |

## Dados de entrada

| Campo | Descrição |
|---|---|
| Idade do cliente | Em anos (mínimo 18 no formulário) |
| Renda mensal | Em R$ |
| Valor do veículo | Em R$ |
| Valor da entrada | Em R$ |
| Prazo | De 12 a 60 meses, em passos de 6 |
| Valor da parcela desejada | Em R$ |

## Regras de negócio

Todas as regras ficam centralizadas na classe `PoliticaCredito` (dataclass imutável) do código. Alterar um parâmetro ali altera a política em todo o sistema, e o modelo é retreinado na próxima execução.

| # | Regra | Critério | Parâmetro |
|---|---|---|---|
| 1 | Idade | Entre 18 e 75 anos | `idade_min`, `idade_max` |
| 2 | Renda mínima | Renda mensal de, no mínimo, R$ 1.621,00 (1 salário mínimo; ajustar conforme o ano vigente) | `renda_minima` |
| 3 | Comprometimento de renda | Parcela de até 30% da renda mensal | `comprometimento_max` |
| 4 | Entrada mínima | Entrada de, no mínimo, 5% do valor do veículo | `entrada_min_pct` |
| 5 | Prazo | Entre 12 e 60 meses | `prazo_min`, `prazo_max` |
| 6 | Quitação | `parcela × prazo` deve cobrir o valor financiado (`valor do veículo − entrada`), considerando apenas o principal, sem juros | — |
| 7 | Score | Probabilidade de aprovação estimada pela rede neural de, no mínimo, 50% | `corte_score` |

## Como a decisão é tomada

A decisão tem duas etapas, e **as duas precisam ser atendidas** para aprovar:

1. **Regras duras (1 a 6):** cálculos exatos da política. Funcionam como *guardrail*: impedem aprovar qualquer proposta que viole a política, mesmo que a rede neural erre perto das fronteiras.
2. **Score da rede neural (7):** probabilidade de aprovação estimada pelo modelo, que avalia a proposta como um todo.

```
aprovado = todas as regras duras atendidas  E  score >= 50%
```

Por isso uma proposta pode atender a todas as regras e, mesmo assim, ser negada pelo score, principalmente quando está próxima dos limites (por exemplo, entrada de 5,3% quando o mínimo é 5%). Nesse caso o parecer indica explicitamente que o motivo foi o score.

### O que a tela mostra

- **Parecer:** crédito aprovado ou negado.
- **Motivo da negativa:** lista cada regra não atendida e, quando for o caso, o score abaixo do mínimo.
- **Indicadores:** score (com explicação sobre o papel da rede neural), comprometimento da renda, percentual de entrada e valor financiado.
- **Verificação da análise:** tabela com cada critério (regras 1 a 6 e score) marcado como "Atende" ou "Não atende".
- **Sugestões para reenquadramento:** ações para enquadrar a proposta na política.

### Sugestões geradas

| Situação | Sugestão |
|---|---|
| Entrada abaixo do mínimo | Entrada mínima de 5% do veículo |
| Parcela não quita o financiado | Parcela mínima para quitar no prazo escolhido; se ela ultrapassar 30% da renda, sugere aumentar a entrada ou o prazo, ou escolher um veículo de menor valor |
| Comprometimento acima de 30% | Parcela máxima de 30% da renda e prazo estimado para quitar (sem juros) |
| Todas as regras atendidas, mas score baixo | Ampliar a folga em relação aos limites de entrada e de comprometimento |

## Especificação COSTAR

O prompt COSTAR documenta o contexto de negócio e é exibido na barra lateral da aplicação para transparência da política. Nesta versão ele **não é enviado a um LLM**: é a fonte da verdade legível por humanos das regras que o modelo aprende e que o guardrail aplica.

| Elemento | Descrição |
|---|---|
| **C**ontexto | Banco avalia pedidos de financiamento de veículos de clientes pessoa física, em geral jovens em primeira contratação de crédito |
| **O**bjetivo | Informar se o crédito é aprovado ou negado; em caso de negativa, indicar o motivo e sugerir ajustes que enquadrem a proposta na política |
| **E**stilo | Parecer técnico, objetivo e rastreável: cada decisão lista as regras atendidas e as não atendidas |
| **T**om | Corporativo, neutro e profissional |
| **A**udiência | Funcionários do banco (analistas e atendimento), que comunicam o resultado ao cliente |
| **R**esposta | Decisão, score, tabela de regras, motivos da negativa e sugestões acionáveis |

## Arquitetura

O código é um arquivo único, organizado em camadas (de baixo para cima):

1. **Política:** regras de negócio em um único lugar (dataclass imutável).
2. **COSTAR:** especificação textual da política (documentação viva).
3. **Dados:** geração de dados sintéticos rotulados pela política.
4. **Modelo:** rede neural TensorFlow/Keras treinada uma vez (cache).
5. **Decisão:** modelo (score) + regras duras (guardrail) + sugestões.
6. **UI:** formulário e parecer em Streamlit.

### Modelo de IA

- **Dados:** 20.000 propostas sintéticas geradas com semente fixa (treino reprodutível), rotuladas pela política de crédito. Não há base real de clientes.
- **Entradas (6 features normalizadas):** idade, renda, comprometimento (parcela/renda), percentual de entrada, prazo e cobertura (quanto do valor financiado a soma das parcelas paga).
- **Rede:** `Dense(16, relu)` → `Dense(8, relu)` → `Dense(1, sigmoid)`, com saída na forma de probabilidade de aprovação. Otimizador Adam, 25 épocas.
- **Cache:** o treino ocorre uma única vez por processo do servidor (`@st.cache_resource`). O primeiro carregamento leva alguns segundos.

## Requisitos

- Python 3.11 a 3.13 (TensorFlow 2.20 ou superior é necessário para o Python 3.13)
- Dependências em `requirements.txt`:

```
streamlit>=1.40,<2
tensorflow>=2.20,<2.22
numpy>=1.26
```

## Executar localmente

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app_finan_veiculo.py
```

Em Linux ou macOS, ative o ambiente com `source .venv/bin/activate`.

Recomendações:

- Use sempre `python -m pip` e `python -m streamlit`, para que o pacote seja instalado e executado pelo mesmo Python.
- No Windows, mantenha o projeto em um caminho curto (por exemplo `C:\app\`), pois a instalação do TensorFlow pode falhar com caminhos longos.

## Deploy em nuvem

**Streamlit Community Cloud**

1. Suba `app_finan_veiculo.py` e `requirements.txt` para um repositório no GitHub.
2. Em share.streamlit.io, crie o app apontando para `app_finan_veiculo.py`.
3. Em *Advanced settings*, selecione a mesma versão de Python usada localmente.

**Render (Web Service)**

| Configuração | Valor |
|---|---|
| Build Command | `pip install -r requirements.txt` |
| Start Command | `streamlit run app_finan_veiculo.py --server.port $PORT --server.address 0.0.0.0` |
| Variável de ambiente | `PYTHON_VERSION` com a versão completa desejada (por exemplo `3.13.1`) |

Atenção: o pacote completo do TensorFlow é grande e o plano gratuito do Render tem memória limitada (512 MB), o que pode causar falha por falta de memória.

## Limitações conhecidas

- O modelo é treinado com dados sintéticos e **não representa o risco real** de crédito.
- A regra de quitação considera apenas o principal, **sem juros**.
- O score da rede é menos preciso perto dos limites da política; por isso as regras duras têm a palavra final em caso de violação, e o score pode vetar propostas limítrofes.
- O valor do salário mínimo (regra 2) está fixo no código e deve ser atualizado conforme o ano vigente.
