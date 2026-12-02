# 📊 Sales AI — Plataforma de Previsão de Vendas com Streamlit e Scikit-Learn

Aplicação web interativa para ingestão de histórico de vendas em CSV, validação de dados, filtragem temporal com precisão de milissegundos, treinamento de modelo de **Regressão Linear** e visualização de métricas e projeções futuras.

---

## 🎯 Objetivo da Aplicação

Permitir que usuários carreguem um arquivo `.csv` com colunas `vendas` e `mes` para:

* Validar a estrutura e a integridade dos dados antes do processamento.
* Selecionar períodos temporais via **calendário** e **horário com milissegundos** (`00:00:00.000` até `23:59:59.999`).
* Treinar um modelo preditivo de **Regressão Linear** (`scikit-learn`) e projetar vendas futuras.
* Analisar métricas financeiras e de qualidade do modelo em dashboards interativos.
* Identificar falhas de leitura, esquema ou integridade por meio de alertas específicos e logs.

---

## 🗂️ Estrutura do Projeto

```text
sales_predictor_app/
│
├── app_ia_prompt.py      # Código principal da aplicação Streamlit
├── requirements.txt      # Dependências Python do projeto
├── vendas_exemplo.csv    # Arquivo CSV de exemplo (também disponível para download no app)
└── README.md             # Documentação do projeto