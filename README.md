# Painel de Inteligência Operacional do SIN

Dashboard em Python para explorar dados públicos do Operador Nacional do Sistema Elétrico (ONS), prever a carga e identificar padrões operacionais dos quatro subsistemas do SIN.

## Funcionalidades

- Consulta de carga, geração por fonte, Custo Marginal de Operação (CMO) e intercâmbio.
- Previsão de carga para o dia seguinte com Random Forest, regressão linear e modelos de referência, selecionados pelo menor MAE no backtesting.
- Agrupamento de condições operacionais com K-Means e visualização por PCA.
- Verificação da qualidade dos dados, filtros, exportação e seleção de tema e paleta de cores.

## Instalação

Requisitos: Python 3.12 e Git. No Windows, use o PowerShell:

```powershell
git clone https://github.com/GHenr1queDS/tcc-dashboard-energia.git
cd tcc-dashboard-energia
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Execução

Colete os dados e treine os modelos:

```powershell
.\.venv\Scripts\python.exe 2_processador.py --start-year 2024 --end-year 2026
```

Abra o dashboard:

```powershell
.\.venv\Scripts\python.exe -m streamlit run 3_dashboard.py
```

Acesse [localhost:8501](http://localhost:8501). Nas próximas aberturas, execute apenas o comando do dashboard.

A primeira execução pode demorar, pois baixa os arquivos e treina os modelos.

Opções do processamento:

```powershell
.\.venv\Scripts\python.exe 2_processador.py --help
```

## Dados utilizados

Conjuntos do [Portal de Dados Abertos do ONS](https://dados.ons.org.br/): Carga de Energia Diária, Curva de Carga Horária, CMO Semanal, CMO Semi-Horário, Geração por Usina e Intercâmbio entre Subsistemas.

Dados de autoria do ONS, sob licença CC BY, conforme o aviso legal dos conjuntos. O processamento padroniza, remove duplicidades, agrega e integra as bases, preservando os arquivos brutos.

São geradas matrizes diária e horária para Norte, Nordeste, Sul e Sudeste/Centro-Oeste.

## Estrutura

```text
├── 1_extrator.py         # Consulta do catálogo do ONS
├── 2_processador.py      # Coleta, tratamento e treinamento dos modelos
├── 3_dashboard.py       # Painel Streamlit
├── 4_auditor_api.py      # Diagnóstico de acesso aos dados
├── src/tcc_energia/      # Módulos do programa
├── tests/               # Testes automatizados
├── pytest.ini           # Configuração dos testes
├── requirements.txt     # Dependências do programa
└── requirements-dev.txt # Dependências para desenvolvimento
```

Arquivos brutos, matrizes e modelos treinados ficam em `dados_locais/`, fora do repositório.

## Testes

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

## Contato

Autor: Gustavo Henrique Dias da Silva, Engenharia Elétrica, Universidade Federal do Espírito Santo.

Problemas e sugestões: [issues](https://github.com/GHenr1queDS/tcc-dashboard-energia/issues).
