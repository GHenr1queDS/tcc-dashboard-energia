# Painel de Inteligência Operacional do SIN

Dashboard desenvolvido em Python como Trabalho de Conclusão de Curso de Engenharia Elétrica da UFES. Integra dados públicos do Operador Nacional do Sistema Elétrico (ONS) para explorar os quatro subsistemas do SIN, prever a carga e identificar padrões operacionais.

![Visão geral do painel](PG2/img/painel_visao_geral.png)

## Funcionalidades

- Consulta de carga, geração por fonte, Custo Marginal de Operação (CMO) e intercâmbio.
- Previsão de carga para o dia seguinte com Random Forest, regressão linear e modelos de referência, selecionados pelo menor MAE no backtesting.
- Agrupamento de condições operacionais com K-Means e visualização por PCA.
- Verificação da qualidade dos dados, filtros, exportação e seleção de tema e paleta de cores.

## Instalação

Requisitos: Python 3.12, conexão com a internet para coletar os dados e espaço em disco para os arquivos brutos. Execute os comandos abaixo no PowerShell, dentro da pasta do projeto.

```powershell
git clone https://github.com/GHenr1queDS/tcc-dashboard-energia.git
cd tcc-dashboard-energia
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Execução

Primeiro, colete e processe os dados. Essa etapa também gera as matrizes integradas e os artefatos dos modelos:

```powershell
.\.venv\Scripts\python.exe 2_processador.py --start-year 2024 --end-year 2026
```

Depois, abra o dashboard:

```powershell
.\.venv\Scripts\python.exe -m streamlit run 3_dashboard.py
```

O painel fica disponível em [localhost:8501](http://localhost:8501). Nas próximas aberturas, basta executar o comando do dashboard se os arquivos já tiverem sido gerados.

A primeira execução pode demorar devido ao download dos arquivos e ao treinamento dos modelos. O tempo depende da conexão, do período escolhido e da máquina. Os dados são armazenados em `dados_locais/` e não acompanham o repositório.

Para consultar as opções do processamento:

```powershell
.\.venv\Scripts\python.exe 2_processador.py --help
```

## Dados utilizados

O projeto utiliza seis conjuntos do [Portal de Dados Abertos do ONS](https://dados.ons.org.br/): Carga de Energia Diária, Curva de Carga Horária, CMO Semanal, CMO Semi-Horário, Geração por Usina e Intercâmbio entre Subsistemas.

Os dados são de autoria do ONS e disponibilizados sob licença CC BY, conforme o aviso legal dos conjuntos no portal. Neste projeto, foram realizadas padronização, remoção de duplicidades, agregação e integração das bases. Os arquivos brutos são preservados separadamente.

O processamento integra os registros em matrizes diária e horária para Norte, Nordeste, Sul e Sudeste/Centro-Oeste. A disponibilidade depende dos arquivos publicados pelo ONS.

## Estrutura

```text
├── 1_extrator.py       # Consulta e inspeção do catálogo
├── 2_processador.py    # Coleta, tratamento, integração e modelos
├── 3_dashboard.py     # Interface Streamlit
├── 4_auditor_api.py    # Diagnóstico do acesso aos dados
├── src/tcc_energia/   # Módulos do processamento e das análises
├── tests/             # Testes automatizados
└── dados_locais/      # Dados e artefatos gerados, ignorados pelo Git
```

Os scripts `1_extrator.py` e `4_auditor_api.py` são utilitários de consulta e diagnóstico. A execução principal utiliza os scripts 2 e 3.

## Testes

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

## Documentação e contato

A metodologia, os resultados e as limitações estão nos [arquivos do TCC](PG2/000_MAIN.tex). O painel utiliza dados históricos e tem finalidade acadêmica.

Autor: Gustavo Henrique Dias da Silva, Engenharia Elétrica, Universidade Federal do Espírito Santo.

Para relatar problemas ou sugerir melhorias, abra uma [issue](https://github.com/GHenr1queDS/tcc-dashboard-energia/issues).
