# Painel de Inteligência Operacional do SIN

Sistema acadêmico desenvolvido como Trabalho de Conclusão de Curso em Engenharia Elétrica para coleta, tratamento, auditoria e análise de dados abertos do Operador Nacional do Sistema Elétrico (ONS).

O projeto integra engenharia de dados, indicadores do sistema elétrico, aprendizado de máquina e visualização interativa. A aplicação permite analisar carga, Custo Marginal de Operação (CMO), composição da geração, rampas de carga, regimes operacionais e previsão de carga para as próximas 24 horas em cada subsistema do Sistema Interligado Nacional (SIN).

> **Escopo:** este é um sistema de apoio à análise e à decisão. Ele não controla o SIN, não substitui ferramentas oficiais do ONS e não deve ser interpretado como um sistema SCADA ou de operação em tempo real.

## Sumário

- [Objetivos](#objetivos)
- [Funcionalidades](#funcionalidades)
- [Arquitetura](#arquitetura)
- [Fontes de dados](#fontes-de-dados)
- [Bibliotecas e requisitos](#bibliotecas-e-requisitos)
- [Instalação no Windows](#instalação-no-windows)
- [Como executar](#como-executar)
- [Estrutura do código](#estrutura-do-código)
- [Arquivos gerados](#arquivos-gerados)
- [Funcionamento do pipeline](#funcionamento-do-pipeline)
- [Previsão de carga D+1](#previsão-de-carga-d1)
- [Clusterização e regimes operacionais](#clusterização-e-regimes-operacionais)
- [Indicadores de engenharia elétrica](#indicadores-de-engenharia-elétrica)
- [Dashboard](#dashboard)
- [Qualidade e rastreabilidade](#qualidade-e-rastreabilidade)
- [Testes](#testes)
- [Solução de problemas](#solução-de-problemas)
- [Limitações](#limitações)

## Objetivos

O programa foi construído para:

1. Localizar e baixar automaticamente os arquivos públicos do ONS.
2. Consolidar dados com diferentes granularidades e datas de publicação.
3. Preservar e identificar dados ausentes sem transformá-los silenciosamente em zero.
4. Produzir indicadores técnicos relacionados à carga e à geração elétrica.
5. Prever a carga horária D+1 sem utilizar informações futuras.
6. Comparar o modelo de Machine Learning com métodos simples de referência.
7. Identificar regimes operacionais por subsistema mediante clusterização.
8. Avaliar quantitativamente a separação e a estabilidade dos clusters.
9. Disponibilizar resultados e relatórios em um dashboard interativo.
10. Garantir rastreabilidade e reprodutibilidade da coleta e dos modelos.

## Funcionalidades

- Consulta automática ao catálogo CKAN do ONS.
- Download com repetição automática em falhas transitórias.
- Cache local dos arquivos brutos por recurso e período.
- Identificação e remoção de recursos duplicados no catálogo.
- Normalização de datas, subsistemas, fontes de geração e valores numéricos.
- Cruzamento temporal de carga e CMO com tolerâncias explícitas.
- Consolidação horária da geração por fonte e subsistema.
- Relatórios de completude, duplicidade, lacunas, valores inválidos e atualização.
- Cálculo de energia, ponta, fator de carga e rampas.
- Identificação robusta de anomalias de rampa e CMO.
- Previsão de carga para as próximas 24 horas.
- Backtesting temporal contra três baselines.
- Intervalo empírico de incerteza de 90%.
- Seleção automática do melhor modelo por subsistema.
- Clusterização regional e nacional com escolha automática de `k`.
- Exportação dos dados filtrados e das previsões em CSV.
- Registro das URLs, datas e hashes SHA-256 das fontes.

## Arquitetura

```text
Portal de Dados Abertos do ONS
             │
             ▼
      API CKAN / metadados
             │
             ▼
   Download e cache dos CSVs
    dados_locais/brutos/
             │
             ▼
      Pipeline ETL em Python
  extração → validação → transformação
             │
             ├─────────────┐
             ▼             ▼
      Matriz macro     Matriz micro
      diária/semanal     horária
             │             │
             │             ├── indicadores elétricos
             │             ├── clusterização
             │             └── previsão D+1
             │
             ▼
     Artefatos analíticos
  métricas, modelos, previsões,
  qualidade e manifesto das fontes
             │
             ▼
       Dashboard Streamlit
```

Uma decisão importante da arquitetura é que os modelos são treinados pelo processador, e não dentro do dashboard. O Streamlit somente lê e apresenta os artefatos já validados. Isso evita retreinamento a cada interação, reduz o tempo de carregamento e separa a camada analítica da camada visual.

## Fontes de dados

O projeto consome seis conjuntos do Portal de Dados Abertos do ONS:

| Uso no projeto | Identificador CKAN | Granularidade principal |
|---|---|---|
| Carga de energia | `carga-energia` | Diária |
| CMO semanal | `cmo-semanal` | Semanal |
| Curva de carga | `curva-carga` | Horária |
| CMO | `cmo-semi-horario` | Semi-horária |
| Geração por usina | `geracao-usina-2` | Horária, publicada em recursos mensais |
| Intercâmbio entre subsistemas | `intercambio-nacional` | Horária |

Os conjuntos podem possuir períodos e calendários de publicação diferentes. Por isso, o pipeline não assume que todos os dados estejam disponíveis até a mesma data.

Para a interpretação do CMO, o projeto utiliza a definição publicada pelo
[ONS](https://dados.ons.org.br/dataset/?tags=CMO). A possibilidade de CMO negativo
em situações de excesso de geração ou baixa demanda também aparece em análises
técnicas da
[CCEE](https://www.ccee.org.br/documents/80415/29918896/106%C2%BA%20Encontro%20do%20PLD%20-%20Maio%20de%202025.pdf/3c50c017-11a2-1c18-bf78-ebd05140811c).

## Bibliotecas e requisitos

### Requisitos de sistema

- Windows 10 ou Windows 11.
- Python 3.12 recomendado.
- Conexão com a internet para consultar e baixar os dados do ONS.
- Espaço em disco para os arquivos históricos. A geração por usina é publicada mensalmente e pode ocupar volume significativo.
- Git é opcional para executar, mas recomendado para versionamento.

### Bibliotecas de execução

| Biblioteca | Finalidade |
|---|---|
| `pandas` | Leitura, limpeza, transformação, junção e agregação dos dados. |
| `numpy` | Operações numéricas, estatísticas, quantis e codificações cíclicas. |
| `scikit-learn` | Random Forest, K-Means, normalização robusta e métricas. |
| `requests` | Comunicação HTTP com a API CKAN e download dos CSVs. |
| `plotly` | Construção dos gráficos interativos. |
| `streamlit` | Interface web e controles do dashboard. |
| `joblib` | Serialização dos modelos treinados. |

As versões aceitas estão declaradas em [`requirements.txt`](requirements.txt).

### Biblioteca de desenvolvimento

| Biblioteca | Finalidade |
|---|---|
| `pytest` | Execução dos testes automatizados. |

As dependências de desenvolvimento estão em [`requirements-dev.txt`](requirements-dev.txt). Esse arquivo também instala todas as dependências de execução.

## Instalação no Windows

Todos os comandos abaixo devem ser executados dentro da pasta do projeto.

```powershell
cd C:\caminho\para\o\projeto
```

### 1. Criar o ambiente virtual

```powershell
py -3.12 -m venv .venv
```

Se o comando `py` não existir, tente:

```powershell
python -m venv .venv
```

### 2. Instalar as bibliotecas

Para executar o programa e os testes:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Não é obrigatório ativar o ambiente virtual, pois os exemplos chamam diretamente o Python instalado dentro de `.venv`.

### 3. Confirmar a instalação

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

O resultado esperado é semelhante a:

```text
.......... [100%]
10 passed
```

## Como executar

### Fluxo recomendado para uma primeira execução

```powershell
# 1. Conferir o catálogo e os anos disponíveis
.\.venv\Scripts\python.exe 1_extrator.py --start-year 2024 --end-year 2026

# 2. Verificar se as APIs respondem
.\.venv\Scripts\python.exe 4_auditor_api.py

# 3. Coletar, processar, treinar e gerar os artefatos
.\.venv\Scripts\python.exe 2_processador.py --start-year 2024 --end-year 2026

# 4. Executar os testes
.\.venv\Scripts\python.exe -m pytest -q

# 5. Iniciar o dashboard
.\.venv\Scripts\streamlit.exe run 3_dashboard.py
```

O Streamlit normalmente ficará disponível em:

```text
http://localhost:8501
```

Para encerrar o servidor, pressione `Ctrl+C` no terminal.

### Parâmetros do processador

```powershell
.\.venv\Scripts\python.exe 2_processador.py --help
```

| Parâmetro | Significado |
|---|---|
| `--start-year` | Primeiro ano da coleta. |
| `--end-year` | Último ano da coleta. |
| `--force` | Baixa novamente recursos que já estão no cache. |
| `--reuse-existing` | Reutiliza as matrizes locais sem realizar download. |

Exemplo de atualização completa do cache:

```powershell
.\.venv\Scripts\python.exe 2_processador.py --start-year 2024 --end-year 2026 --force
```

O modo `--reuse-existing` é útil para testar alterações visuais rapidamente:

```powershell
.\.venv\Scripts\python.exe 2_processador.py --reuse-existing
```

Ele não deve ser usado para produzir os resultados finais quando as matrizes existentes forem antigas ou tiverem origem desconhecida.

### Usando outra porta

Se a porta 8501 já estiver ocupada:

```powershell
.\.venv\Scripts\streamlit.exe run 3_dashboard.py --server.port 8502
```

## Estrutura do código

```text
TCC/
├── 1_extrator.py                 # Audita o catálogo e lista os recursos CSV
├── 2_processador.py              # Orquestra ETL, modelos e gravação dos artefatos
├── 3_dashboard.py                # Interface Streamlit
├── 4_auditor_api.py              # Verifica disponibilidade e atualização das APIs
├── main.py                       # Mostra os comandos principais do projeto
├── requirements.txt              # Dependências de execução
├── requirements-dev.txt          # Dependências de execução + testes
├── pytest.ini                    # Configuração do Pytest
├── README.md                     # Documentação do projeto
├── src/
│   └── tcc_energia/
│       ├── __init__.py
│       ├── config.py             # Caminhos, conjuntos do ONS e nomenclaturas
│       ├── pipeline.py           # Cliente ONS, download, leitura e matrizes
│       ├── quality.py            # Auditoria e nota de qualidade
│       ├── forecasting.py        # Atributos, backtesting e previsão D+1
│       ├── clustering.py         # Indicadores elétricos e K-Means
│       └── dashboard_utils.py    # Funções auxiliares da interface
├── tests/
│   ├── conftest.py
│   ├── test_quality.py
│   ├── test_pipeline.py
│   ├── test_forecasting.py
│   ├── test_clustering.py
│   └── test_dashboard_utils.py
└── dados_locais/                 # Dados e artefatos; não versionados no Git
```

### Responsabilidade de cada módulo

#### `config.py`

Centraliza caminhos, identificadores dos conjuntos do ONS, nomes dos subsistemas, categorias de geração e regras de padronização semântica.

#### `pipeline.py`

Contém:

- cliente HTTP com tentativas automáticas;
- consulta de metadados CKAN;
- identificação dos recursos por ano;
- eliminação de URLs duplicadas;
- download e cache;
- leitura com tratamento de codificação e separador;
- conversão de datas e números;
- construção das matrizes macro e micro;
- manifesto das fontes.

#### `quality.py`

Verifica:

- colunas obrigatórias;
- valores ausentes;
- chaves e linhas duplicadas;
- timestamps inválidos;
- valores negativos em grandezas fisicamente não negativas;
- CMO negativo preservado como ocorrência operacional;
- continuidade temporal;
- período coberto;
- atualização da base.

#### `forecasting.py`

Responsável por:

- preparar séries horárias por subsistema;
- construir atributos sem vazamento temporal;
- executar backtesting;
- calcular métricas;
- comparar Random Forest e baselines;
- selecionar o modelo recomendado;
- produzir previsão e intervalo empírico;
- registrar importância das variáveis.

#### `clustering.py`

Responsável por:

- calcular indicadores de engenharia elétrica;
- detectar anomalias robustas;
- normalizar as variáveis com `RobustScaler`;
- testar diferentes valores de `k`;
- validar separação e estabilidade;
- gerar centroides em unidades físicas;
- comparar clusterização regional e nacional.

#### `dashboard_utils.py`

Reúne funções pequenas usadas pela interface, como a amostragem segura de observações válidas para gráficos de regimes.

## Arquivos gerados

O diretório `dados_locais/` é criado ou atualizado pelo processador:

```text
dados_locais/
├── brutos/
│   └── *.csv                         # Cache dos arquivos originais do ONS
├── matriz_macro.csv                  # Carga diária + CMO semanal
├── matriz_micro.csv                  # Carga, CMO, geração, indicadores e regimes
└── artefatos/
    ├── random_forest_N.joblib
    ├── random_forest_NE.joblib
    ├── random_forest_S.joblib
    ├── random_forest_SE.joblib
    ├── metricas_previsao.csv
    ├── backtest_previsao.csv
    ├── previsao_24h.csv
    ├── importancia_variaveis.csv
    ├── validacao_clusters.csv
    ├── centroides_clusters.csv
    ├── qualidade_dados.json
    ├── manifesto_fontes.json
    └── metadados_modelos.json
```

### Matrizes

#### `matriz_macro.csv`

Base destinada às tendências de planejamento:

- carga média diária;
- CMO médio semanal;
- subsistema;
- indicador de disponibilidade do CMO.

#### `matriz_micro.csv`

Base horária destinada à operação e aos modelos:

- carga horária;
- CMO associado à hora;
- geração por fonte;
- importação, exportação e saldo de intercâmbio;
- intercâmbio verificado e programado;
- disponibilidade das fontes;
- fator de carga observado;
- rampas;
- participação renovável e térmica;
- anomalias;
- cluster e regime operacional.

## Funcionamento do pipeline

### 1. Descoberta das fontes

O sistema consulta `package_show` na API CKAN. Os recursos são filtrados por formato CSV e ano. Como o catálogo pode publicar duas entradas apontando para a mesma URL, os recursos são deduplicados antes do download.

### 2. Download e cache

Cada recurso recebe um nome local que combina conjunto, nome do recurso e parte do hash da URL. Arquivos existentes são reutilizados, exceto quando `--force` é informado.

### 3. Normalização

- Datas são convertidas para timestamps consistentes.
- IDs de subsistemas são normalizados.
- Valores com vírgula decimal são convertidos para números.
- Nomes de fontes são transformados em categorias amigáveis.

### 4. Cruzamentos temporais

- Carga diária e CMO semanal: associação retroativa com tolerância de sete dias.
- Carga horária e CMO semi-horário: associação retroativa com tolerância de 60 minutos.
- Geração: soma das usinas por hora, subsistema e tipo de fonte.

Se o dado não existir dentro da tolerância, ele permanece ausente.

### 5. Auditoria

As matrizes são avaliadas antes da modelagem. O relatório registra problemas, mas evita corrigir valores automaticamente sem justificativa física.

### 6. Modelos e artefatos

Os modelos são treinados por subsistema. Métricas, previsões, centroides e metadados são gravados em arquivos separados para consumo pelo dashboard.

## Previsão de carga D+1

O objetivo é prever a carga das próximas 24 horas. Para cada instante previsto, o modelo somente utiliza informações disponíveis pelo menos 24 horas antes.

### Variáveis utilizadas

- Seno e cosseno da hora do dia.
- Seno e cosseno do dia da semana.
- Seno e cosseno do dia do ano.
- Indicador de fim de semana.
- Carga de 24 horas atrás.
- Carga de 48 horas atrás.
- Carga de 168 horas atrás.
- Média e desvio padrão de janelas de 24 e 168 horas disponíveis na origem da previsão.

A codificação por seno e cosseno preserva a natureza cíclica do calendário. Por exemplo, 23h e 0h ficam próximas matematicamente.

### Modelos comparados

1. **Random Forest:** modelo não linear proposto.
2. **Persistência 24h:** repete o mesmo horário do dia anterior.
3. **Sazonal 168h:** repete o mesmo horário da semana anterior.
4. **Média 24h/168h:** média dos dois baselines anteriores.

O modelo recomendado por subsistema é aquele com menor MAE no backtesting. Portanto, o Random Forest não é escolhido apenas por ser mais complexo.

### Backtesting

O backtesting utiliza janelas temporais expansivas. Em cada rodada:

1. O modelo é treinado somente com o passado.
2. Os sete dias seguintes são mantidos ocultos.
3. São produzidas previsões D+1.
4. As previsões são comparadas com a carga observada.
5. A janela de treinamento é expandida.

Na configuração atual são utilizadas até quatro janelas de sete dias, totalizando até 672 horas avaliadas por subsistema.

### Métricas

| Métrica | Interpretação | Direção desejada |
|---|---|---|
| MAE | Erro absoluto médio em MW. | Menor |
| RMSE | Erro quadrático; penaliza mais os grandes erros. | Menor |
| MAPE | Erro percentual absoluto médio. | Menor |
| sMAPE | Erro percentual simétrico. | Menor |
| R² | Fração da variabilidade explicada pelo modelo. | Mais próximo de 1 |

R² não representa porcentagem de acerto.

### Intervalo empírico

A faixa exibida utiliza o quantil de 90% dos erros absolutos observados no backtesting do modelo recomendado. Ela comunica a incerteza histórica, mas não deve ser interpretada como garantia probabilística formal.

## Clusterização e regimes operacionais

O K-Means identifica padrões sem a necessidade de rótulos prévios. O projeto evita chamar os grupos automaticamente de “risco”, pois não existe uma variável oficial supervisionada de risco operacional.

### Variáveis principais

- Fator de carga observado.
- CMO.
- Rampa percentual horária da carga.
- Participação térmica, quando suficientemente disponível.

### Tratamento

- A clusterização é executada separadamente para cada subsistema.
- `RobustScaler` reduz o efeito das diferenças de escala.
- Valores extremos são limitados entre os percentis 1% e 99%.
- São testados valores de `k` entre 2 e 6.
- Soluções com grupo menor que 5% são rejeitadas.

### Validação

| Métrica | Interpretação |
|---|---|
| Silhouette | Coesão interna e separação entre grupos; maior é melhor. |
| Davies-Bouldin | Similaridade entre clusters; menor é melhor. |
| Calinski-Harabasz | Separação entre grupos em relação à dispersão interna; maior é melhor. |
| ARI | Estabilidade em diferentes amostras; mais próximo de 1 é melhor. |

Também é calculado um modelo nacional de referência. A comparação permite verificar se a regionalização melhora a separação matemática ou apenas a interpretação física.

### Interpretação

Depois do treinamento, os centroides são convertidos novamente para unidades físicas. Os nomes como “baixa solicitação” e “elevada solicitação/custo” são interpretações dos centroides, não classes fornecidas pelo ONS.

## Indicadores de engenharia elétrica

### Energia diária

Com registros horários de potência média:

```text
Energia diária (MWh) ≈ Σ Carga horária (MW) × 1 h
```

### Fator de carga diário

```text
Fator de carga = Carga média do dia / Carga máxima do dia
```

Valores próximos de 1 indicam perfil mais uniforme. Valores menores indicam maior diferença entre média e ponta.

### Rampa de carga

```text
Rampa (MW/h) = Carga atual − Carga da hora anterior
```

Também é calculada a variação percentual relativa à hora anterior.

### Geração

O sistema calcula:

- geração total;
- geração renovável;
- participação renovável;
- participação térmica;
- composição por fonte.

### Intercâmbio e balanço regional aproximado

O conjunto de intercâmbio identifica o subsistema de origem, o subsistema de
destino e os fluxos verificado e programado em MWmed. Nos arquivos de 2024 e 2025,
o sinal pode inverter a direção indicada pelo par origem–destino; nos arquivos de
2026 também aparecem registros com a direção efetiva já invertida e valor positivo.
O pipeline normaliza as duas representações: valor positivo segue de origem para
destino e valor negativo segue, em módulo, de destino para origem. Para cada hora
e subsistema, o programa calcula:

```text
Importação = soma dos fluxos em que o subsistema é o destino
Exportação = soma dos fluxos em que o subsistema é a origem
Saldo de intercâmbio = Importação − Exportação
```

O saldo positivo caracteriza importação líquida e o saldo negativo caracteriza
exportação líquida. A soma dos saldos dos quatro subsistemas deve ser próxima de
zero, pois cada fluxo exportado por uma região é importado por outra.

O sinal da média não é usado sozinho para afirmar que uma região é importadora ou
exportadora durante todo o período. O dashboard também calcula a mediana e o
percentual de horas em cada sentido. Um comportamento recebe o rótulo
`predominantemente importador` ou `predominantemente exportador` somente quando o
mesmo sentido aparece em pelo menos 60% das horas selecionadas. Caso contrário,
o resultado é apresentado como `bidirecional/alternante`.

Essa distinção é importante porque fluxos intensos em poucas horas podem mudar a
média sem representar o sentido mais frequente. No histórico de 2024 a agosto de
2026, o Nordeste apresenta exportação predominante e o Sudeste/Centro-Oeste,
importação predominante. Norte e Sul variam mais entre anos e estações. Essa
interpretação é coerente com o
[PAR/PEL 2025 do ONS](https://www.ons.org.br/Paginas/energia-no-futuro/suprimento-eletrico/parpel2025/sumario-executivo/index.aspx),
que descreve o Nordeste como exportador durante praticamente todo o ano, o Norte
como exportador sobretudo no período úmido e o fluxo Sul–Sudeste/Centro-Oeste como
capaz de ocorrer nos dois sentidos.

O balanço regional aproximado passa a ser:

```text
Balanço aproximado = Geração + Saldo de intercâmbio − Carga
```

Esse indicador é mais completo do que a diferença simples entre geração e carga,
mas não representa margem de reserva. Perdas, consumo interno de usinas, geração
fora do escopo da base e outros componentes podem produzir diferenças residuais.

### Anomalias

São calculados escores robustos para rampa e CMO usando mediana e desvio absoluto mediano. Um registro é marcado como anômalo quando o módulo do escore é igual ou superior a 3,5.

## Dashboard

### Controles laterais

- **Subsistema:** seleciona N, NE, S ou SE.
- **Período:** define a janela dos gráficos operacionais.
- **Fator de carga:** limite relativo ao pico histórico observado.
- **Rampa:** limite percentual horário.
- **CMO:** limite configurável em R$/MWh.

Os alertas são regras analíticas configuradas pelo usuário. Eles não são alertas oficiais do ONS.

### Indicadores superiores

- Último dado horário disponível.
- Pico de carga no período.
- CMO máximo no período.
- Quantidade de ocorrências que atenderam algum limite ou anomalia.

### Aba “Visão sistêmica”

- Comparação de carga e CMO entre subsistemas.
- Saldo médio de intercâmbio por subsistema.
- Mediana, percentual de horas importadoras e exportadoras e classificação da predominância.
- Evolução diária da região selecionada.
- Exportação da comparação em CSV.

### Aba “Operação elétrica”

- Seleção de um dia específico.
- Energia diária, ponta, fator de carga e rampa máxima.
- Curva horária de carga.
- CMO associado às horas.
- Composição da geração.
- Importação, exportação, saldo verificado e balanço regional aproximado.
- Eventos e anomalias.
- Exportação do dia em CSV.

### Aba “Previsão D+1”

- Métricas do Random Forest e dos baselines.
- Gráfico das horas ocultas do backtesting.
- Modelo recomendado por subsistema.
- Previsão das próximas 24 horas.
- Intervalo empírico de 90%.
- Importância das variáveis.
- Download da previsão.

### Aba “Regimes operacionais”

- Escolha e validação do número de clusters.
- Comparação regional versus nacional.
- Gráfico carga × CMO colorido pelo regime.
- Centroides em unidades físicas.

### Aba “Qualidade e origem”

- Nota de qualidade das matrizes.
- Período e quantidade de registros.
- Avisos separados sobre ausências, lacunas, possíveis inconsistências físicas e CMO negativo.
- Gráfico de completude por coluna.
- Manifesto das fontes e hashes.

As notas dessa aba consideram toda a base carregada, não apenas o período ou subsistema selecionado na lateral.

## Qualidade e rastreabilidade

### Ausência não é zero

O programa mantém `NaN` quando um valor não foi publicado ou não pôde ser associado. Converter ausência em zero poderia criar falsos eventos físicos, especialmente na geração.

Também é necessário distinguir “dado ausente” de “não aplicável”. Por exemplo, a geração nuclear está presente somente no subsistema correspondente às usinas nucleares; sua ausência nos demais subsistemas não representa necessariamente falha de coleta.

### Nota de qualidade

A nota inicia em 100 e recebe penalizações limitadas por:

- células ausentes;
- duplicidade de chaves;
- timestamps inválidos;
- valores negativos configurados como inesperados;
- lacunas na frequência esperada.

Valores negativos de CMO não entram nessa penalização. Eles são contabilizados
separadamente como ocorrências operacionais, pois um valor marginal negativo pode
estar associado a excesso de geração, baixa demanda ou restrições do sistema. O
programa preserva o valor original e continua utilizando-o nos indicadores de CMO,
na detecção de anomalias e na caracterização dos regimes operacionais. Ele não é
substituído por zero, média ou mediana, porque não se trata de um valor ausente.

Valores negativos de carga ou de geração recebem tratamento diferente: são
classificados como possíveis inconsistências físicas e penalizam a nota de
qualidade. O dado bruto não é alterado automaticamente, permitindo conferir a
fonte e a convenção de sinais. Uma geração negativa somente deve ser reinterpretada
como consumo quando a documentação da variável confirmar essa convenção.

Assim, a auditoria separa duas decisões: preservar o registro para rastreabilidade
e definir seu significado para a análise. No caso do CMO negativo, o registro é
preservado e utilizado; no caso de carga ou geração negativa sem justificativa,
ele é sinalizado para verificação antes de qualquer correção metodológica.

Essa nota é um indicador interno do projeto, não uma métrica oficial do ONS.

### Ausência relevante e valor não aplicável

A auditoria não considera toda célula vazia como falha. Cada variável é avaliada
somente no contexto em que possui significado. A geração nuclear, por exemplo,
é considerada aplicável ao subsistema SE; sua ausência nos demais subsistemas é
classificada como `não aplicável`, permanece visível para rastreabilidade e não
reduz a nota de qualidade.

A nota considera apenas as colunas de origem utilizadas na construção da matriz:
identificação do subsistema, instante, carga, CMO e geração por fonte. Colunas
derivadas, como escores de anomalia, identificador de cluster e nome do regime,
não são tratadas como falhas da fonte quando não podem ser calculadas por ausência
de uma variável de entrada.

A aba **Qualidade e origem** apresenta uma tabela com a classificação, a quantidade,
o efeito sobre a nota e a regra de uso de cada tipo de ocorrência. As categorias
atuais são ausência relevante, não aplicável, possível inconsistência física,
ocorrência operacional, chave duplicada e lacuna temporal.

### SHA-256

Cada arquivo bruto recebe um hash SHA-256. O hash funciona como impressão digital do conteúdo e permite verificar se um arquivo foi alterado entre duas execuções.

## Testes

Executar todos os testes:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Os testes cobrem:

- detecção de ausências, duplicidades, valores negativos e lacunas;
- validação de colunas obrigatórias;
- deduplicação de recursos do catálogo;
- preservação de geração ausente;
- soma de geração por fonte;
- atributos D+1 sem vazamento temporal;
- backtesting, baselines e intervalo;
- indicadores elétricos;
- clusterização regional e nacional;
- seleção e rotulagem dos regimes;
- amostragem segura no dashboard.

## Solução de problemas

### “Os artefatos analíticos ainda não foram gerados”

Execute:

```powershell
.\.venv\Scripts\python.exe 2_processador.py --start-year 2024 --end-year 2026
```

### Erro de conexão com o ONS

- Confirme a conexão com a internet.
- Execute `4_auditor_api.py`.
- Aguarde e tente novamente se o portal estiver indisponível.
- Os downloads possuem repetição automática para falhas transitórias.

### Histórico insuficiente para backtesting

Amplie o período coletado. Recomenda-se utilizar pelo menos dois anos completos quando possível.

### Porta 8501 ocupada

```powershell
.\.venv\Scripts\streamlit.exe run 3_dashboard.py --server.port 8502
```

### O dashboard ainda mostra um erro já corrigido

Atualize com `Ctrl+R`. Se necessário, encerre com `Ctrl+C` e inicie novamente.

### Aviso promocional “Help agents write better apps”

Esse aviso pertence ao ambiente de desenvolvimento do Streamlit e não faz parte do dashboard. Pode ser fechado com `Don't show again`.

### Pytest sem permissão para criar pasta temporária ou cache

O projeto contém `pytest.ini` desabilitando o cache do Pytest. Os comandos devem ser executados no diretório raiz do projeto, utilizando o ambiente virtual `.venv` correspondente.

### Dados de geração ausentes

Isso pode indicar que o ONS ainda não publicou o período ou que determinada fonte não se aplica ao subsistema. O programa não converte automaticamente a ausência em zero.

## Limitações

- O sistema acompanha a periodicidade de publicação do ONS; não é tempo real de supervisão.
- Variáveis meteorológicas ainda não são utilizadas.
- Feriados não possuem um indicador dedicado.
- O intercâmbio está incorporado, mas perdas e outros componentes do balanço não estão integralmente representados.
- O balanço geração–intercâmbio–carga não representa margem de reserva.
- CMO não deve ser interpretado diretamente como PLD ou preço de venda.
- CMO elevado não equivale automaticamente a risco elétrico.
- Clusters são padrões matemáticos e não classes oficiais de operação.
- O intervalo de previsão é empírico e não uma garantia formal de cobertura.
- Resultados podem mudar quando o ONS atualiza arquivos históricos.

## Reprodutibilidade e versionamento

- Código, testes e documentação devem ser versionados no Git.
- `dados_locais/`, `.venv/`, caches e arquivos brutos não devem ser enviados ao repositório.
- O manifesto e os hashes permitem registrar quais arquivos produziram uma execução.
- Para assegurar a consistência dos resultados, recomenda-se executar novamente a coleta completa, os testes e o dashboard após alterações relevantes.

Fluxo recomendado de validação completa:

```powershell
.\.venv\Scripts\python.exe 4_auditor_api.py
.\.venv\Scripts\python.exe 2_processador.py --start-year 2024 --end-year 2026
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\streamlit.exe run 3_dashboard.py
```

## Aviso acadêmico

Este projeto utiliza dados públicos e técnicas estatísticas para fins acadêmicos. As recomendações, alertas e regimes apresentados devem ser interpretados como suporte analítico e não como instruções de operação do sistema elétrico ou de negociação no mercado de energia.
