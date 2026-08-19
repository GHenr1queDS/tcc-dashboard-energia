# TCC — Inteligência operacional com dados do ONS

Pipeline e dashboard para coleta auditável de dados abertos do ONS, análise de regimes operacionais e previsão de carga horária D+1 por subsistema do SIN.

## Principais correções metodológicas

- O modelo não é mais treinado dentro do Streamlit.
- A previsão usa apenas dados disponíveis pelo menos 24 horas antes do instante previsto.
- O desempenho é medido em janelas temporais ocultas e comparado com três baselines.
- O modelo operacional é selecionado por subsistema: Random Forest só é promovido quando vence os baselines em MAE.
- R² é apresentado como coeficiente de determinação, nunca como “percentual de acerto”.
- Valores ausentes de geração não são convertidos em zero.
- Cruzamentos temporais possuem tolerância explícita.
- A clusterização é regional, testa `k=2..6` e registra Silhouette, Davies–Bouldin, Calinski–Harabasz, participação mínima e estabilidade ARI.
- Uma clusterização nacional de referência é calculada para testar quantitativamente a vantagem da abordagem regional.
- Os grupos são chamados de regimes operacionais; “risco” não é inferido sem variável externa supervisionada.
- Cada coleta gera manifesto de fontes, data de atualização e SHA-256 dos arquivos brutos.

## Arquitetura

```text
API CKAN do ONS
  └─ dados_locais/brutos/          cache imutável por recurso
       └─ pipeline ETL             esquema, tipos, tolerâncias e auditoria
            ├─ matriz_macro.csv
            ├─ matriz_micro.csv    indicadores elétricos e regimes
            └─ artefatos/
                 ├─ backtesting e métricas
                 ├─ previsão D+1 e intervalo empírico
                 ├─ centroides e validação dos clusters
                 ├─ modelos serializados
                 └─ qualidade e manifesto das fontes
```

## Instalação no Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## Execução

Auditar o catálogo sem baixar os CSVs:

```powershell
.\.venv\Scripts\python.exe 1_extrator.py --start-year 2024 --end-year 2026
```

Executar a coleta completa e gerar os artefatos:

```powershell
.\.venv\Scripts\python.exe 2_processador.py --start-year 2024 --end-year 2026
```

Para testar a interface com as matrizes antigas, sem download:

```powershell
.\.venv\Scripts\python.exe 2_processador.py --reuse-existing
```

Esse modo é somente transitório: a base antiga não distingue geração zero de dado ainda não publicado.

Iniciar o dashboard:

```powershell
.\.venv\Scripts\streamlit.exe run 3_dashboard.py
```

Executar os testes:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Previsão de carga

O Random Forest utiliza codificação cíclica de hora, dia da semana e dia do ano, além de cargas defasadas em 24, 48 e 168 horas e estatísticas móveis calculadas com defasagem operacional de 24 horas. O backtesting usa janelas expansivas de sete dias e reporta MAE, RMSE, MAPE, sMAPE e R².

O intervalo exibido é empírico, obtido pelo quantil de 90% dos erros absolutos do backtesting do modelo recomendado. Ele não deve ser descrito como garantia probabilística sem uma calibração conformal mais extensa.

## Profundidade de engenharia elétrica

O painel calcula energia horária integrada em MWh, fator de carga diário, ponta e horário da ponta, rampas em MW/h e %/h, participação renovável e térmica, composição da geração e eventos anômalos robustos. A diferença entre geração e carga é identificada explicitamente como *proxy*: sem intercâmbios e perdas, ela não representa margem de reserva.

## Limitações atuais

- Clima, feriados nacionais e intercâmbios entre subsistemas ainda não fazem parte das fontes.
- CMO elevado não equivale automaticamente a risco elétrico.
- Os nomes dos regimes são interpretações dos centroides, não classes fornecidas pelo ONS.
- Resultados finais devem usar coleta histórica completa, nunca o modo `--reuse-existing`.
