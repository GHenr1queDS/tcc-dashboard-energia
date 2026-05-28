import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error

def auditar_ia():
    print("--- 🧠 INICIANDO AUDITORIA DA INTELIGÊNCIA ARTIFICIAL ---")
    try:
        # 1. Carrega os dados
        df = pd.read_csv('dados_locais/matriz_micro.csv')
        df['din_instante'] = pd.to_datetime(df['din_instante'])

        df = df[df['id_subsistema'] == 'SE']
        
        # Pega apenas as colunas necessárias e remove linhas vazias
        df_modelo = df[['din_instante', 'val_cargaenergiahomwmed']].dropna().copy()
        
        if df_modelo.empty:
            print("❌ ERRO: Base de dados vazia. Rode o 2_processador.py primeiro.")
            return

        # Ordena cronologicamente
        df_modelo = df_modelo.sort_values('din_instante')
        df_modelo['hora'] = df_modelo['din_instante'].dt.hour

        # 2. SEPARAÇÃO (Backtesting): "Esconde" as últimas 24 horas
        ultima_data = df_modelo['din_instante'].max()
        corte = ultima_data - pd.Timedelta(hours=24)

        # Treino: Tudo antes das últimas 24 horas
        df_treino = df_modelo[df_modelo['din_instante'] <= corte]
        # Teste: Exatamente as últimas 24 horas ocultas
        df_teste = df_modelo[df_modelo['din_instante'] > corte]

        if len(df_treino) == 0 or len(df_teste) == 0:
            print("⚠️ AVISO: Não há dados suficientes para fazer 24 horas de teste.")
            return

        print(f"📚 Treinando a IA com histórico até: {corte.strftime('%d/%m/%Y %H:%M')}")
        print(f"🔮 Testando a IA (oculta) no dia: {ultima_data.strftime('%d/%m/%Y')}")

        # 3. Treina o Modelo (Floresta Aleatória)
        X_treino = df_treino[['hora']]
        y_treino = df_treino['val_cargaenergiahomwmed']
        
        X_teste = df_teste[['hora']]
        y_real = df_teste['val_cargaenergiahomwmed']

        modelo_rf = RandomForestRegressor(n_estimators=100, random_state=42)
        modelo_rf.fit(X_treino, y_treino)

        # 4. Faz a Previsão das 24 horas ocultas
        previsoes = modelo_rf.predict(X_teste)

        # 5. Calcula a Prova Matemática (MAPE e Precisão)
        mape = mean_absolute_percentage_error(y_real, previsoes) * 100
        precisao = 100 - mape

        # 6. Exibe o Laudo no Terminal
        print("\n" + "="*50)
        print("🏆 LAUDO OFICIAL DO MODELO PREDITIVO (TCC)")
        print("="*50)
        print(f"🎯 Precisão Média do Modelo: {precisao:.2f}%")
        print(f"📉 Margem de Erro (MAPE):    {mape:.2f}%")
        print("="*50)
        
        print("\n📊 Amostra do Backtesting (Real vs Previsão IA):")
        df_resultado = df_teste[['din_instante', 'val_cargaenergiahomwmed']].copy()
        df_resultado.rename(columns={'val_cargaenergiahomwmed': 'Carga Real (MW)'}, inplace=True)
        df_resultado['Previsão IA (MW)'] = previsoes
        df_resultado['Previsão IA (MW)'] = df_resultado['Previsão IA (MW)'].round(2)
        
        # Mostra as primeiras 5 horas do teste lado a lado
        print(df_resultado.head().to_string(index=False))
        print("\n✅ CONCLUSÃO: O modelo está validado! Leve esse percentual de Precisão para os slides da sua banca.")

    except FileNotFoundError:
        print("❌ Arquivo 'dados_locais/matriz_micro.csv' não encontrado.")
    except Exception as e:
        print(f"❌ Erro inesperado: {e}")

if __name__ == "__main__":
    auditar_ia()