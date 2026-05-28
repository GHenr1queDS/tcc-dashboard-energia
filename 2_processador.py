import pandas as pd
import requests
import os
from datetime import datetime
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def buscar_link_aws(dataset_id, ano):
    url_api = f"https://dados.ons.org.br/api/3/action/package_show?id={dataset_id}"
    try:
        response = requests.get(url_api, timeout=10)
        if response.status_code == 200:
            recursos = response.json().get('result', {}).get('resources', [])
            for r in recursos:
                if r['format'].upper() == 'CSV' and str(ano) in r['url']:
                    return r['url']
    except Exception:
        pass
    return None

def processar_matrizes():
    os.makedirs('dados_locais', exist_ok=True)
    ano_atual = datetime.now().year
    
    print(f"Iniciando Motor de Dados Autônomo | Ano: {ano_atual}\n")

    # ==========================================
    # 1. MATRIZ MACRO (Diária x Semanal)
    # ==========================================
    try:
        print("Buscando rotas API: Visão Macro...")
        link_carga_di = buscar_link_aws("carga-energia", ano_atual)
        link_cmo_se = buscar_link_aws("cmo-semanal", ano_atual)
        
        if not link_carga_di or not link_cmo_se:
            raise ValueError("Links nao encontrados na API do ONS")

        df_carga_di = pd.read_csv(link_carga_di, sep=';')
        df_cmo_se = pd.read_csv(link_cmo_se, sep=';')
        
        df_carga_di['din_instante'] = pd.to_datetime(df_carga_di['din_instante'])
        df_cmo_se['din_instante'] = pd.to_datetime(df_cmo_se['din_instante'])
        
        df_carga_di = df_carga_di[['id_subsistema', 'nom_subsistema', 'din_instante', 'val_cargaenergiamwmed']]
        df_cmo_se = df_cmo_se[['id_subsistema', 'din_instante', 'val_cmomediasemanal']]
        
        df_carga_di = df_carga_di.sort_values('din_instante')
        df_cmo_se = df_cmo_se.sort_values('din_instante')
        
        df_macro = pd.merge_asof(df_carga_di, df_cmo_se, on='din_instante', by='id_subsistema', direction='backward')
        df_macro = df_macro.dropna()
        df_macro.to_csv('dados_locais/matriz_macro.csv', index=False)
        print("\033[92mSUCESSO MACRO\033[0m")
        print(f"Arquivo atualizado. Linhas: {len(df_macro)}\n")
        
    except Exception as e:
        print("\033[91mFALHA MACRO\033[0m")
        print(f"Erro: {e}\n")

    # ==========================================
    # 2. MATRIZ MICRO (Horária x Semi-Horária)
    # ==========================================
    try:
        print("Buscando rotas API: Visão Micro...")
        link_carga_ho = buscar_link_aws("curva-carga", ano_atual)
        link_cmo_tm = buscar_link_aws("cmo-semi-horario", ano_atual)

        if not link_carga_ho or not link_cmo_tm:
            raise ValueError("Links nao encontrados na API do ONS")

        df_carga_ho = pd.read_csv(link_carga_ho, sep=';')
        df_cmo_tm = pd.read_csv(link_cmo_tm, sep=';')
        
        df_carga_ho['din_instante'] = pd.to_datetime(df_carga_ho['din_instante'], utc=True).dt.tz_localize(None)
        df_cmo_tm['din_instante'] = pd.to_datetime(df_cmo_tm['din_instante'], utc=True).dt.tz_localize(None)
        
        df_carga_ho = df_carga_ho[['id_subsistema', 'nom_subsistema', 'din_instante', 'val_cargaenergiahomwmed']]
        df_cmo_tm = df_cmo_tm[['id_subsistema', 'din_instante', 'val_cmo']]
        
        df_carga_ho = df_carga_ho.sort_values('din_instante')
        df_cmo_tm = df_cmo_tm.sort_values('din_instante')
        
        df_micro = pd.merge_asof(df_carga_ho, df_cmo_tm, on='din_instante', by='id_subsistema', direction='backward')
        df_micro = df_micro.dropna()

        # ==========================================
        # MOTOR DE BALANÇO ENERGÉTICO
        # ==========================================
        print("Baixando e processando dados de Geração (Mix)...")
        link_geracao = buscar_link_aws("geracao-usina-2", ano_atual)
        
        if link_geracao:
            # Tenta ler com ';' e se falhar tenta com ',' (ONS às vezes muda)
            try:
                df_geracao = pd.read_csv(link_geracao, sep=';', encoding='utf-8')
            except:
                df_geracao = pd.read_csv(link_geracao, sep=',', encoding='utf-8')

            # Padronização de Datas
            df_geracao['din_instante'] = pd.to_datetime(df_geracao['din_instante'], utc=True).dt.tz_localize(None)
            
            # Garante que os valores de geração sejam números (remove vírgulas se houver)
            if df_geracao['val_geracao'].dtype == 'object':
                df_geracao['val_geracao'] = df_geracao['val_geracao'].str.replace(',', '.').astype(float)

            df_geracao['nom_tipousina'] = df_geracao['nom_tipousina'].replace({
                'EOLIELÉTRICA': 'Eólica',
                'FOTOVOLTAICA': 'Solar',           # Pode aproveitar para alterar outras se quiser
                'HIDROELÉTRICA': 'Hidroelétrica',
                'TÉRMICA': 'Térmica',
                'NUCLEAR': 'Nuclear'
            })

            # 1. Agrupa por instante, subsistema e TIPO de usina
            df_mix = df_geracao.groupby(['din_instante', 'id_subsistema', 'nom_tipousina'])['val_geracao'].sum().reset_index()

            # 2. Pivotagem: Transforma os tipos (Eólica, Hidro, etc) em colunas
            df_pivot = df_mix.pivot_table(
                index=['din_instante', 'id_subsistema'],
                columns='nom_tipousina',
                values='val_geracao',
                fill_value=0
            ).reset_index()

            # 3. Cruzamento Crucial: Garante que os formatos de ID e Data batam 100%
            df_micro['id_subsistema'] = df_micro['id_subsistema'].astype(str).str.strip().str.upper()
            df_pivot['id_subsistema'] = df_pivot['id_subsistema'].astype(str).str.strip().str.upper()

            # Faz o merge (join)
            df_micro = pd.merge(df_micro, df_pivot, on=['din_instante', 'id_subsistema'], how='left')
            
            # Preenche com 0 onde não houver dados de geração (para o gráfico não quebrar)
            colunas_novas = [c for c in df_pivot.columns if c not in ['din_instante', 'id_subsistema']]
            df_micro[colunas_novas] = df_micro[colunas_novas].fillna(0)
            
            print(f"Sucesso! Fontes detectadas: {', '.join(colunas_novas)}")
        else:
            print("Erro: Link de geração não encontrado.")

        # ==========================================
        # MOTOR DE CLUSTERIZAÇÃO (K-MEANS) - REGIONALIZADO
        # ==========================================
        print("Aplicando Clusterização K-Means (IA) Regionalizada...")
        
        # Cria colunas vazias para receber os resultados
        df_micro['cluster_id'] = -1
        df_micro['status_cluster'] = "N/A"

        # Loop mágico: Para cada subsistema, ele cria uma IA exclusiva
        for sub in df_micro['id_subsistema'].unique():
            # Separa apenas os dados do subsistema atual (ex: só SUDESTE)
            idx_regiao = df_micro['id_subsistema'] == sub
            df_regiao = df_micro[idx_regiao].copy()
            
            # Se por acaso a região tiver menos de 3 linhas (o que é raro), a IA pula
            if len(df_regiao) < 3:
                continue
                
            # 1. Separar as variáveis de análise DAQUELA REGIÃO
            X = df_regiao[['val_cargaenergiahomwmed', 'val_cmo']]
            
            # 2. Padronizar os dados locais (Cria a "régua" específica da região)
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # 3. Treinar o modelo K-Means para 3 grupos
            kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
            df_regiao['cluster_id'] = kmeans.fit_predict(X_scaled)
            
            # 4. Classificar os Clusters inteligentemente (O mais caro vira Vermelho)
            medias_cmo = df_regiao.groupby('cluster_id')['val_cmo'].mean().sort_values()
            
            mapa_risco = {
                medias_cmo.index[0]: "🟢 Operação Estável",
                medias_cmo.index[1]: "🟡 Atenção",
                medias_cmo.index[2]: "🔴 Risco / Custo Alto"
            }
            
            df_regiao['status_cluster'] = df_regiao['cluster_id'].map(mapa_risco)
            
            # 5. Devolve as respostas da IA regional para a tabela principal
            df_micro.loc[idx_regiao, 'cluster_id'] = df_regiao['cluster_id']
            df_micro.loc[idx_regiao, 'status_cluster'] = df_regiao['status_cluster']

        # Salva o arquivo final já clusterizado
        df_micro.to_csv('dados_locais/matriz_micro.csv', index=False)
        print("Processamento concluído com sucesso!\n")

    except Exception as e:
        print(f"Erro no Motor Micro: {e}")

# Executa o script se rodado diretamente
if __name__ == "__main__":
    processar_matrizes()