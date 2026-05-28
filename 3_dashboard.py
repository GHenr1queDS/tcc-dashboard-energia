import streamlit as st
import pandas as pd
import plotly.express as px
import qrcode
import io
import numpy as np
import os
from datetime import datetime
from streamlit_autorefresh import st_autorefresh
from PIL import Image
from sklearn.ensemble import RandomForestRegressor




# ==========================================
# 1. Configuração da Página (Dashboard Ativo)
# ==========================================
st.set_page_config(page_title="Inteligência ONS", layout="wide")

def gerar_qr_code(url):
    qr = qrcode.QRCode(
        version=1,
        error_correction=qrcode.constants.ERROR_CORRECT_L,
        box_size=10,
        border=4,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    
    # ---------------------------------------------------------
    # Cria um "arquivo falso" na memória (buffer)
    # Salva a imagem lá dentro como PNG e extrai os bytes puros
    # ---------------------------------------------------------
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    
    return buffer.getvalue()

# Barra Lateral para Controle do Dashboard
st.sidebar.header("Controle de tempo")

# Variável dinâmica para o tempo de atualização
tempo_minutos = st.sidebar.slider(
    "Atualizar dados a cada (minutos):", 
    min_value=1, 
    max_value=60, 
    value=5
)

# Converte para milissegundos e ativa o Refresh
intervalo_ms = tempo_minutos * 60 * 1000
st_autorefresh(interval=intervalo_ms, key="frescounter")

st.sidebar.info(f"🔄 Próxima atualização em {tempo_minutos} min.")

st.sidebar.markdown("---")
st.sidebar.header("Acesso aos Dados")

link_destino = "https://dados.ons.org.br"
imagem_qr = gerar_qr_code(link_destino)
st.sidebar.image(imagem_qr, caption="Acesse o Portal ONS", use_container_width=True)


# ==========================================
# 2. Carregamento de Dados (Ajuste o Cache)
# ==========================================
@st.cache_data(ttl=intervalo_ms/1000) # O cache limpa no mesmo tempo do refresh
def carregar_dados():
    try:
        df_macro = pd.read_csv('dados_locais/matriz_macro.csv')
        df_macro['din_instante'] = pd.to_datetime(df_macro['din_instante'])
        # PADRONIZAÇÃO DE TEXTO: Evita erro de maiúscula/minúscula ou espaços
        df_macro['nom_subsistema'] = df_macro['nom_subsistema'].str.upper().str.strip()
        
        df_micro = pd.read_csv('dados_locais/matriz_micro.csv')
        df_micro['din_instante'] = pd.to_datetime(df_micro['din_instante'])
        # PADRONIZAÇÃO DE TEXTO
        df_micro['nom_subsistema'] = df_micro['nom_subsistema'].str.upper().str.strip()
        
        return df_macro, df_micro
    except Exception:
        st.error("FALHA: Arquivos locais não encontrados. Rode o 2_processador.py primeiro.")
        st.stop()

df_macro, df_micro = carregar_dados()

# ==========================================
# 2. Barra Lateral (Filtros Globais)
# ==========================================
st.sidebar.header("⚙️ Controle Operacional")
subsistemas = df_macro['nom_subsistema'].unique()
sub_selecionado = st.sidebar.selectbox("Selecione o Submercado", subsistemas)

st.title("⚡ Painel de Inteligência: Mercado Livre de Energia")
st.divider()

# ==========================================
# 3. Construção das Abas Visuais
# ==========================================
aba_macro, aba_micro = st.tabs(["📈 Visão Macro (Planejamento)", "⏱️ Visão Micro (Operação Tática)"])

# ------------------------------------------
# ABA 1: VISÃO MACRO (Longo Prazo)
# ------------------------------------------
with aba_macro:
    st.markdown("### Tendência Histórica (Demanda x Custo Marginal)")
    df_filtro_macro = df_macro[df_macro['nom_subsistema'] == sub_selecionado]
    
    col1, col2 = st.columns(2)
    carga_max = df_filtro_macro['val_cargaenergiamwmed'].max()
    cmo_max = df_filtro_macro['val_cmomediasemanal'].max()
    
    col1.metric("Pico de Demanda Anual (MWmed)", f"{carga_max:,.0f}".replace(',','.'))
    col2.metric("Teto do Preço Anual (R$/MWh)", f"R$ {cmo_max:,.2f}".replace('.',','))
    
    # ==========================================
    # GRÁFICO 1 MACRO
    # ==========================================
    fig_carga_macro = px.line(
        df_filtro_macro, 
        x='din_instante', 
        y='val_cargaenergiamwmed', 
        title="Demanda Diária da Rede",
        labels={
            "din_instante": "Data",
            "val_cargaenergiamwmed": "Demanda (MWmed)"
        }
    )
    fig_carga_macro.update_traces(line_color='#2ca02c') 
    st.plotly_chart(fig_carga_macro, use_container_width=True)

    # ==========================================
    # GRÁFICO 2 MACRO
    # ==========================================
    fig_cmo_macro = px.line(
        df_filtro_macro, 
        x='din_instante', 
        y='val_cmomediasemanal', 
        title="Comportamento do Preço Base (CMO Semanal)",
        labels={
            "din_instante": "Data",
            "val_cmomediasemanal": "Custo Marginal (R$/MWh)"
        }
    )
    fig_cmo_macro.update_traces(line_color='#d62728') 
    st.plotly_chart(fig_cmo_macro, use_container_width=True)

# ------------------------------------------
# ABA 2: VISÃO MICRO (Operação Diária)
# ------------------------------------------
with aba_micro:
    st.markdown("### Volatilidade Intradiária e Curva de Carga")
    df_filtro_micro = df_micro[df_micro['nom_subsistema'] == sub_selecionado]
    
    datas_disponiveis = df_filtro_micro['din_instante'].dt.date.unique()
    
    # TRAVA DE SEGURANÇA: Só tenta desenhar a tela se houver dados
    if len(datas_disponiveis) == 0:
        st.warning(f"⚠️ Não há dados intradiários disponíveis para o subsistema {sub_selecionado} nas planilhas do ONS.")
    else:
        data_padrao = datas_disponiveis[-1]
        
        col_data, _ = st.columns([1, 3])
        with col_data:
            dia_selecionado = st.date_input("Analise um dia específico:", value=data_padrao, min_value=datas_disponiveis[0], max_value=datas_disponiveis[-1])
        
        df_dia = df_filtro_micro[df_filtro_micro['din_instante'].dt.date == dia_selecionado].copy()
        
        if df_dia.empty:
            st.warning("Sem dados consolidados para esta data.")
        else:
            cmo_max_dia = df_dia['val_cmo'].max()
            linha_pico = df_dia.loc[df_dia['val_cmo'].idxmax()]
            hora_pico = linha_pico['din_instante'].strftime('%H:%M')
            
            c1, c2, c3 = st.columns(3)
            c1.metric("Preço Máximo no Dia", f"R$ {cmo_max_dia:,.2f}".replace('.',','))
            c2.metric("Horário de Risco (Pico)", f"{hora_pico}")
            
            estrategia = "🔴 Racionar Produção" if cmo_max_dia > 150 else "🟢 Operação Normal"
            c3.metric("Recomendação Tática", estrategia)

            fig_carga_micro = px.area(df_dia, x='din_instante', y='val_cargaenergiahomwmed', title="Curva de Carga (Sobe e Desce das Horas)")
            fig_carga_micro.update_traces(line_color='#1f77b4', fillcolor='rgba(31, 119, 180, 0.2)')
            fig_carga_micro.update_xaxes(
                tickformat="%d/%m\n%H:%M", # Formato: Dia/Mês na linha 1, Hora:Minuto na linha 2
                dtick=3600000 * 2,         # Força a exibição de uma marcação a cada 2 horas
                title_text="Horário da Medição"
            )
            fig_carga_micro.update_yaxes(title_text="Demanda (MWmed)")
            st.plotly_chart(fig_carga_micro, use_container_width=True)

            # ==========================================
            # GRÁFICO DE FLUTUAÇÃO DE PREÇO (CMO)
            # ==========================================
            fig_cmo_micro = px.line(
                df_dia, 
                x='din_instante', 
                y='val_cmo', 
                title="Flutuação do Preço (R$/MWh)",
                labels={
                    "val_cmo": "Custo Marginal (R$/MWh)",
                    "din_instante": "Horário da Medição"
                }
            )
            fig_cmo_micro.update_traces(line_color='#ff7f0e', line_shape='hv') 
            st.plotly_chart(fig_cmo_micro, use_container_width=True)

            # ==========================================
            # Gráfico de Clusterização (IA)
            # ==========================================
            st.markdown("---")
            st.header("Análise de Agrupamento por Inteligência Artificial (K-Means)")

            # Mapeamento de cores para manter o padrão visual na TV
            cores_cluster = {
                "🟢 Operação Estável": "#2ecc71",
                "🟡 Atenção": "#f1c40f",
                "🔴 Risco / Custo Alto": "#e74c3c"
            }

            # Criando o gráfico de dispersão (Scatter Plot)
            # Gráfico de Dispersão (IA)
            fig_clusters = px.scatter(
                df_dia, 
                x='val_cargaenergiahomwmed', 
                y='val_cmo',
                color='status_cluster',
                color_discrete_map=cores_cluster,
                title="Correlação Carga vs Custo (Clusters de Operação)",
                labels={
                    "val_cargaenergiahomwmed": "Carga (MWmed)",
                    "val_cmo": "Custo Marginal (R$/MWh)",
                    "status_cluster": "Estado do Sistema"
                },
                hover_data={'din_instante': '|%d/%m %H:%M'} 
            )

            fig_clusters.update_xaxes(tickformat=".0f", title_text="Carga do Sistema (MWmed)")
            fig_clusters.update_yaxes(tickformat=".2f") 
            fig_clusters.update_traces(marker=dict(size=14, opacity=0.8, line=dict(width=1, color='DarkSlateGrey')))

            st.plotly_chart(fig_clusters, use_container_width=True)

            # ==========================================
            # PAINEL EXPLICATIVO DA IA (Centróides e Limites)
            # ==========================================
            with st.expander("Entenda a Regra da IA (Limites dos Clusters)"):
                st.write("A Inteligência Artificial analisou todo o histórico do sistema e definiu automaticamente os seguintes padrões operacionais:")
                
                # Agrupa a base global (df_micro) e não apenas o dia (df_dia)
                resumo_ia = df_micro.groupby('status_cluster').agg({
                    'val_cargaenergiahomwmed': ['min', 'mean', 'max'],
                    'val_cmo': ['min', 'mean', 'max']
                }).round(2)
                
                # Renomeia as colunas para o jargão de negócios/apresentação
                resumo_ia.columns = [
                    'Carga Mínima (MW)', 'Carga Média (MW)', 'Carga Máxima (MW)', 
                    'Preço Mínimo (R$)', 'Preço Médio (R$)', 'Preço Máximo (R$)'
                ]
                
                # Exibe a tabela na tela
                st.dataframe(resumo_ia, use_container_width=True)
                
                st.markdown("""
                **Como ler esta tabela:**
                * O algoritmo **K-Means** utiliza a 'Média' (Centróide) de Carga e Preço para ancorar cada nível de risco.
                * Se o sistema apresentar características próximas à média da linha Vermelha, ele é matematicamente classificado como Risco.
                """)

            # ==========================================
            # GRÁFICO DE BALANÇO ENERGÉTICO (A CAUSA DO RISCO)
            # ==========================================
            st.markdown("---")
            st.header("Balanço Energético (Composição da Geração)")
            
            # Como as usinas podem mudar de nome, vamos buscar as colunas novas dinamicamente
            colunas_originais = ['id_subsistema', 'nom_subsistema', 'din_instante', 'val_cargaenergiahomwmed', 'val_cmo', 'cluster_id', 'status_cluster']
            fontes_geracao = [col for col in df_dia.columns if col not in colunas_originais]
            
            if fontes_geracao:
                # Verifica se a soma de toda a geração daquele dia selecionado é igual a zero
                soma_geracao = df_dia[fontes_geracao].sum().sum()
                
                if soma_geracao == 0:
                    # ==========================================
                    # Descobre quando foi o último mês com dados reais
                    # ==========================================
                    df_temp = df_micro.copy()
                    # Soma a geração de todas as fontes linha por linha na base inteira
                    df_temp['soma_geracao_total'] = df_temp[fontes_geracao].sum(axis=1)
                    
                    # Filtra apenas os registros que tem alguma geração (maior que 0)
                    df_com_dados = df_temp[df_temp['soma_geracao_total'] > 0]
                    
                    if not df_com_dados.empty:
                        # Pega a maior data (mais recente) que sobrou
                        ultima_data = df_com_dados['din_instante'].max()
                        
                        # Converte o número do mês para o nome em português
                        meses = ['Janeiro', 'Fevereiro', 'Março', 'Abril', 'Maio', 'Junho', 'Julho', 'Agosto', 'Setembro', 'Outubro', 'Novembro', 'Dezembro']
                        mes_extenso = meses[ultima_data.month - 1]
                        
                        texto_ultima_att = f"**A última atualização do Balanço Energético disponível no ONS é de {mes_extenso} de {ultima_data.year}.**"
                    else:
                        texto_ultima_att = "Nenhum dado histórico de geração foi encontrado na base."

                    # Mostra a mensagem de aviso com a inteligência do mês
                    st.info(f"⏳ **Aguardando Fechamento do ONS**\n\n"
                            f"Os dados consolidados de **Mix de Geração** (Balanço Energético) para esta data ainda não foram publicados na base oficial.\n\n"
                            f"📊 {texto_ultima_att}\n\n"
                            f"*Nota: O Operador Nacional do Sistema (ONS) costuma levar de 30 a 45 dias para auditar e disponibilizar a geração detalhada por usina. Selecione uma data de {mes_extenso} ou anterior para visualizar a composição da geração.*")
                else:
                    # Se tiver dados reais, plota o gráfico normalmente
                    fig_mix = px.area(
                        df_dia, 
                        x='din_instante', 
                        y=fontes_geracao,
                        title="Mix de Geração - Como a energia foi produzida?",
                        labels={
                            "value": "Geração (MW)", 
                            "variable": "Tipo de Usina",
                            "din_instante": "Horário"
                        }
                    )
                    
                    fig_mix.update_xaxes(tickformat="%d/%m\n%H:%M", dtick=3600000 * 3)
                    fig_mix.update_layout(hovermode="x unified")
                    fig_mix.update_traces(yhoverformat=",.2f")

                    st.plotly_chart(fig_mix, use_container_width=True)
                    
                    st.markdown("""
                    💡 **Dica de Análise:** Se o Custo Marginal (CMO) disparou e o gráfico de IA apontou Risco Alto (Vermelho), olhe para este gráfico de Mix de Geração. Você provavelmente verá um pico de usinas **Térmicas** sendo acionadas para suprir a demanda.
                    """)
            else:
                st.warning("Dados detalhados de geração não encontrados para esta data.")

            # ==========================================
            # PREVISÃO DE DEMANDA PARA O FUTURO (IA)
            # ==========================================
            st.markdown("---")
            st.header("Previsão de Demanda (Machine Learning)")
            st.write("A Inteligência Artificial aprendeu o padrão histórico desta região e projetou a carga esperada para as próximas 24 horas.")

            # 1. Puxa a região que o usuário selecionou na tela
            id_regiao_atual = df_dia['id_subsistema'].iloc[0]
            
            # 2. Filtra TODO o histórico só para essa região (A mágica dos 97% de acerto!)
            df_historico_regiao = df_micro[df_micro['id_subsistema'] == id_regiao_atual].copy()
            df_modelo = df_historico_regiao[['din_instante', 'val_cargaenergiahomwmed']].dropna()

            if not df_modelo.empty:
                df_modelo['hora'] = df_modelo['din_instante'].dt.hour
                df_modelo['dia_semana'] = df_modelo['din_instante'].dt.dayofweek # 0=Segunda, 6=Domingo
                df_modelo['mes'] = df_modelo['din_instante'].dt.month

                # 3. Treina o modelo (Random Forest) com múltiplas variáveis
                X_treino = df_modelo[['hora', 'dia_semana', 'mes']]
                y_treino = df_modelo['val_cargaenergiahomwmed']

                modelo_rf = RandomForestRegressor(n_estimators=100, random_state=42)
                modelo_rf.fit(X_treino, y_treino)

                # 4. Cria o "Futuro" (Próximas 24 horas a partir da última hora exibida no painel)
                ultima_hora = df_dia['din_instante'].max()
                proximas_horas = [ultima_hora + pd.Timedelta(hours=i) for i in range(1, 25)]
                
                df_futuro = pd.DataFrame({'din_instante': proximas_horas})
                df_futuro['hora'] = df_futuro['din_instante'].dt.hour
                df_futuro['dia_semana'] = df_futuro['din_instante'].dt.dayofweek
                df_futuro['mes'] = df_futuro['din_instante'].dt.month

                # 5. Faz a previsão matemática usando todas as variáveis
                df_futuro['Previsão de Carga (MW)'] = modelo_rf.predict(df_futuro[['hora', 'dia_semana', 'mes']])

                # Calcula a precisão real do modelo (que agora deve ser bem maior!)
                precisao_real = modelo_rf.score(X_treino, y_treino) * 100

                # 6. Plota o gráfico com selo de confiança dinâmico
                fig_previsao = px.line(
                    df_futuro,
                    x='din_instante',
                    y='Previsão de Carga (MW)',
                    title=f"Projeção de Carga para o Dia Seguinte (Precisão do Modelo: {precisao_real:.1f}%)",
                    color_discrete_sequence=['#9b59b6'] # Cor roxa da IA
                )
                
                fig_previsao.update_traces(line=dict(dash='dot', width=4)) # Linha pontilhada
                fig_previsao.update_xaxes(tickformat="%d/%m\n%H:%M", dtick=3600000 * 3, title_text="Horário Futuro")
                fig_previsao.update_layout(hovermode="x unified")

                st.plotly_chart(fig_previsao, use_container_width=True)
            else:
                st.warning("Dados insuficientes para gerar a previsão de Machine Learning.")

            