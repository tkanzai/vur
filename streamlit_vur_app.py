import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objs as go
import plotly.express as px
from VUR import VUR
import warnings
warnings.filterwarnings('ignore')

# Configuração da página
st.set_page_config(
    page_title="Análise VUR - Vida Útil Remanescente",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Título principal
st.title("📊 Análise de Vida Útil Remanescente (VUR)")
st.markdown("---")

# Sidebar para parâmetros
st.sidebar.header("⚙️ Parâmetros de Configuração")

# Upload do arquivo
uploaded_file = st.file_uploader(
    "📁 Carregue seu arquivo CSV",
    type=['csv'],
    help="O arquivo deve ter um índice de datas e colunas numéricas para análise"
)

if uploaded_file is not None:
    try:
        # Carregar dados
        df = pd.read_csv(uploaded_file, index_col=0)
        df.index = pd.to_datetime(df.index)
        df = df.apply(pd.to_numeric, errors='coerce')
        
        st.success(f"✅ Arquivo carregado com sucesso! Shape: {df.shape}")
        
        # Visualizar dados brutos
        with st.expander("👀 Visualizar dados carregados"):
            st.dataframe(df.head(10))
            
            # Estatísticas básicas
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📈 Informações do Dataset")
                st.write(f"**Número de linhas:** {len(df)}")
                st.write(f"**Número de colunas:** {len(df.columns)}")
                st.write(f"**Período:** {df.index.min()} a {df.index.max()}")
            
            with col2:
                st.subheader("📊 Estatísticas Descritivas")
                st.dataframe(df.describe())
        
        # Seleção da variável alvo
        st.sidebar.subheader("🎯 Seleção da Variável Alvo")
        target_options = [col for col in df.columns if df[col].dtype in ['float64', 'int64']]
        
        if target_options:
            target = st.sidebar.selectbox(
                "Escolha a variável alvo:",
                target_options,
                help="Selecione a variável para análise de tendência"
            )
            
            # Seleção de intervalo de datas
            st.sidebar.subheader("📅 Seleção de Período")
            
            # Obter limites de data do dataframe
            min_date = df.index.min().date()
            max_date = df.index.max().date()
            
            # Slider para seleção de datas
            date_range = st.sidebar.date_input(
                "Selecione o período para análise:",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                help="Selecione o intervalo de datas para análise VUR"
            )
            
            # Aplicar filtro de datas se um intervalo válido foi selecionado
            if len(date_range) == 2:
                start_date, end_date = date_range
                
                # Converter para datetime e ajustar timezone se necessário
                start_datetime = pd.to_datetime(start_date)
                end_datetime = pd.to_datetime(end_date)
                
                # Verificar se o índice tem timezone e ajustar accordingly
                if df.index.tz is not None:
                    start_datetime = start_datetime.tz_localize(df.index.tz)
                    end_datetime = end_datetime.tz_localize(df.index.tz)
                elif start_datetime.tz is not None:
                    start_datetime = start_datetime.tz_localize(None)
                    end_datetime = end_datetime.tz_localize(None)
                
                df_filtered = df.loc[start_datetime:end_datetime].copy()
                
                # Mostrar informações do filtro
                st.sidebar.info(f"📊 Período selecionado: {len(df_filtered)} registros")
                
                if len(df_filtered) == 0:
                    st.sidebar.warning("⚠️ Nenhum dado encontrado no período selecionado")
                    df_filtered = df.copy()
            else:
                df_filtered = df.copy()
                st.sidebar.warning("⚠️ Selecione um intervalo de datas válido")
            
            # Parâmetros de análise
            st.sidebar.subheader("📋 Parâmetros de Análise")
            
            col1_param, col2_param = st.sidebar.columns(2)
            
            with col1_param:
                y_lim = st.number_input(
                    "Limite (y_lim):",
                    value=4.4,
                    format="%.2f",
                    help="Valor limite para projeção"
                )
                
                nivel_de_confianca = st.slider(
                    "Nível de Confiança:",
                    min_value=0.5,
                    max_value=0.99,
                    value=0.9,
                    step=0.01,
                    help="Nível de confiança para intervalos"
                )
                
                n_iter_reamostragem = st.slider(
                    "Iterações Bootstrap:",
                    min_value=100,
                    max_value=5000,
                    value=2000,
                    step=100,
                    help="Número de iterações do bootstrap"
                )
            
            with col2_param:
                weight_type = st.selectbox(
                    "Tipo de Peso:",
                    ["Exponential", "Linear"],
                    help="Esquema de ponderação temporal"
                )
                
                # Fator de peso - desabilitado para peso linear
                factor = st.slider(
                    "Fator de Peso:",
                    min_value=1.01,
                    max_value=2.0,
                    value=1.15,
                    step=0.01,
                    help="Fator para ponderação exponencial" if weight_type == "Exponential" else "Não aplicável para peso linear",
                    disabled=(weight_type == "Linear")
                )
                
                remove_outliers = st.checkbox(
                    "Remover Outliers",
                    value=True,
                    help="Remove outliers antes da análise"
                )
            
            # Parâmetros avançados
            with st.sidebar.expander("🔧 Parâmetros Avançados"):
                perc_inf = st.slider("Percentil Inferior (%):", 0, 50, 25)
                perc_sup = st.slider("Percentil Superior (%):", 50, 100, 75)
            
            # Botão para executar análise
            if st.sidebar.button("🚀 Estimar VUR", type="primary"):
                
                # Verificar se há dados suficientes
                target_data = df_filtered[target].dropna()
                if len(target_data) < 3:
                    st.error("❌ Dados insuficientes para análise. Necessários pelo menos 3 pontos válidos.")
                else:
                    with st.spinner("⏳ Executando análise VUR..."):
                        try:
                            # Remover duplicatas
                            df_clean = df_filtered.drop_duplicates(subset=target, keep='first')
                            
                            # Criar analisador VUR
                            vur_analyzer = VUR(
                                df=df_clean,
                                target=target,
                                y_lim=y_lim,
                                remove_outliers=remove_outliers,
                                n_iter_reamostragem=n_iter_reamostragem,
                                nivel_de_confianca=nivel_de_confianca,
                                perc_inf=perc_inf,
                                perc_sup=perc_sup,
                                weight_type=weight_type,
                                factor=factor if weight_type == "Exponential" else 1.05  # Usar valor padrão para Linear
                            )
                            
                            # Executar análise
                            results = vur_analyzer.run_vur()
                            
                            # Desempacotar resultados
                            (y_clean, x_clean, date_normal, date_optimistic, 
                             date_pessimistic, intercept, slope, 
                             intercept_optimistic, slope_optimistic, 
                             intercept_pessimistic, slope_pessimistic) = results
                            
                            # Exibir resultados
                            st.success("✅ Análise concluída com sucesso!")
                            
                            # Métricas principais
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                st.metric(
                                    label="📅 Data Normal",
                                    value=date_normal.strftime("%Y-%m-%d") if pd.notna(date_normal) else "N/A"
                                )
                            
                            with col2:
                                st.metric(
                                    label="📅 Data Otimista",
                                    value=date_optimistic.strftime("%Y-%m-%d") if pd.notna(date_optimistic) else "N/A"
                                )
                            
                            with col3:
                                st.metric(
                                    label="📅 Data Pessimista",
                                    value=date_pessimistic.strftime("%Y-%m-%d") if pd.notna(date_pessimistic) else "N/A"
                                )
                            
                            # Gráfico principal
                            st.subheader("📈 Projeções VUR")
                            
                            # Preparar dados para o gráfico
                            x_max = x_clean.max()
                            x_future_max = x_max + 365  # Projeta 1 ano à frente
                            x_extended = np.linspace(x_clean.min(), x_future_max, 200)
                            x_extended_datetime = pd.to_datetime(x_extended, unit='D', origin='unix')
                            
                            y_normal = intercept + slope * x_extended
                            y_optimistic = intercept_optimistic + slope_optimistic * x_extended
                            y_pessimistic = intercept_pessimistic + slope_pessimistic * x_extended
                            
                            x_datetime = pd.to_datetime(x_clean, unit='D', origin='unix')
                            
                            # Criar gráfico
                            fig = go.Figure()
                            
                            # Pontos reais
                            fig.add_trace(go.Scatter(
                                x=x_datetime, 
                                y=y_clean, 
                                mode='markers', 
                                name='Dados Reais', 
                                marker=dict(color='black', size=6),
                                hovertemplate='Data: %{x}<br>Valor: %{y:.3f}<extra></extra>'
                            ))
                            
                            # Reta normal
                            fig.add_trace(go.Scatter(
                                x=x_extended_datetime, 
                                y=y_normal, 
                                mode='lines', 
                                name='Projeção Normal', 
                                line=dict(color='blue', width=2),
                                hovertemplate='Data: %{x}<br>Valor: %{y:.3f}<extra></extra>'
                            ))
                            
                            # Reta otimista
                            fig.add_trace(go.Scatter(
                                x=x_extended_datetime, 
                                y=y_optimistic, 
                                mode='lines', 
                                name='Projeção Otimista', 
                                line=dict(color='green', width=2, dash='dash'),
                                hovertemplate='Data: %{x}<br>Valor: %{y:.3f}<extra></extra>'
                            ))
                            
                            # Reta pessimista
                            fig.add_trace(go.Scatter(
                                x=x_extended_datetime, 
                                y=y_pessimistic, 
                                mode='lines', 
                                name='Projeção Pessimista', 
                                line=dict(color='red', width=2, dash='dot'),
                                hovertemplate='Data: %{x}<br>Valor: %{y:.3f}<extra></extra>'
                            ))
                            
                            # Linha do limite
                            fig.add_hline(
                                y=y_lim, 
                                line_dash="dash", 
                                line_color="orange",
                                annotation_text=f"Limite: {y_lim}",
                                annotation_position="bottom right"
                            )
                            
                            fig.update_layout(
                                title=f"Análise VUR - {target}",
                                xaxis_title='Data',
                                yaxis_title=target,
                                legend=dict(x=0.01, y=0.99),
                                template='plotly_white',
                                height=600,
                                hovermode='x unified'
                            )
                            
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Informações detalhadas
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.subheader("📊 Parâmetros da Regressão")
                                
                                params_df = pd.DataFrame({
                                    'Cenário': ['Normal', 'Otimista', 'Pessimista'],
                                    'Intercepto': [intercept, intercept_optimistic, intercept_pessimistic],
                                    'Inclinação': [slope, slope_optimistic, slope_pessimistic]
                                })
                                st.dataframe(params_df, use_container_width=True)
                            
                            with col2:
                                st.subheader("📅 Datas Projetadas")
                                
                                dates_df = pd.DataFrame({
                                    'Cenário': ['Normal', 'Otimista', 'Pessimista'],
                                    'Data Projetada': [
                                        date_normal.strftime("%Y-%m-%d") if pd.notna(date_normal) else "N/A",
                                        date_optimistic.strftime("%Y-%m-%d") if pd.notna(date_optimistic) else "N/A",
                                        date_pessimistic.strftime("%Y-%m-%d") if pd.notna(date_pessimistic) else "N/A"
                                    ],
                                    'Dias Restantes': [
                                        (date_normal - pd.Timestamp.now()).days if pd.notna(date_normal) else "N/A",
                                        (date_optimistic - pd.Timestamp.now()).days if pd.notna(date_optimistic) else "N/A",
                                        (date_pessimistic - pd.Timestamp.now()).days if pd.notna(date_pessimistic) else "N/A"
                                    ]
                                })
                                st.dataframe(dates_df, use_container_width=True)
                            
                            # Análises adicionais
                            st.subheader("📈 Análises Complementares")
                            
                            # Histograma da variável alvo
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                fig_hist = px.histogram(
                                    df_filtered, 
                                    x=target, 
                                    title=f"Distribuição de {target}",
                                    nbins=30
                                )
                                fig_hist.update_layout(height=400)
                                st.plotly_chart(fig_hist, use_container_width=True)
                            
                            with col2:
                                # Box plot da variável alvo
                                fig_box = px.box(
                                    df_filtered, 
                                    y=target, 
                                    title=f"Box Plot de {target}"
                                )
                                fig_box.update_layout(height=400)
                                st.plotly_chart(fig_box, use_container_width=True)
                            
                            # Série temporal completa
                            fig_ts = px.line(
                                df_filtered, 
                                y=target, 
                                title=f"Série Temporal - {target} (Período Selecionado)",
                                labels={'index': 'Data', target: target}
                            )
                            fig_ts.add_hline(
                                y=y_lim, 
                                line_dash="dash", 
                                line_color="orange",
                                annotation_text=f"Limite: {y_lim}"
                            )
                            fig_ts.update_layout(height=400)
                            st.plotly_chart(fig_ts, use_container_width=True)
                            
                            # Estatísticas da análise
                            st.subheader("📋 Resumo da Análise")
                            
                            summary_data = {
                                "Métrica": [
                                    "Pontos de dados utilizados",
                                    "Outliers removidos",
                                    "Inclinação média (unidades/dia)",
                                    "Valor atual estimado",
                                    "Distância do limite",
                                    "Taxa de variação (%/ano)"
                                ],
                                "Valor": [
                                    len(y_clean),
                                    len(df_filtered[target].dropna()) - len(y_clean) if remove_outliers else 0,
                                    f"{slope:.6f}",
                                    f"{intercept + slope * x_clean.max():.3f}",
                                    f"{abs(y_lim - (intercept + slope * x_clean.max())):.3f}",
                                    f"{(slope * 365 / (intercept + slope * x_clean.max()) * 100):.2f}" if (intercept + slope * x_clean.max()) != 0 else "N/A"
                                ]
                            }
                            
                            summary_df = pd.DataFrame(summary_data)
                            st.dataframe(summary_df, use_container_width=True)
                            
                        except Exception as e:
                            st.error(f"❌ Erro durante a análise: {str(e)}")
                            st.exception(e)
        else:
            st.warning("⚠️ Nenhuma coluna numérica encontrada no arquivo.")
            
    except Exception as e:
        st.error(f"❌ Erro ao carregar o arquivo: {str(e)}")
        st.info("💡 Verifique se o arquivo está no formato correto (CSV com índice de datas)")

else:
    st.info("👆 Carregue um arquivo CSV para começar a análise")
    
    # Exemplo de formato esperado
    with st.expander("ℹ️ Formato do arquivo esperado"):
        st.markdown("""
        **O arquivo CSV deve ter:**
        - Primeira coluna: Índice com datas (formato reconhecível pelo pandas)
        - Demais colunas: Variáveis numéricas para análise
        
        **Exemplo:**
        ```
        Date,Variable1,Variable2,Variable3
        2023-01-01,1.2,2.3,3.4
        2023-01-02,1.3,2.4,3.5
        2023-01-03,1.4,2.5,3.6
        ```
        """)

# Footer
st.markdown("---")
st.markdown("🔬 **Análise VUR** - Desenvolvido para análise de Vida Útil Remanescente")
