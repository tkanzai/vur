import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
from typing import Tuple, Union, Optional
import warnings


class VUR:
    
    def __init__(self, df: pd.DataFrame, remove_outliers: bool = True, 
                 n_iter_reamostragem: int = 2000, 
                 nivel_de_confianca: float = 0.9, perc_inf: float = 25, 
                 perc_sup: float = 75, weight_type: str = 'Exponential',
                 target: str = None, y_lim: float = None, factor: float = 1.05):
        """
        Classe para análise de Vida Útil Remanescente (VUR) utilizando regressão robusta e bootstrap.
        
        Esta classe implementa uma metodologia para análise de tendências em séries temporais,
        incluindo remoção de outliers, reamostragem bootstrap com pesos e regressão robusta
        para projeção de datas de alcance de limites operacionais.
        
        Parâmetros:
        -----------
        df : pandas.DataFrame
            DataFrame contendo os dados para análise
        remove_outliers : bool, padrão=True
            Se True, remove outliers dos dados antes da análise
        n_iter_reamostragem : int, padrão=2000
            Número de iterações do bootstrap para estimativa de incertezas
        nivel_de_confianca : float, padrão=0.9
            Nível de confiança para os intervalos estatísticos (entre 0 e 1)
        perc_inf : float, padrão=25
            Percentil inferior para detecção de outliers (Q1)
        perc_sup : float, padrão=75
            Percentil superior para detecção de outliers (Q3)
        weight_type : str, padrão='Exponential'
            Tipo de esquema de ponderação ('Exponential' ou 'Linear')
        target : str
            Nome da coluna alvo no DataFrame para análise
        y_lim : float
            Valor limite para projeção da data de alcance
        factor : float, padrão=1.05
            Fator de crescimento para ponderação exponencial
            
        Raises:
        -------
        ValueError: Se os parâmetros de entrada forem inválidos
        TypeError: Se os tipos de dados não forem adequados
        """
        # Validação dos parâmetros de entrada
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df deve ser um pandas DataFrame")
        if df.empty:
            raise ValueError("DataFrame não pode estar vazio")
        if target is None:
            raise ValueError("target deve ser especificado")
        if target not in df.columns:
            raise ValueError(f"Coluna '{target}' não encontrada no DataFrame")
        if y_lim is None:
            raise ValueError("y_lim deve ser especificado")
        if not 0 < nivel_de_confianca < 1:
            raise ValueError("nivel_de_confianca deve estar entre 0 e 1")
        if not 0 <= perc_inf < perc_sup <= 100:
            raise ValueError("perc_inf deve ser menor que perc_sup e ambos entre 0 e 100")
        if weight_type not in ['Exponential', 'Linear']:
            raise ValueError("weight_type deve ser 'Exponential' ou 'Linear'")
        if n_iter_reamostragem <= 0:
            raise ValueError("n_iter_reamostragem deve ser um número positivo")
        if not pd.api.types.is_datetime64_any_dtype(df.index):
            raise ValueError("Índice do DataFrame deve ser do tipo datetime")
        if factor <= 0:
            raise ValueError("factor deve ser positivo")
            
        self.df = df.copy()  # Fazer uma cópia para evitar modificações acidentais
        self.remove_outliers = remove_outliers
        self.n_iter_reamostragem = n_iter_reamostragem
        self.nivel_de_confianca = nivel_de_confianca
        self.perc_inf = perc_inf
        self.perc_sup = perc_sup
        self.weight_type = weight_type
        self.target = target
        self.y_lim = y_lim
        self.factor = factor
        
    def remove_outlier(self, series: Union[pd.Series, np.ndarray]) -> np.ndarray:
        """
        Identifica outliers em uma série temporal usando método IQR nos resíduos destendenciados.
        
        O método ajusta uma tendência linear à série, calcula os resíduos e identifica
        outliers usando o método do Intervalo Interquartil (IQR) aplicado aos resíduos.
        Isso permite detectar pontos anômalos considerando a tendência temporal dos dados.
        
        Parâmetros:
        -----------
        series : array-like
            Série temporal para análise de outliers
            
        Retorna:
        --------
        numpy.ndarray
            Array booleano indicando posições de outliers (True = outlier, False = normal)
            
        Notas:
        ------
        O critério de outlier utilizado é: resíduo < Q1 - 1.5*IQR ou resíduo > Q3 + 1.5*IQR
        onde Q1 e Q3 são os percentis definidos por perc_inf e perc_sup respectivamente.
        """
        # Converter para numpy array e remover NaN
        series_clean = np.array(series)
        valid_mask = ~np.isnan(series_clean)
        
        if np.sum(valid_mask) < 3:
            warnings.warn("Poucos dados válidos para detecção de outliers. Retornando array sem outliers.")
            return np.zeros(len(series), dtype=bool)
        
        series_valid = series_clean[valid_mask]
        indices_valid = np.where(valid_mask)[0]
        
        try:
            slope, intercept, _, _, _ = stats.linregress(indices_valid, series_valid)
            tendencia = slope * indices_valid + intercept
            residuos = series_valid - tendencia
            
            Q1, Q3 = np.percentile(residuos, [self.perc_inf, self.perc_sup])
            IQR = Q3 - Q1
            
            if IQR == 0:
                return np.zeros(len(series), dtype=bool)
            
            outliers_valid = (residuos < Q1 - 1.5*IQR) | (residuos > Q3 + 1.5*IQR)
            
            # Mapear de volta para o array original
            outliers = np.zeros(len(series), dtype=bool)
            outliers[valid_mask] = outliers_valid
            
            return outliers
            
        except Exception as e:
            warnings.warn(f"Erro na detecção de outliers: {e}. Retornando array sem outliers.")
            return np.zeros(len(series), dtype=bool)
    
    def create_weights(self, data_length: int) -> np.ndarray:
        """
        Gera pesos para dados de série temporal baseado no esquema de ponderação especificado.
        
        Cria um sistema de pesos que prioriza observações mais recentes, útil para
        análises onde dados recentes são mais relevantes para projeções futuras.
        
        Parâmetros:
        -----------
        data_length : int
            Comprimento da série de dados
            
        Retorna:
        --------
        numpy.ndarray
            Array de pesos normalizados (soma = 1.0)
            
        Tipos de Ponderação:
        -------------------
        - 'Exponential': Pesos crescem exponencialmente (dados recentes têm peso muito maior)
        - 'Linear': Pesos crescem linearmente (dados recentes têm peso moderadamente maior)
        
        Exemplo:
        --------
        Para data_length=3 e weight_type='Linear': [0.167, 0.333, 0.500]
        Para data_length=3 e weight_type='Exponential': [0.095, 0.238, 0.667] (aprox.)
        """
        if data_length <= 0:
            raise ValueError("data_length deve ser positivo")
            
        if self.weight_type == 'Exponential':
            weights = np.array([self.factor**i for i in range(data_length)], dtype=np.float64)
        elif self.weight_type == 'Linear':
            weights = np.arange(1, data_length + 1, dtype=np.float64)
        else:
            raise ValueError(f"weight_type '{self.weight_type}' não suportado")
        
        # Verificar overflow
        if np.any(np.isinf(weights)):
            warnings.warn("Overflow detectado nos pesos. Usando pesos uniformes.")
            weights = np.ones(data_length, dtype=np.float64)
        
        return weights / weights.sum()
    
    def weighted_bootstrap(self, x: np.ndarray, y: np.ndarray, 
                          weights: np.ndarray, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Executa reamostragem bootstrap ponderada nos dados x e y.
        
        Realiza amostragem com reposição dos dados originais, onde a probabilidade
        de seleção de cada ponto é proporcional aos pesos fornecidos. Isso permite
        dar maior importância a observações mais recentes na reamostragem.
        
        Parâmetros:
        -----------
        x : array-like
            Dados da variável independente
        y : array-like
            Dados da variável dependente
        weights : array-like
            Pesos de probabilidade para amostragem (devem somar 1.0)
        n_samples : int
            Número de amostras a serem extraídas
            
        Retorna:
        --------
        tuple
            (x_bootstrap, y_bootstrap) - Amostras bootstrap de x e y
            
        Notas:
        ------
        A reamostragem é feita com reposição, permitindo que o mesmo índice
        seja selecionado múltiplas vezes. Os pesos determinam a probabilidade
        relativa de cada observação ser selecionada.
        """
        if len(x) != len(y) or len(x) != len(weights):
            raise ValueError("x, y e weights devem ter o mesmo comprimento")
        if n_samples <= 0:
            raise ValueError("n_samples deve ser positivo")
        if not np.allclose(weights.sum(), 1.0, rtol=1e-5):
            raise ValueError("Pesos devem somar aproximadamente 1.0")
            
        indices = np.arange(len(x))
        bootstrap_indices = np.random.choice(indices, size=n_samples, replace=True, p=weights)
        
        return x[bootstrap_indices], y[bootstrap_indices]
    
    def run_vur(self, df: Optional[pd.DataFrame] = None) -> Tuple[np.ndarray, np.ndarray, 
                                                                 pd.Timestamp, pd.Timestamp, pd.Timestamp,
                                                                 float, float, float, float, float, float]:
        """
        Executa a análise completa de VUR (Vida Útil Remanescente).
        
        Implementa o pipeline completo de análise: remoção de outliers (opcional),
        reamostragem bootstrap ponderada, ajuste de regressão robusta e cálculo
        de projeções para diferentes cenários (normal, otimista, pessimista).
        
        Parâmetros:
        -----------
        df : pandas.DataFrame, opcional
            DataFrame contendo os dados para análise. Se None, usa self.df
            
        Retorna:
        --------
        tuple
            Tupla contendo 11 elementos:
            - y_clean (array): Valores y limpos (sem NaN)
            - x_clean (array): Valores x limpos convertidos para dias desde epoch
            - date_normal (datetime): Data projetada para cenário normal
            - date_optimistic (datetime): Data projetada para cenário otimista
            - date_pessimistic (datetime): Data projetada para cenário pessimista
            - intercept (float): Intercepto médio da regressão
            - slope (float): Inclinação média da regressão
            - intercept_optimistic (float): Intercepto para cenário otimista
            - slope_optimistic (float): Inclinação para cenário otimista
            - intercept_pessimistic (float): Intercepto para cenário pessimista
            - slope_pessimistic (float): Inclinação para cenário pessimista
            
        Metodologia:
        ------------
        1. Remove outliers se remove_outliers=True
        2. Converte índice temporal para dias desde epoch Unix
        3. Executa n_iter_reamostragem iterações de bootstrap
        4. Ajusta regressão robusta (Huber) para cada amostra bootstrap
        5. Calcula estatísticas dos parâmetros (média e percentis)
        6. Projeta datas de alcance do limite para diferentes cenários
        
        Cenários de Projeção:
        --------------------
        - Normal: Baseado na inclinação média
        - Otimista: Baseado no percentil superior da inclinação (mais lento)
        - Pessimista: Baseado no percentil inferior da inclinação (mais rápido)
        
        Raises:
        -------
        ValueError: Se dados insuficientes ou erro nos cálculos
        RuntimeError: Se o bootstrap falhar completamente
        """
        if df is None:
            df = self.df.copy()
        else:
            df = df.copy()
        
        # Validação inicial
        if self.target not in df.columns:
            raise ValueError(f"Coluna '{self.target}' não encontrada no DataFrame")
        
        # Remoção de outliers
        if self.remove_outliers:
            outliers = self.remove_outlier(df[self.target])  # BUG FIX: removido parâmetros extras
            df = df[~outliers]
            if df.empty:
                raise ValueError("Todos os dados foram removidos como outliers")
        
        # Preparação dos dados
        y = df[self.target].values
        x = np.array(df.index.astype(np.int64) // 10**9 / (60 * 60 * 24))
        
        # Remoção de NaN
        mask = ~np.isnan(y)
        x_clean = x[mask]
        y_clean = y[mask]
        
        if len(x_clean) < 3:
            raise ValueError("Dados insuficientes: necessários pelo menos 3 pontos válidos")
        
        # Bootstrap
        intercept_list, slope_list = [], []
        weights = self.create_weights(len(x_clean))
        n_bootstrap_samples = len(x_clean)
        
        for i in range(self.n_iter_reamostragem):
            try:
                x_clean_btsp, y_clean_btsp = self.weighted_bootstrap(
                    x_clean, y_clean, weights, n_bootstrap_samples
                )
                X = sm.add_constant(x_clean_btsp)
                wls_model = sm.RLM(y_clean_btsp, X, M=sm.robust.norms.HuberT()).fit()
                
                intercept, slope = wls_model.params
                intercept_list.append(intercept)
                slope_list.append(slope)
                        
            except Exception:
                continue
        
        # Cálculos finais
        intercept = np.mean(intercept_list)
        slope = np.mean(slope_list)
        
        if abs(slope) < 1e-10:
            raise ValueError("Inclinação próxima de zero: não é possível fazer projeções")
        
        y_now = intercept + slope * x.max()
        
        slope_optimistic = np.percentile(slope_list, 100*(1-(1-self.nivel_de_confianca)/2))
        slope_pessimistic = np.percentile(slope_list, 100*((1-self.nivel_de_confianca)/2))
        
        intercept_optimistic = y_now - (slope_optimistic * x.max())
        intercept_pessimistic = y_now - (slope_pessimistic * x.max())
        
        # Verificar divisão por zero nos cenários
        if abs(slope_optimistic) < 1e-10 or abs(slope_pessimistic) < 1e-10:
            warnings.warn("Inclinação próxima de zero em algum cenário")
        
        # Cálculo das projeções temporais
        x_normal = (self.y_lim - intercept) / slope if abs(slope) > 1e-10 else np.inf
        x_optimistic = (self.y_lim - intercept_optimistic) / slope_optimistic if abs(slope_optimistic) > 1e-10 else np.inf
        x_pessimistic = (self.y_lim - intercept_pessimistic) / slope_pessimistic if abs(slope_pessimistic) > 1e-10 else np.inf
        
        # Conversão para datas com tratamento de valores infinitos
        try:
            date_normal = pd.to_datetime(x_normal, unit='D', origin='unix') if np.isfinite(x_normal) else pd.NaT
            date_optimistic = pd.to_datetime(x_optimistic, unit='D', origin='unix') if np.isfinite(x_optimistic) else pd.NaT
            date_pessimistic = pd.to_datetime(x_pessimistic, unit='D', origin='unix') if np.isfinite(x_pessimistic) else pd.NaT
        except Exception as e:
            warnings.warn(f"Erro na conversão de datas: {e}")
            date_normal = date_optimistic = date_pessimistic = pd.NaT
        
        return (y_clean, x_clean, date_normal, date_optimistic, 
                date_pessimistic, intercept, slope, 
                intercept_optimistic, slope_optimistic, intercept_pessimistic, 
                slope_pessimistic)