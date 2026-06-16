import pandas as pd
import glob
import os

# ==========================================
# CONFIGURAÇÃO DE CAMINHOS
# ==========================================
diretorio_raiz = "./" 

agravos_mapeamento = {
    'Dengue': 'Dengue',
    'Chikungunya': 'Chikungunya'
}

# ==========================================
# DEFINIÇÃO DAS COLUNAS DE INTERESSE
# ==========================================
colunas_sintomas = [
    'FEBRE', 'MIALGIA', 'CEFALEIA', 'EXANTEMA', 'VOMITO', 
    'NAUSEA', 'DOR_COSTAS', 'CONJUNTVIT', 'ARTRITE', 
    'ARTRALGIA', 'PETEQUIA_N', 'LEUCOPENIA', 'LACO', 'DOR_RETRO'
]

colunas_demograficas = ['NU_IDADE_N', 'CS_SEXO']
coluna_filtro = ['CLASSI_FIN']
todas_colunas_leitura = colunas_demograficas + colunas_sintomas + coluna_filtro

# ==========================================
# FUNÇÃO PARA CORRIGIR A IDADE DO SINAN
# ==========================================
def converter_idade_sinan(idade_codificada):
    try:
        if pd.isna(idade_codificada):
            return pd.NA
        
        # Converte para string tirando o ponto flutuante (ex: 4003.0 -> 4003)
        idade_str = str(int(float(idade_codificada)))
        
        if len(idade_str) < 4:
            return pd.NA
            
        prefixo = idade_str[0]       # Primeiro dígito determina a unidade (dia, mês, ano...)
        valor = int(idade_str[1:])   # Os três últimos são a quantidade
        
        if prefixo == '4':   # 4 = Anos
            return valor
        elif prefixo == '3': # 3 = Meses (vira 0 anos para a rede neural)
            return 0
        elif prefixo == '2': # 2 = Dias (vira 0 anos)
            return 0
        elif prefixo == '1': # 1 = Horas (vira 0 anos)
            return 0
        else:
            return pd.NA
    except:
        return pd.NA

# ==========================================
# PROCESSAMENTO DOS ARQUIVOS
# ==========================================
dados_consolidados = []

for pasta, nome_agravo in agravos_mapeamento.items():
    caminho_busca = os.path.join(diretorio_raiz, pasta, "**", "*.csv")
    arquivos = glob.glob(caminho_busca, recursive=True)
    
    print(f"-> Lendo {nome_agravo}: {len(arquivos)} itens encontrados.")
    
    for arquivo in arquivos:
        # Ignora se o caminho for uma pasta (evita o erro Is a directory)
        if os.path.isdir(arquivo):
            continue
            
        try:
            # Lendo com separador vírgula conforme seu exemplo real
            df = pd.read_csv(
                arquivo, 
                sep=",", 
                usecols=lambda c: c in todas_colunas_leitura,
                low_memory=False, 
                encoding='iso-8859-1'
            )

            # Verifica se as colunas principais foram capturadas
            if not any(col in df.columns for col in colunas_demograficas):
                print(f"   [Aviso] Arquivo {os.path.basename(arquivo)} não possui as colunas esperadas. Pulando.")
                continue

            df['AGRAVO_ORIGINAL'] = nome_agravo
            dados_consolidados.append(df)
            print(f"   Arquivo processado com sucesso: {os.path.basename(arquivo)}")
            
        except Exception as e:
            print(f"   Erro ao processar o arquivo {arquivo}: {e}")

if not dados_consolidados:
    print("\n[Erro Crítico] Nenhum dado foi carregado. Verifique os arquivos.")
    exit()

print("\nUnificando todos os arquivos em um único DataFrame...")
df_final = pd.concat(dados_consolidados, ignore_index=True)

# ==========================================
# FILTRAGEM E LIMPEZA PARA REDES NEURAIS
# ==========================================
print("Iniciando a limpeza de dados para Machine Learning...")

# 1. Filtrar apenas casos CONFIRMADOS (remove nulos e descartados/valor 5)
if 'CLASSI_FIN' in df_final.columns:
    linhas_antes = df_final.shape[0]
    df_final = df_final[df_final['CLASSI_FIN'].notna() & (df_final['CLASSI_FIN'] != 5) & (df_final['CLASSI_FIN'] != 5.0)]
    linhas_depois = df_final.shape[0]
    print(f"   Casos descartados/indeterminados removidos: {linhas_antes - linhas_depois} linhas.")
    df_final.drop(columns=['CLASSI_FIN'], inplace=True)

# 2. Corrigir a Idade do Padrão Sinan para Idade Real
print("   Convertendo idades codificadas do Sinan para idades reais...")
if 'NU_IDADE_N' in df_final.columns:
    df_final['NU_IDADE_N'] = df_final['NU_IDADE_N'].apply(converter_idade_sinan)

# 3. Tratando os valores dos sintomas (1=Sim, 2=Não -> 0, 9=Ignorado -> NA)
print("   Convertendo sintomas para formato binário (0 e 1)...")
colunas_sintomas_presentes = [c for c in colunas_sintomas if c in df_final.columns]
for sintoma in colunas_sintomas_presentes:
    df_final[sintoma] = df_final[sintoma].replace({2: 0, 2.0: 0, 9: pd.NA, 9.0: pd.NA})

# 4. Tratando dados faltantes (Drop total de NaNs)
print("   Removendo linhas com dados ausentes ou ignorados...")
colunas_demograficas_presentes = [c for c in colunas_demograficas if c in df_final.columns]
df_final.dropna(subset=colunas_sintomas_presentes + colunas_demograficas_presentes, inplace=True)

# ==========================================
# SALVAMENTO DO DATASET FINAL
# ==========================================
nome_saida = "dataset_treino_redes_neurais.csv"
df_final.to_csv(nome_saida, index=False, sep=";")

print(f"\n==============================================")
print(f"CONCLUÍDO COM SUCESSO!")
print(f"Total de registros limpos para treino: {df_final.shape[0]}")
print(f"Colunas geradas: {list(df_final.columns)}")
print(f"Distribuição das classes:")
print(df_final['AGRAVO_ORIGINAL'].value_counts())
print(f"Arquivo salvo em: {nome_saida}")
print(f"==============================================")