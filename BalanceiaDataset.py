import pandas as pd
import numpy as np

# Caminhos dos arquivos
arquivo_original = "dataset_treino_redes_neurais.csv"
arquivo_balanceado = "dataset_treino_balanceado.csv"

print("1. Identificando a distribuição das classes sem carregar todo o arquivo...")
# CORREÇÃO: Adicionado sep=";" para o Pandas mapear as colunas corretamente
coluna_alvo = pd.read_csv(arquivo_original, sep=";", usecols=['AGRAVO_ORIGINAL'])

# Encontra os índices (linhas) onde cada doença está
indices_chik = coluna_alvo[coluna_alvo['AGRAVO_ORIGINAL'] == 'Chikungunya'].index.values
indices_dengue = coluna_alvo[coluna_alvo['AGRAVO_ORIGINAL'] == 'Dengue'].index.values

total_chik = len(indices_chik)
total_dengue = len(indices_dengue)

print(f"   Total Chikungunya: {total_chik}")
print(f"   Total Dengue original: {total_dengue}")

print("\n2. Executando o Undersampling aleatório na Dengue...")
np.random.seed(42) 

# Escolhe aleatoriamente a mesma quantidade de índices da Chikungunya dentro do universo da Dengue
indices_dengue_sorteados = np.random.choice(indices_dengue, size=total_chik, replace=False)

# Junta os índices fixos de Chikungunya com os sorteados de Dengue e ordena
indices_finais_treino = np.sort(np.concatenate([indices_chik, indices_dengue_sorteados]))

del coluna_alvo

print(f"   Total de linhas no novo dataset balanceado: {len(indices_finais_treino)}")

print("\n3. Criando o arquivo balanceado final em lotes (chunks)...")
conjunto_indices_filtrados = set(indices_finais_treino)

# Mantido sep=";" para a leitura dos blocos
chunks = pd.read_csv(arquivo_original, sep=";", chunksize=100000, low_memory=False)

primeiro_bloco = True
contador_linhas = 0
linha_atual_global = 0

for chunk in chunks:
    tamanho_chunk = chunk.shape[0]
    indices_do_chunk = range(linha_atual_global, line_atual_global + tamanho_chunk) if 'line_atual_global' in locals() else range(linha_atual_global, linha_atual_global + tamanho_chunk)
    
    linhas_para_manter = [i in conjunto_indices_filtrados for i in indices_do_chunk]
    chunk_filtrado = chunk[linhas_para_manter]
    
    if chunk_filtrado.shape[0] > 0:
        if primeiro_bloco:
            chunk_filtrado.to_csv(arquivo_balanceado, index=False, sep=";", mode='w')
            primeiro_bloco = False
        else:
            chunk_filtrado.to_csv(arquivo_balanceado, index=False, sep=";", mode='a', header=False)
            
        contador_linhas += chunk_filtrado.shape[0]
        
    linha_atual_global += tamanho_chunk

print(f"\n==============================================")
print(f"DATASET BALANCEADO COM SUCESSO!")
print(f"Arquivo gerado: {arquivo_balanceado}")
print(f"Registros de Dengue: {total_chik}")
print(f"Registros de Chikungunya: {total_chik}")
print(f"Total final: {contador_linhas} linhas")
print(f"==============================================")