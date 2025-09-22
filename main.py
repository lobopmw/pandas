import pandas as pd
from pathlib import Path

# Caminhos dos arquivos (ajuste se necessário)
BASE = Path("./data/")   # use "." se os arquivos estiverem na mesma pasta
arq_vendas = BASE / "vendas.xlsx"
arq_func = BASE / "funcionarios.xlsx"
arq_notas = BASE / "notas.xlsx"

# Ler planilhas
df_vendas = pd.read_excel(arq_vendas)
df_func = pd.read_excel(arq_func)
df_notas = pd.read_excel(arq_notas)

print("\n--- VENDAS ---")
print(df_vendas.head())

print("\n--- FUNCIONÁRIOS ---")
print(df_func.head())

print("\n--- NOTAS ---")
print(df_notas.head())

# Criar coluna Faturamento
df_vendas["Faturamento"] = df_vendas["Quantidade"] * df_vendas["Preço_Unitário"]

# Agrupar faturamento por produto
fat_produto = df_vendas.groupby("Produto")["Faturamento"].sum().reset_index()
print("\nFaturamento total por produto:")
print(fat_produto)

# Salário médio por departamento
sal_dep = df_func.groupby("Departamento")["Salario"].mean().reset_index()
print("\nSalário médio por departamento:")
print(sal_dep)

# Situação dos alunos
df_notas["Situacao"] = df_notas["Media"].apply(lambda x: "Aprovado" if x >= 7 else "Reprovado")
print("\nNotas dos alunos com situação:")
print(df_notas)

# Exportar resultados
fat_produto.to_csv("data/resultado/resultado_faturamento.csv", index=False)
sal_dep.to_csv("data/resultado/resultado_salarios.csv", index=False)
df_notas.to_csv("data/resultado/resultado_notas.csv", index=False)

print("\nArquivos exportados: resultado_faturamento.csv, resultado_salarios.csv, resultado_notas.csv")
