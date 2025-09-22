"""
RAG + Pandas demo:
- Carrega 3 planilhas (vendas, funcionarios, notas)
- Constrói "documentos" em texto a partir das linhas (para recuperação semântica)
- Cria embeddings com sentence-transformers e indexa com FAISS (ou NearestNeighbors)
- Heurística simples: se a pergunta pede um cálculo tabular -> responde com pandas
  senão -> faz RAG + LLM (OpenAI opcional, ou transformers local)

Para usar OpenAI:
  export OPENAI_API_KEY="sua_chave"
  ajuste o NOME_DO_MODELO abaixo (ex.: "gpt-4o-mini" ou outro)

Para usar local (transformers), baixe um modelo leve instrutivo (ex.: "microsoft/Phi-3-mini-4k-instruct")
  e ajuste USE_LOCAL_LLM=True e MODEL_LOCAL.

"""

import os
import re
from pathlib import Path
import pandas as pd
import numpy as np

# ---------- Config ----------
BASE = Path("./data/")
ARQ_VENDAS = BASE / "vendas.xlsx"
ARQ_FUNC   = BASE / "funcionarios.xlsx"
ARQ_NOTAS  = BASE / "notas.xlsx"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_USE_FAISS = True  # se não tiver faiss, cai para NearestNeighbors
TOP_K = 5

# LLM via OpenAI (opcional)
USE_OPENAI = bool(os.environ.get("OPENAI_API_KEY"))
OPENAI_MODEL = "gpt-4o-mini"  # ajuste p/ o que você tiver acesso

# LLM local (opcional)
USE_LOCAL_LLM = False
MODEL_LOCAL = "microsoft/Phi-3-mini-4k-instruct"  # exemplo
MAX_TOKENS_LOCAL = 384

# ---------- Imports tardios ----------
from sentence_transformers import SentenceTransformer
try:
    if INDEX_USE_FAISS:
        import faiss  # type: ignore
except Exception:
    INDEX_USE_FAISS = False

from sklearn.neighbors import NearestNeighbors

# OpenAI SDK novo (>=1.0.0)
try:
    from openai import OpenAI
    openai_client = OpenAI() if USE_OPENAI else None
except Exception:
    openai_client = None
    USE_OPENAI = False

# Transformers local (opcional)
if USE_LOCAL_LLM:
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    tok = AutoTokenizer.from_pretrained(MODEL_LOCAL)
    mdl = AutoModelForCausalLM.from_pretrained(MODEL_LOCAL, device_map="auto", torch_dtype="auto")
    gen = pipeline("text-generation", model=mdl, tokenizer=tok, max_new_tokens=MAX_TOKENS_LOCAL)


# ---------- 1) Carregar dados ----------
def load_data():
    df_v = pd.read_excel(ARQ_VENDAS)
    df_f = pd.read_excel(ARQ_FUNC)
    df_n = pd.read_excel(ARQ_NOTAS)

    # Normalizações úteis
    if "Data" in df_v.columns:
        df_v["Data"] = pd.to_datetime(df_v["Data"], errors="coerce")
        df_v["Faturamento"] = df_v["Quantidade"] * df_v["Preço_Unitário"]
        df_v["AnoMes"] = df_v["Data"].dt.to_period("M").astype(str)
    if "Admissao" in df_f.columns:
        df_f["Admissao"] = pd.to_datetime(df_f["Admissao"], errors="coerce")
        # tempo de casa em anos (aprox)
        df_f["TempoDeCasa_anos"] = (pd.Timestamp("today") - df_f["Admissao"]).dt.days / 365.25

    return df_v, df_f, df_n


# ---------- 2) Construir documentos textuais ----------
def rows_to_docs(df: pd.DataFrame, table_name: str):
    docs = []
    for idx, row in df.iterrows():
        as_text = "; ".join([f"{c}={row[c]}" for c in df.columns])
        docs.append({
            "id": f"{table_name}:{idx}",
            "table": table_name,
            "text": f"[{table_name}] {as_text}"
        })
    return docs


# ---------- 3) Embeddings + Index ----------
class Retriever:
    def __init__(self, texts):
        self.model = SentenceTransformer(EMBED_MODEL)
        self.texts = texts
        self.emb = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

        if INDEX_USE_FAISS:
            dim = self.emb.shape[1]
            self.index = faiss.IndexFlatIP(dim)  # dot-prod
            # normalizar para sim cos?
            faiss.normalize_L2(self.emb)
            self.index.add(self.emb)
            self.use_faiss = True
        else:
            self.nn = NearestNeighbors(n_neighbors=min(10, len(texts)), metric="cosine")
            self.nn.fit(self.emb)
            self.use_faiss = False

    def search(self, query, top_k=5):
        q = self.model.encode([query], convert_to_numpy=True)
        if self.use_faiss:
            faiss.normalize_L2(q)
            D, I = self.index.search(q, top_k)
            scores = D[0].tolist()
            idxs = I[0].tolist()
        else:
            dists, idxs = self.nn.kneighbors(q, n_neighbors=top_k, return_distance=True)
            # converter para “similaridade” simples
            scores = [1 - d for d in dists[0].tolist()]
            idxs = idxs[0].tolist()
        return idxs, scores


# ---------- 4) Heurística: pergunta exige pandas ou LLM? ----------
NUMERIC_HINTS = [
    "total", "média", "medio", "média", "soma", "sum", "quantidade",
    "por produto", "por departamento", "faturamento", "maior", "top",
    "mínimo", "máximo", "min", "max", "count", "contagem"
]

def looks_tabular(query: str) -> bool:
    q = query.lower()
    return any(h in q for h in NUMERIC_HINTS) or bool(re.search(r"\d{4}-\d{2}", q))


# ---------- 5 Execução pandas para perguntas tabulares ----------
def answer_with_pandas(query: str, df_v, df_f, df_n):
    q = query.lower()

    # exemplos simples (edite/expanda conforme seu caso):
    if "faturamento total" in q:
        val = df_v["Faturamento"].sum()
        return f"Faturamento total (todas as vendas): {val:,.2f}"

    if "faturamento por produto" in q or "por produto" in q:
        agg = df_v.groupby("Produto", as_index=False)["Faturamento"].sum().sort_values("Faturamento", ascending=False)
        return "Faturamento por produto:\n" + agg.to_string(index=False)

    if "salário médio" in q or "salario medio" in q:
        agg = df_f.groupby("Departamento", as_index=False)["Salario"].mean().rename(columns={"Salario":"Salario_Medio"})
        return "Salário médio por departamento:\n" + agg.to_string(index=False)

    if "aprovado" in q or "reprovado" in q or "média dos alunos" in q:
        # se não existir, calcula
        if "Situacao" not in df_n.columns:
            df_n["Situacao"] = df_n["Media"].apply(lambda x: "Aprovado" if x >= 7 else "Reprovado")
        counts = df_n["Situacao"].value_counts().to_frame("Quantidade")
        return "Situação dos alunos (Aprovado/Reprovado):\n" + counts.to_string()

    # filtro por mês
