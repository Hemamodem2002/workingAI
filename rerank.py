"""
rerank.py
- Re-rank fetched PubMed articles using the SAME embedding model used in RAG.
"""
import requests
requests.packages.urllib3.disable_warnings()
requests.get = lambda *args, **kwargs: requests.sessions.Session().get(*args, **{**kwargs, "verify": False})
from typing import List, Dict, Any
import numpy as np
import httpx
from langchain_openai import OpenAIEmbeddings

# -------- Load the SAME embedding model as RAG --------

_client = httpx.Client(verify=False)

embedding_model = OpenAIEmbeddings(
    base_url="https://genailab.tcs.in",
    model="azure/genailab-maas-text-embedding-3-large",
    api_key="sk-9Reh1PSAjaMI_iegAxUoSQ",
    http_client=_client,
)


# -------- Rerank using cosine similarity --------

def rerank_articles(query: str, articles: List[Dict[str, Any]], top_k: int = 10) -> List[Dict[str, Any]]:
    """
    Rerank articles by cosine similarity between query and article abstract.
    Uses enterprise OpenAI embeddings (same as RAG).
    """
    if not articles:
        return []

    abstracts = [a.get("abstract") or a.get("title") or "" for a in articles]

    # Generate embeddings
    q_emb = np.array(embedding_model.embed_query(query))
    doc_embs = np.array(embedding_model.embed_documents(abstracts))

    # Cosine similarity vectorized
    q_norm = np.linalg.norm(q_emb)
    doc_norms = np.linalg.norm(doc_embs, axis=1)
    sims = np.dot(doc_embs, q_emb) / (doc_norms * q_norm + 1e-8)

    # Attach scores
    for i, a in enumerate(articles):
        a["score"] = float(sims[i])

    # Sort & return
    ranked = sorted(articles, key=lambda x: x["score"], reverse=True)
    return ranked[:min(top_k, len(ranked))]
