"""
app.py (FastAPI)
- POST /ask  { "query": "..." } -> runs full pipeline:
   1) convert query -> MeSH terms
   2) fetch PubMed articles
   3) rerank articles
   4) build Chroma vectordb
   5) query RAG LLM for answer
   6) apply guardrails (rules.yaml)

Start:
  uvicorn app:app --reload --port 8000
"""

import os
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
from dotenv import load_dotenv
from vector_db import get_vector_db, build_vector_db



load_dotenv()

from pubmed_fetch import convert_to_mesh, fetch_pubmed_articles
from rerank import rerank_articles
from rag_pipeline import build_vector_db, query_rag

# load guard rules
RULES_PATH = os.path.join("guardrails", "rules.yaml")
if os.path.exists(RULES_PATH):
    with open(RULES_PATH, "r", encoding="utf-8") as f:
        _rules_yaml = yaml.safe_load(f)
else:
    _rules_yaml = {"rules": []}

def check_guardrails_text(text: str):
    """
    Check text against pattern-based guard rules loaded from the YAML file.
    Returns None if OK, otherwise a dict with 'action' and 'message'.
    """
    for rule in _rules_yaml.get("rules", []):
        pat = rule.get("pattern")
        if not pat:
            continue
        import re
        if re.search(pat, text, re.IGNORECASE):
            return {"id": rule.get("id"), "action": rule.get("action", "block"), "message": rule.get("message", "")}
    return None

# FastAPI app
app = FastAPI(title="AI Lit Review Summarizer - RAG (PubMed -> Chroma -> LLM)")

# Allow CORS if you want to call from browser UIs
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AskRequest(BaseModel):
    query: str
    max_articles: int = 20
    top_k_rerank: int = 10
    top_k_retrieval: int = 3

class AskResponse(BaseModel):
    mesh_terms: List[str]
    articles_loaded: int
    top_pmids: List[str]
    rag_answer: str

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    q = req.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query is required")

    # 0) quick guard on raw query (prevent dangerous input early)
    guard_q = check_guardrails_text(q)
    if guard_q:
        # if rule says block, stop; if warn, allow but include message
        if guard_q["action"].lower() == "block":
            raise HTTPException(status_code=400, detail={"error": guard_q["message"], "rule_id": guard_q["id"]})

    # 1) convert to MeSH
    mesh_terms = convert_to_mesh(q)
    # 2) fetch PubMed
    articles = fetch_pubmed_articles(mesh_terms, limit=req.max_articles)
    if not articles:
        # fallback: try fetching by raw query as last resort using title/abstract search
        articles = fetch_pubmed_articles([q], limit=req.max_articles)
    # 3) rerank
    top_articles = rerank_articles(q, articles, top_k=req.top_k_rerank)

    # 4) build vectordb
    vectordb = build_vector_db(top_articles)

    # 5) query RAG for answer
    rag_text = query_rag(vectordb, q, top_k=req.top_k_retrieval)

    # 6) guard check on the LLM-generated answer content
    guard_out = check_guardrails_text(rag_text)
    if guard_out and guard_out["action"].lower() == "block":
        raise HTTPException(status_code=400, detail={"error": guard_out["message"], "rule_id": guard_out["id"]})

    # collect PMIDs loaded
    top_pmids = [str(a.get("pmid")) for a in top_articles]

    return AskResponse(
        mesh_terms=mesh_terms,
        articles_loaded=len(top_articles),
        top_pmids=top_pmids,
        rag_answer=rag_text,
    )
class LoadRequest(BaseModel):
    query: str
    max_articles: int = 30

@app.post("/load")
def load_articles(req: LoadRequest):
    q = req.query

    mesh = convert_to_mesh(q)
    articles = fetch_pubmed_articles(mesh, limit=req.max_articles)

    if not articles:
        articles = fetch_pubmed_articles([q], limit=req.max_articles)

    vectordb = get_vector_db()

    texts, metadatas, ids = [], [], []

    for art in articles:
        chunk = f"Title: {art['title']}\nAbstract: {art['abstract']}"
        texts.append(chunk)
        metadatas.append({"pmid": art["pmid"], "title": art["title"]})
        ids.append(str(art["pmid"]))

    if vectordb is None:
        vectordb = build_vector_db(articles)
    else:
        vectordb.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        vectordb.persist()

    return {"message": f"{len(articles)} articles loaded into Chroma DB."}


from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

class ChatRequest(BaseModel):
    question: str

@app.post("/chat")
def chat(req: ChatRequest):
    vectordb = get_vector_db()
    retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 5})

    docs = retriever.get_relevant_documents(req.question)

    context = "\n\n".join([d.page_content for d in docs])

    prompt = ChatPromptTemplate.from_template("""
You are a PubMed Literature Assistant. 
Answer ONLY using the context below. 
If the answer is not present in the context, respond with:
"I could not find this in the available literature."

Context:
{context}

Question: {question}

Answer:
""")

    model = ChatOpenAI(model="gpt-4o-mini")

    final_prompt = prompt.format(context=context, question=req.question)
    response = model.invoke(final_prompt)

    return {"answer": response.content, "sources": [d.metadata for d in docs]}

# root
@app.get("/")
def root():
    return {"status": "ok", "info": "AI Lit Review Summarizer - POST /ask with JSON {query}"}
