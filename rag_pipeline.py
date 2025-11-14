
"""
rag_pipeline.py
- Build Chroma vector store from article abstracts using the OpenAI-compatible embedding wrapper (langchain_openai.OpenAIEmbeddings)
- Query Chroma with the user's natural language question, retrieve top-k context snippets, and call the LLM
- Uses the same ChatOpenAI wrapper you used previously (genailab endpoint) via httpx client with verify=False
"""
import requests
requests.packages.urllib3.disable_warnings()
requests.get = lambda *args, **kwargs: requests.sessions.Session().get(*args, **{**kwargs, "verify": False})
import os
from typing import List, Dict, Any
from dotenv import load_dotenv
import httpx
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

# HTTP client (GenAI Lab uses self-signed; user earlier used verify=False)
http_client = httpx.Client(verify=False)

# LLM config - replace API key / base_url via .env
LLM_BASE = os.getenv("LLM_BASE_URL", "https://genailab.tcs.in")
LLM_MODEL = os.getenv("LLM_MODEL", "azure_ai/genailab-maas-DeepSeek-V3-0324")
LLM_API_KEY = os.getenv("LLM_API_KEY", None)

EMBED_BASE = os.getenv("EMBED_BASE_URL", "https://genailab.tcs.in")
EMBED_MODEL = os.getenv("EMBED_MODEL", "azure/genailab-maas-text-embedding-3-large")
EMBED_API_KEY = os.getenv("EMBED_API_KEY", None)

PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./pubmed_chroma")

# instantiate LLM and embedding client wrappers
llm = ChatOpenAI(
    base_url=LLM_BASE,
    model=LLM_MODEL,
    api_key=LLM_API_KEY,
    http_client=http_client,
)

embedding_model = OpenAIEmbeddings(
    base_url=EMBED_BASE,
    model=EMBED_MODEL,
    api_key=EMBED_API_KEY,
    http_client=http_client,
)

def build_vector_db(articles: List[Dict[str, Any]], persist_directory: str = PERSIST_DIR) -> Chroma:
    cleaned_texts = []
    cleaned_metadatas = []
    cleaned_ids = []

    for i, a in enumerate(articles):
        # Extract abstract or title
        text = (a.get("abstract") or "").strip()

        # Skip empty or extremely short texts
        if not text or len(text) < 20:
            continue

        cleaned_texts.append(text)
        cleaned_metadatas.append({
            "pmid": a.get("pmid"),
            "title": a.get("title"),
            "journal": a.get("journal", "")
        })
        cleaned_ids.append(str(a.get("pmid", i)))

    if not cleaned_texts:
        raise RuntimeError("No valid abstracts found. All documents were empty.")

    vectordb = Chroma.from_texts(
        texts=cleaned_texts,
        embedding=embedding_model,
        metadatas=cleaned_metadatas,
        ids=cleaned_ids,
        persist_directory=persist_directory,
    )

    try:
        vectordb.persist()
    except Exception:
        pass

    return vectordb

def query_rag1(vectordb: Chroma, user_query: str, top_k: int = 3) -> str:
    # retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": top_k})
    # docs = retriever.get_relevant_documents(user_query)

    retriever = vectordb.as_retriever(search_kwargs={"k": top_k})
    docs = retriever.get_relevant_documents(user_query)


    # Combine retrieved abstracts into context
    context = "\n\n".join([d.page_content for d in docs])
    pmids = [d.metadata.get("pmid") for d in docs]

    if not context.strip():
        return "No relevant documents found to answer the query."

    # --- New Prompt: Long Scientific RAG Answer ---
    prompt = f"""
You are a biomedical research assistant. Use the CONTEXT below from PubMed abstracts ONLY.
Do NOT hallucinate. Use PMIDs when possible. Structure your response as follows:

1. Overall Summary (long, 200–400 words)
   - Explain what all papers collectively say about the query.
   - Use medically precise language.

2. Key Findings
   - Bullet list of most important points.
   - Include PMIDs when possible.

3. Methodology Across Papers
   - Study designs, sample sizes, techniques, biomarkers, diagnostic criteria.

4. Relevant Notes / Biomarker Details
   - Trends, risk factors, patterns, treatment outcomes.

5. Limitations
   - Study limitations, biases, small cohorts, retrospective issues.

6. Per-PMID Breakdown
   For each PMID retrieved:
   - PMID
   - Short title
   - 5–10 sentence structured summary

7. Final Conclusion
   - Answer the user's query based on the evidence.

CONTEXT:
{context}

USER QUERY:
{user_query}

TOP PMIDs:
{pmids}

Return the response as plain text with clear headings for each section.
"""

    try:
        resp = llm.invoke(prompt)
    except Exception:
        resp = llm(prompt)

    text = getattr(resp, "content", None) or getattr(resp, "text", None) or str(resp)
    return text

def query_rag(vectordb: Chroma, user_query: str, top_k: int = 3) -> str:
    retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": top_k})
    docs = None
    for name in ("get_relevant_documents", "retrieve", "get_documents", "get_relevant_documents_async"):
        fn = getattr(retriever, name, None)
        if callable(fn):
            try:
                docs = fn(user_query)
                break
            except TypeError:
                try:
                    docs = fn(query=user_query)
                    break
                except Exception:
                    continue
            except Exception:
                continue
    if docs is None:
        try:
            docs = retriever(user_query)
        except Exception:
            try:
                qres = vectordb.similarity_search_with_score(user_query, k=top_k)
                docs = [d for d, _ in qres]
            except Exception:
                docs = []

    snippets = []
    for d in docs:
        if hasattr(d, "page_content"):
            snippets.append(d.page_content)
        elif hasattr(d, "content"):
            snippets.append(d.content)
        elif isinstance(d, dict):
            snippets.append(d.get("page_content") or d.get("content") or d.get("text") or "")
        else:
            snippets.append(str(d))

    context = "\n\n".join(snippets)
    pmids = [d.metadata.get("pmid") for d in docs]
    if not context.strip():
        return "No relevant documents found to answer the query."

    prompt = f"""
You are a biomedical research assistant. Use the CONTEXT below from PubMed abstracts ONLY.
Do NOT hallucinate. Use PMIDs when possible. Structure your response as follows:

1. Overall Summary (long, 200–400 words)
   - Explain what all papers collectively say about the query.
   - Use medically precise language.

2. Key Findings
   - Bullet list of most important points.
   - Include PMIDs when possible.

3. Methodology Across Papers
   - Study designs, sample sizes, techniques, biomarkers, diagnostic criteria.

4. Relevant Notes / Biomarker Details
   - Trends, risk factors, patterns, treatment outcomes.

5. Limitations
   - Study limitations, biases, small cohorts, retrospective issues.

6. Per-PMID Breakdown
   For each PMID retrieved:
   - PMID
   - Short title
   - 5–10 sentence structured summary

7. Final Conclusion
   - Answer the user's query based on the evidence.

CONTEXT:
{context}

USER QUERY:
{user_query}

TOP PMIDs:
{pmids}

Return the response as plain text with clear headings for each section.
"""

    try:
        resp = llm.invoke(prompt)
    except Exception:
        try:
            resp = llm(prompt)
        except Exception:
            resp = llm.generate(prompt)

    text = getattr(resp, "content", None) or getattr(resp, "text", None) or str(resp)
    return text


# ============================================================
# === ADDED CHATBOT FUNCTION BELOW — NOTHING ELSE CHANGED ====
# ============================================================

def chat_with_documents(vectordb: Chroma, user_question: str, top_k: int = 4) -> str:
    """
    Chatbot that answers follow-up questions using ONLY the
    previously-fetched Top-10 RAG documents stored in Chroma.
    """
    docs = vectordb.similarity_search(user_question, k=top_k)
    context = "\n\n".join([d.page_content for d in docs])

    if not context.strip():
        return "No relevant context found from the previously loaded PubMed articles."

    prompt = f"""
You are a biomedical research assistant. You will receive a set of PubMed abstracts that were retrieved as the most relevant papers for the user's question.

Your goal is to create a long, detailed, structured scientific summary using ONLY the provided abstracts. Do NOT add information that is not present in the texts.

========================
USER QUESTION:
{query}
========================

TOP RETRIEVED CITATIONS (PMIDs + Abstracts):
{context}
========================

Generate a DETAILED summary with the following structure:

1. **Overall Summary (200–400 words minimum)**
   - A comprehensive explanation connecting ALL retrieved citations together.
   - Explain what the papers collectively say about the user's query.
   - Use medically precise language.

2. **Key Findings**
   - List the most important findings from the citations.
   - Use bullet points.
   - Attribute findings to specific PMIDs when possible.

3. **Methodology**
   - Explain what type of study each paper is:
     - Case report / cohort / retrospective analysis / meta-analysis / RCT, etc.
   - Explain sample size, population, techniques used, diagnostic criteria, biomarkers, etc.

4. **Relevant Notes / Observations**
   - Any notable patterns across papers.
   - Any biomarker trends, risk factor associations, treatment outcomes, etc.
   - Anything that supports deeper understanding.

5. **Limitations**
   - Limitations mentioned in the papers.
   - Study design limitations (retrospective bias, small cohorts, single center, etc).

6. **Citation-wise Breakdown**
   For each PMID in the retrieved citations (Top K):
   - PMID:
   - Short title (if provided)
   - 5–10 sentence summary of what the paper reports.

7. **Final Answer to the User**
   - Answer the user's question USING ONLY the evidence from the extracted papers.
   - No hallucinations allowed.

========================

Rules:
- Cite PMIDs in parentheses, e.g., (PMID: 12345678).
- NEVER fabricate data or details not found in the abstracts.
- If information is missing, explicitly state: “Not reported in provided abstract.”
- The summary MUST be lengthy, rich, and evidence-based.

"""

    response = llm.invoke(prompt)
    print(response)
    return response.content if hasattr(response, "content") else str(response)

# ============================================================
# === END OF ADDED CHATBOT FUNCTION ==========================
# ============================================================



# """
# rag_pipeline.py
# - Build Chroma vector store from article abstracts using the OpenAI-compatible embedding wrapper (langchain_openai.OpenAIEmbeddings)
# - Query Chroma with the user's natural language question, retrieve top-k context snippets, and call the LLM
# - Uses the same ChatOpenAI wrapper you used previously (genailab endpoint) via httpx client with verify=False
# """
# import requests
# requests.packages.urllib3.disable_warnings()
# requests.get = lambda *args, **kwargs: requests.sessions.Session().get(*args, **{**kwargs, "verify": False})
# import os
# from typing import List, Dict, Any
# from dotenv import load_dotenv
# import httpx
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings
# from langchain_community.vectorstores import Chroma

# load_dotenv()

# # HTTP client (GenAI Lab uses self-signed; user earlier used verify=False)
# http_client = httpx.Client(verify=False)

# # LLM config - replace API key / base_url via .env
# LLM_BASE = os.getenv("LLM_BASE_URL", "https://genailab.tcs.in")
# LLM_MODEL = os.getenv("LLM_MODEL", "azure_ai/genailab-maas-DeepSeek-V3-0324")
# LLM_API_KEY = os.getenv("LLM_API_KEY", None)

# EMBED_BASE = os.getenv("EMBED_BASE_URL", "https://genailab.tcs.in")
# EMBED_MODEL = os.getenv("EMBED_MODEL", "azure/genailab-maas-text-embedding-3-large")
# EMBED_API_KEY = os.getenv("EMBED_API_KEY", None)

# PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./pubmed_chroma")

# # instantiate LLM and embedding client wrappers
# llm = ChatOpenAI(
#     base_url=LLM_BASE,
#     model=LLM_MODEL,
#     api_key=LLM_API_KEY,
#     http_client=http_client,
# )

# embedding_model = OpenAIEmbeddings(
#     base_url=EMBED_BASE,
#     model=EMBED_MODEL,
#     api_key=EMBED_API_KEY,
#     http_client=http_client,
# )

# def build_vector_db(articles: List[Dict[str, Any]], persist_directory: str = PERSIST_DIR) -> Chroma:
#     """
#     Build (or overwrite) a Chroma DB from a list of articles.
#     Each article is a dict with 'pmid','title','abstract' keys (abstract is used as the document text).
#     Returns a langchain_community Chroma wrapper instance.
#     """
#     texts = [a.get("abstract") or a.get("title") or "" for a in articles]
#     # metadata for each doc
#     metadatas = [{"pmid": a.get("pmid"), "title": a.get("title"), "journal": a.get("journal", "")} for a in articles]
#     ids = [str(a.get("pmid", i)) for i, a in enumerate(articles)]

#     # create collection via LangChain Chroma wrapper
#     vectordb = Chroma.from_texts(
#         texts=texts,
#         embedding=embedding_model,
#         metadatas=metadatas,
#         ids=ids,
#         persist_directory=persist_directory,
#     )
#     # persist to disk
#     try:
#         vectordb.persist()
#     except Exception:
#         # some older versions use .persist(...) no args
#         pass

#     return vectordb

# def query_rag(vectordb: Chroma, user_query: str, top_k: int = 3) -> str:
#     """
#     Retrieve top_k docs from vectordb and ask the LLM to synthesize an answer.
#     Returns the LLM's raw answer string.
#     """
#     retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": top_k})
#     # the retriever from LangChain's Chroma wrapper exposes different APIs across versions:
#     # prefer get_relevant_documents -> retrieve -> get_documents
#     docs = None
#     for name in ("get_relevant_documents", "retrieve", "get_documents", "get_relevant_documents_async"):
#         fn = getattr(retriever, name, None)
#         if callable(fn):
#             try:
#                 docs = fn(user_query)
#                 break
#             except TypeError:
#                 try:
#                     docs = fn(query=user_query)
#                     break
#                 except Exception:
#                     continue
#             except Exception:
#                 continue
#     if docs is None:
#         # fallback: try calling retriever directly
#         try:
#             docs = retriever(user_query)
#         except Exception:
#             # final fallback: try vectordb.query if available
#             try:
#                 qres = vectordb.similarity_search_with_score(user_query, k=top_k)
#                 # returns list of (Document, score) pairs
#                 docs = [d for d, _ in qres]
#             except Exception:
#                 docs = []

#     # normalize docs to plain text snippets
#     snippets = []
#     for d in docs:
#         if hasattr(d, "page_content"):
#             snippets.append(d.page_content)
#         elif hasattr(d, "content"):
#             snippets.append(d.content)
#         elif isinstance(d, dict) and ("text" in d or "page_content" in d or "content" in d):
#             snippets.append(d.get("page_content") or d.get("content") or d.get("text") or "")
#         else:
#             snippets.append(str(d))

#     context = "\n\n".join(snippets)
#     if not context.strip():
#         # no context retrieved
#         return "No relevant documents found to answer the query."

#     # craft prompt - keep concise, ask for structured output
#     prompt = f"""
# You are a scientific summarization assistant. Use the CONTEXT below from PubMed abstracts to answer the USER QUERY.
# Be concise and factual. For each factual claim you make, if it is supported by the context, cite the corresponding PMID or say 'no citation'.

# CONTEXT:
# {context}

# USER QUERY:
# {user_query}

# Return a JSON object with fields:
# - summary: short paragraph (<=120 words)
# - key_findings: list of strings
# - methods: list of strings (study designs / methods)
# - limitations: list of strings
# - provenance: list of pmids or titles that support the claims
# - confidence: float between 0 and 1
# """

#     # call the LLM. Use invoke() which your earlier working example supports.
#     try:
#         resp = llm.invoke(prompt)
#     except Exception as e:
#         # fallback attempts with other call signatures
#         try:
#             resp = llm(prompt)
#         except Exception:
#             try:
#                 resp = llm.generate(prompt)
#             except Exception as ex:
#                 raise RuntimeError(f"LLM call failed: {ex}") from ex

#     # normalize return: resp might be object with .content or .text
#     text = None
#     if isinstance(resp, str):
#         text = resp
#     else:
#         text = getattr(resp, "content", None) or getattr(resp, "text", None) or str(resp)

#     return text
