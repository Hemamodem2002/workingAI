"""
pubmed_fetch.py
- convert free-text query to MeSH candidate terms (via meshb API)
- fetch PubMed articles using Entrez (BioPython)

Usage:
  from pubmed_fetch import convert_to_mesh, fetch_pubmed_articles
"""

import os
import urllib.parse
import requests
from typing import List, Dict, Any
from Bio import Entrez
from dotenv import load_dotenv

load_dotenv()

# Configure Entrez
Entrez.email = os.getenv("ENTREZ_EMAIL", "youremail@example.com")  # change this
Entrez.api_key = os.getenv("NCBI_API_KEY")  # optional; set in .env to raise rate limit

MESH_API_BASE = "https://meshb.nlm.nih.gov/api/search"

def convert_to_mesh(query: str, limit: int = 5) -> List[str]:
    """
    Convert free-text user query to a short list of suggested MeSH labels using meshb API.
    Returns list of mesh term labels (strings). This is a lightweight heuristic helper.
    """
    if not query or not query.strip():
        return []

    q = urllib.parse.quote(query)
    url = f"{MESH_API_BASE}?query={q}&limit={limit}"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        # each item typically has "label"
        mesh_terms = [item.get("label") for item in data if item.get("label")]
        return mesh_terms
    except Exception:
        # fallback: return tokenized query terms as very coarse fallback
        return [t for t in query.split()[:limit]]
def fetch_pubmed_articles(mesh_terms: List[str], limit: int = 20) -> List[Dict[str, Any]]:
    if not mesh_terms:
        return []

    mesh_query = " AND ".join([f"{t}[MeSH Terms]" for t in mesh_terms])

    # ALWAYS request XML for Entrez.read()
    try:
        handle = Entrez.esearch(
            db="pubmed",
            term=mesh_query,
            retmax=limit,
            retmode="xml"        # <--- FIXED
        )
        res = Entrez.read(handle)
    except Exception as e:
        raise RuntimeError(f"ESEARCH failed: {e}")

    id_list = res.get("IdList") or res.get("esearchresult", {}).get("idlist", [])
    if not id_list:
        return []

    # Now fetch abstracts as XML
    try:
        fetch_handle = Entrez.efetch(
            db="pubmed",
            id=",".join(id_list),
            rettype="abstract",
            retmode="xml"        # <--- FIXED
        )
        records = Entrez.read(fetch_handle)
    except Exception as e:
        raise RuntimeError(f"EFETCH XML failed: {e}")

    # Parse XML records
    articles = []
    for pa in records["PubmedArticle"]:
        try:
            medline = pa["MedlineCitation"]
            article = medline["Article"]

            pmid = medline["PMID"]
            title = article.get("ArticleTitle", "")
            abstract_raw = article.get("Abstract", {}).get("AbstractText", "")

            if isinstance(abstract_raw, list):
                abstract = " ".join(str(x) for x in abstract_raw)
            else:
                abstract = str(abstract_raw)

            journal = article.get("Journal", {}).get("Title", "")
            pubdate = article.get("Journal", {}).get("JournalIssue", {}).get("PubDate", "")

            articles.append({
                "pmid": str(pmid),
                "title": title,
                "abstract": abstract,
                "journal": journal,
                "pubdate": str(pubdate),
            })
        except Exception:
            continue

    return articles

def fetch_pubmed_articles1(mesh_terms: List[str], limit: int = 20) -> List[Dict[str, Any]]:
    """
    Given a list of mesh terms, search PubMed (Entrez) and fetch abstracts.
    Returns list of dicts: {"pmid", "title", "abstract", "journal", "pubdate"}.
    """
    if not mesh_terms:
        return []

    # build MeSH query: join terms using AND so results are more focused
    mesh_query = " AND ".join([f'{t}[MeSH Terms]' for t in mesh_terms])
    try:
        handle = Entrez.esearch(db="pubmed", term=mesh_query, retmax=limit, retmode="json")
        res = Entrez.read(handle) if hasattr(Entrez, "read") else handle.read()
        # BioPython Entrez.esearch returns a handle; Entrez.read(handle) works for xml/json compat.
    except Exception:
        # Fallback to simple esearch call
        handle = Entrez.esearch(db="pubmed", term=mesh_query, retmax=limit, retmode="json")
        res = Entrez.read(handle)

    id_list = []
    # res may be dict-like or an object
    if isinstance(res, dict):
        id_list = res.get("esearchresult", {}).get("idlist", []) or res.get("IdList", []) or []
    else:
        # In case Entrez.read returns nested object
        try:
            id_list = res["esearchresult"]["idlist"]
        except Exception:
            id_list = []

    if not id_list:
        return []

    # fetch details (xml) and parse
    try:
        fetch_handle = Entrez.efetch(db="pubmed", id=",".join(id_list), rettype="abstract", retmode="xml")
        records = Entrez.read(fetch_handle)
    except Exception:
        # try text fetch as fallback
        fetch_handle = Entrez.efetch(db="pubmed", id=",".join(id_list), rettype="abstract", retmode="text")
        raw = fetch_handle.read()
        return [{"pmid": pid, "title": "", "abstract": raw, "journal": "", "pubdate": ""} for pid in id_list]

    articles = []
    # records structure: {"PubmedArticle": [ ... ]}
    pubmed_articles = records.get("PubmedArticle") or records.get("PubmedArticleSet") or []
    if not isinstance(pubmed_articles, list):
        # sometimes Bio returns a dict wrapper
        pubmed_articles = [pubmed_articles]

    for pa in pubmed_articles:
        try:
            medline = pa.get("MedlineCitation", {})
            article = medline.get("Article", {})
            pmid = medline.get("PMID") or medline.get("PMID", {}).get("#text") or ""
            title = article.get("ArticleTitle") or ""
            # Abstract may be list of sections or single string
            abstract_raw = article.get("Abstract", {}).get("AbstractText")
            abstract_text = ""
            if isinstance(abstract_raw, list):
                # join the pieces
                abstract_text = " ".join([str(x) for x in abstract_raw])
            elif isinstance(abstract_raw, str):
                abstract_text = abstract_raw
            elif abstract_raw is None:
                abstract_text = ""
            else:
                abstract_text = str(abstract_raw)

            journal = article.get("Journal", {}).get("Title", "")
            pubdate = article.get("Journal", {}).get("JournalIssue", {}).get("PubDate", "")
            articles.append({
                "pmid": str(pmid),
                "title": str(title),
                "abstract": str(abstract_text),
                "journal": str(journal),
                "pubdate": str(pubdate)
            })
        except Exception:
            continue

    return articles
