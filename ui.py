# ui.py
import streamlit as st
import requests
import json

st.set_page_config(page_title="AI PubMed Literature Summarizer", layout="wide")

st.title("🔬 AI PubMed Literature Summarizer (RAG)")

st.markdown("""
Enter a biomedical query and get:
- Full detailed scientific summary
- Key findings
- Study methodologies
- Biomarkers & observations
- Limitations
- Per-PMID breakdown
- Final conclusion
""")

query = st.text_area("Enter your query", height=100)

max_articles = st.slider("Max Articles to Fetch", min_value=5, max_value=50, value=20)
top_k_rerank = st.slider("Top K Rerank", min_value=3, max_value=20, value=10)
top_k_retrieval = st.slider("Top K Retrieval for RAG", min_value=1, max_value=10, value=3)

if st.button("Generate Summary"):
    if not query.strip():
        st.warning("Please enter a query!")
    else:
        with st.spinner("Fetching articles and generating summary..."):
            try:
                payload = {
                    "query": query,
                    "max_articles": max_articles,
                    "top_k_rerank": top_k_rerank,
                    "top_k_retrieval": top_k_retrieval
                }

                # Call your FastAPI backend
                response = requests.post("http://127.0.0.1:8000/ask", json=payload)
                response.raise_for_status()
                data = response.json()

                st.success(f"✅ Loaded {data['articles_loaded']} articles")
                st.subheader("MeSH Terms Used")
                st.write(", ".join(data.get("mesh_terms", [])))

                st.subheader("Top PMIDs")
                st.write(", ".join(data.get("top_pmids", [])))

                st.subheader("RAG Answer")
                # Display JSON formatted nicely
                try:
                    rag_json = json.loads(data["rag_answer"])
                    for key, value in rag_json.items():
                        if isinstance(value, list):
                            st.write(f"**{key}**:")
                            for item in value:
                                st.write(f"- {item}")
                        else:
                            st.write(f"**{key}**: {value}")
                except Exception:
                    st.write(data["rag_answer"])

            except requests.HTTPError as e:
                st.error(f"HTTP Error: {e}")
            except Exception as e:
                st.error(f"Error: {e}")
