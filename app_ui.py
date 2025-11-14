import requests
from crewai import Agent, Role, Conversation
import streamlit as st

API_URL = "https://127.0.0.1:8000/ask"

# ---------------------------
# Define Agents
# ---------------------------
class SummarizationAgent(Agent):
    role = Role(
        name="Summarizer",
        description="Reads the API response and produces a structured scientific summary"
    )

    def run(self, api_response: dict) -> str:
        rag_answer = api_response.get("rag_answer", "")
        prompt = f"""
You are a biomedical research summarization assistant. 
Here is the RAG response from PubMed API:

{rag_answer}

Please produce a structured scientific summary with:
1. Overall Summary
2. Key Findings
3. Methodologies
4. Biomarkers / Observations
5. Limitations
6. Per-PMID Breakdown
7. Final Conclusion
"""
        # Simulate calling LLM via CrewAI
        return self.llm(prompt)


class QnAAgent(Agent):
    role = Role(
        name="QnA",
        description="Answers follow-up biomedical questions based on API response"
    )

    def run(self, api_response: dict, question: str) -> str:
        rag_answer = api_response.get("rag_answer", "")
        prompt = f"""
You are a biomedical Q&A assistant. 
Here is the RAG response from PubMed API:

{rag_answer}

Question: {question}

Answer the question using the above context.
"""
        return self.llm(prompt)


# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="PubMed RAG Agents", layout="wide")
st.title("🔬 PubMed Literature Summarizer & Q&A Agents")

query = st.text_area("Enter your query:", height=100)
max_articles = st.slider("Max Articles to Fetch", 5, 50, 20)
top_k_rerank = st.slider("Top K Rerank", 3, 20, 10)
top_k_retrieval = st.slider("Top K Retrieval", 1, 10, 3)
mode = st.radio("Mode", ("Summarize", "Q&A"))

if st.button("Run"):
    if not query.strip():
        st.warning("Please enter a query!")
    else:
        with st.spinner("Calling API..."):
            payload = {
                "query": query,
                "max_articles": max_articles,
                "top_k_rerank": top_k_rerank,
                "top_k_retrieval": top_k_retrieval
            }

            # Call your API
            try:
                resp = requests.post(API_URL, json=payload, verify=False)
                resp.raise_for_status()
                api_response = resp.json()
            except Exception as e:
                st.error(f"API request failed: {e}")
                st.stop()

        if mode == "Summarize":
            st.subheader("Summarization Agent Output")
            summarizer = SummarizationAgent()
            summary = summarizer.run(api_response)
            st.write(summary)

        else:  # Q&A
            question = st.text_input("Enter your question for Q&A")
            if question.strip():
                st.subheader("Q&A Agent Output")
                qa_agent = QnAAgent()
                answer = qa_agent.run(api_response, question)
                st.write(answer)
