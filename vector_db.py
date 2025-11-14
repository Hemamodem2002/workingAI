# # # # # vector_db.py

# # # import os
# # # from langchain_community.vectorstores import Chroma
# # # from langchain_openai import OpenAIEmbeddings

# # # CHROMA_DIR = "chroma_store"

# # # def get_vector_db():
# # #     """Load an existing persistent Chroma DB."""
# # #     embeddings = OpenAIEmbeddings()
# # #     vectordb = Chroma(
# # #         collection_name="pubmed_articles",
# # #         persist_directory=CHROMA_DIR,
# # #         embedding_function=embeddings
# # #     )
# # #     return vectordb

# # # def build_vector_db(articles: list):
# # #     """Create a new persistent Chroma DB from article list."""
# # #     embeddings = OpenAIEmbeddings()

# # #     # ensure directory exists
# # #     os.makedirs(CHROMA_DIR, exist_ok=True)

# # #     texts = []
# # #     metadatas = []
# # #     ids = []

# # #     for art in articles:
# # #         chunk = f"Title: {art['title']}\nAbstract: {art['abstract']}"
# # #         texts.append(chunk)
# # #         metadatas.append({"pmid": art["pmid"], "title": art["title"]})
# # #         ids.append(str(art["pmid"]))

# # #     vectordb = Chroma.from_texts(
# # #         texts=texts,
# # #         embedding=embeddings,
# # #         metadatas=metadatas,
# # #         ids=ids,
# # #         collection_name="pubmed_articles",
# # #         persist_directory=CHROMA_DIR
# # #     )

# # #     vectordb.persist()
# # #     return vectordb


# # # # import os
# # # # from langchain_community.vectorstores import Chroma
# # # # from langchain_openai import OpenAIEmbeddings

# # # # CHROMA_DIR = "chroma_store"

# # # # def get_vector_db():
# # # #     embeddings = OpenAIEmbeddings()
# # # #     vectordb = Chroma(
# # # #         collection_name="pubmed_articles",
# # # #         persist_directory=CHROMA_DIR,
# # # #         embedding_function=embeddings
# # # #     )
# # # #     return vectordb




# # # vector_db.py
# # import os
# # from langchain_community.vectorstores import Chroma
# # from langchain_openai import OpenAIEmbeddings

# # CHROMA_DIR = "chroma_store"
# # COLLECTION_NAME = "pubmed_articles"

# # def get_vector_db():
# #     """Load an existing persistent Chroma DB if it exists, else return None."""
# #     if not os.path.exists(CHROMA_DIR):
# #         return None
# #     embeddings = OpenAIEmbeddings()
# #     try:
# #         vectordb = Chroma(
# #             collection_name=COLLECTION_NAME,
# #             persist_directory=CHROMA_DIR,
# #             embedding_function=embeddings
# #         )
# #         return vectordb
# #     except Exception as e:
# #         print(f"Failed to load existing Chroma DB: {e}")
# #         return None

# # def build_vector_db(articles: list):
# #     """Create a new persistent Chroma DB from article list."""
# #     if not articles:
# #         raise ValueError("No articles provided to build vector DB.")

# #     embeddings = OpenAIEmbeddings()

# #     # Remove old Chroma store if exists to avoid Rust binding issues
# #     if os.path.exists(CHROMA_DIR):
# #         import shutil
# #         shutil.rmtree(CHROMA_DIR)

# #     os.makedirs(CHROMA_DIR, exist_ok=True)

# #     texts = []
# #     metadatas = []
# #     ids = []

# #     for art in articles:
# #         chunk = f"Title: {art['title']}\nAbstract: {art['abstract']}"
# #         texts.append(chunk)
# #         metadatas.append({"pmid": art["pmid"], "title": art["title"]})
# #         ids.append(str(art["pmid"]))

# #     vectordb = Chroma.from_texts(
# #         texts=texts,
# #         embedding=embeddings,
# #         metadatas=metadatas,
# #         ids=ids,
# #         collection_name=COLLECTION_NAME,
# #         persist_directory=CHROMA_DIR,
# #         client_settings={
# #             "chroma_db_impl": "duckdb+parquet",  # more stable backend
# #             "persist_directory": CHROMA_DIR
# #         }
# #     )

# #     vectordb.persist()
# #     return vectordb


# # vector_db.py
# import os
# import shutil
# from langchain_community.vectorstores import Chroma
# from langchain_openai import OpenAIEmbeddings

# # Directory for persistent Chroma DB
# CHROMA_DIR = "chroma_store"
# COLLECTION_NAME = "pubmed_articles"


# def build_vector_db(articles: list):
#     """
#     Create a new persistent Chroma DB from a list of articles.
#     Each article should be a dict with 'title', 'abstract', 'pmid'.
#     """
#     if not articles:
#         raise ValueError("No articles provided to build vector DB.")

#     # Remove old folder to prevent Rust panics / tenant errors
#     if os.path.exists(CHROMA_DIR):
#         shutil.rmtree(CHROMA_DIR)

#     os.makedirs(CHROMA_DIR, exist_ok=True)

#     embeddings = OpenAIEmbeddings()

#     texts = []
#     metadatas = []
#     ids = []

#     for art in articles:
#         chunk = f"Title: {art['title']}\nAbstract: {art['abstract']}"
#         texts.append(chunk)
#         metadatas.append({"pmid": art["pmid"], "title": art["title"]})
#         ids.append(str(art["pmid"]))

#     # Create Chroma vector store with stable backend
#     vectordb = Chroma.from_texts(
#         texts=texts,
#         embedding=embeddings,
#         metadatas=metadatas,
#         ids=ids,
#         collection_name=COLLECTION_NAME,
#         persist_directory=CHROMA_DIR,
#         client_settings={
#             "chroma_db_impl": "duckdb+parquet",  # stable, avoids tenant issues
#             "persist_directory": CHROMA_DIR
#         }
#     )

#     vectordb.persist()
#     return vectordb


# def get_vector_db():
#     """
#     Load an existing Chroma DB if it exists. Returns None if not found or fails to load.
#     """
#     if not os.path.exists(CHROMA_DIR):
#         return None

#     embeddings = OpenAIEmbeddings()

#     try:
#         vectordb = Chroma(
#             collection_name=COLLECTION_NAME,
#             persist_directory=CHROMA_DIR,
#             embedding_function=embeddings,
#             client_settings={
#                 "chroma_db_impl": "duckdb+parquet",
#                 "persist_directory": CHROMA_DIR
#             }
#         )
#         return vectordb
#     except Exception as e:
#         print(f"Failed to load existing Chroma DB: {e}")
#         return None




import os
import shutil
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

CHROMA_DIR = "Chroma_store"
COLLECTION_NAME = "pubmed_articles"


def build_vector_db(articles: list):
    """
    Create a new persistent Chroma DB from a list of articles.
    Each article must be a dict with 'title', 'abstract', 'pmid'.
    """

    if not articles:
        raise ValueError("No articles provided to build vector DB.")

    # Delete old store if exists (avoid Rust panics)
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)
        print(f"Deleted old Chroma store at {CHROMA_DIR}")
 
    embeddings = OpenAIEmbeddings()

    texts, metadatas, ids = [], [], []

    for art in articles:
        chunk = f"Title: {art['title']}\nAbstract: {art['abstract']}"
        texts.append(chunk)
        metadatas.append({"pmid": art["pmid"], "title": art["title"]})
        ids.append(str(art["pmid"]))

    # Let Chroma handle directory creation internally
    vectordb = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
        ids=ids,
        collection_name=COLLECTION_NAME,
        persist_directory=None  # in-memory
    )

    vectordb.persist()
    print(f"Chroma vector DB created at {CHROMA_DIR}")
    return vectordb


def get_vector_db():
    """
    Load an existing Chroma DB if it exists. Returns None if not found or fails.
    """
    if not os.path.exists(CHROMA_DIR):
        return None

    embeddings = OpenAIEmbeddings()

    try:
        vectordb = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings
        )
        print(f"Loaded existing Chroma DB from {CHROMA_DIR}")
        return vectordb
    except Exception as e:
        print(f"Failed to load existing Chroma DB: {e}")
        return None
