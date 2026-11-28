"""Build LOCAL MedlinePlus -> ChromaDB Knowledge Base. Member 2.

Reference: RAG_exc2_2026_updated.py.
Select 3-5 health topic URLs, WebBaseLoader, split into chunks,
HuggingFaceEmbeddings('sentence-transformers/all-MiniLM-L6-v2'),
and ChromaDB persist_directory='./chroma_db'.
This script is run BEFORE Streamlit, not once per user question.
"""


def main():
    raise NotImplementedError("Member 2: implement Knowledge Base indexing")


if __name__ == "__main__":
    main()
