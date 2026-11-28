"""Research retrieval helpers. Member 3 with Member 2's local KB support.

Week 9 Lab 3 / booking_tools.py supplies the simple tool pattern.
RAG Exercise 2 supplies the Chroma retriever pattern.
PubMed ESearch/EFetch must be implemented using the official NCBI API.
All final search paths should yield LangChain Document objects.
"""


def search_local(question: str):
    """Search persistent ChromaDB with k=3; return Document objects."""
    raise NotImplementedError("Member 2/3: implement Chroma retrieval")


def search_pubmed(question: str):
    """Call ESearch and return a list of matching PMIDs."""
    raise NotImplementedError("Member 3: implement PubMed ESearch")


def fetch_pubmed_articles(pmids):
    """Call EFetch XML and return article details/abstracts."""
    raise NotImplementedError("Member 3: implement PubMed EFetch")


def search_pubmed_documents(question: str):
    """Combine ESearch+EFetch and return LangChain Document objects."""
    raise NotImplementedError("Member 3: normalize PubMed results")
