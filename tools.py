from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import requests
from bs4 import BeautifulSoup

# loading embedding model to be used in chroma retriever
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# connecting to knowledge base
vector_store = Chroma(
    collection_name="langchain",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# returns a list of 5 LangChain Document objects from the knowledge base
def chroma_retriever(question: str):
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    return retriever.invoke(question)

# returns a list of up to 5 PubMed article IDs
def search_pubmed(question: str):
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    response = requests.get(
        url,
        params={
            "db": "pubmed",
            "term": question,
            "retmax": 5,
            "retmode": "json",
            "sort": "relevance"
        },
        timeout=20
    )
    response.raise_for_status()
    return response.json()["esearchresult"]["idlist"]

# returns a list of up to 5 article information dictionaries 
def fetch_pubmed(pmids):
    if not pmids:
        return []
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    response = requests.get(
        url,
        params={
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "xml"
        },
        timeout=20
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.content, "xml")
    articles = []
    for article in soup.find_all("PubmedArticle"):
        citation = article.find("MedlineCitation")
        if citation is None:
            continue
        pmid = citation.find("PMID")
        title = citation.find("ArticleTitle")
        abstract = citation.find("Abstract")
        if pmid is None or title is None or abstract is None:
            continue
        abstract_parts = abstract.find_all("AbstractText")
        abstract_text = " ".join(
            part.get_text(" ", strip=True)
            for part in abstract_parts
        )
        if not abstract_text:
            continue
        articles.append({
            "pmid": pmid.get_text(strip=True),
            "title": title.get_text(" ", strip=True),
            "abstract": abstract_text
        })
    return articles


# combines search_pubmed and fetch_pubmed and returns a list of up to 5 LangChain Document objects
def pubmed_retriever(question: str):
    pmids = search_pubmed(question)
    articles = fetch_pubmed(pmids)
    documents = []
    for article in articles:
        doc = Document(
            page_content=article["abstract"],
            metadata={
                "title": article["title"],
                "source": f"https://pubmed.ncbi.nlm.nih.gov/{article['pmid']}/"
            }
        )
        documents.append(doc)
    return documents

# combines user input and retrieved documents into a dictionary that has two keys: input and context 
def prompt_builder(question: str, documents):
    context = "\n\n".join(
        f"Title: {doc.metadata.get('title', 'Unknown')}\n"
        f"Source: {doc.metadata.get('source', 'Unknown')}\n"
        f"Content: {doc.page_content}"
        for doc in documents
    )
    if not context:
        context = "No relevant information was retrieved."
    return {
        "input": question,
        "context": context
    }

