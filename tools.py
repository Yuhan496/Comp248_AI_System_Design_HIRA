from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import requests
from bs4 import BeautifulSoup
import re
from urllib.parse import urlparse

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


ROUTER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Specific medical condition or topic."},
                    "question": {"type": "string", "description": "Complete standalone research question."},
                },
                "required": ["topic", "question"],
                "additionalProperties": False,
            },
        },
    }
    for name, description in [
        ("search_local", "Use MedlinePlus for stable, general health facts."),
        ("search_pubmed", "Use PubMed for recent studies and scientific evidence."),
        ("search_both", "Use both sources for background facts AND research studies."),
    ]
]


def mask_pii(text: str) -> str:
    patterns = [
        (r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[EMAIL]"),
        (r"\b\d{3}[ -]?\d{3}[ -]?\d{3}\b", "[ID]"),
        (r"\b(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b", "[PHONE]"),
        (r"\b\d{3}-\d{2}-\d{4}\b", "[ID]"),
        (r"\b[A-Za-z]\d[A-Za-z][ -]?\d[A-Za-z]\d\b", "[POSTAL CODE]"),
        (r"\b(?:my name is|i am called)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}", "[NAME]"),
        (r"\b(?:my address is|i live at)\s+\d+[^,.\n]{1,70}", "[ADDRESS]"),
        (r"\b(?:date of birth|dob)\s*(?:is|:)?\s*\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b", "[DOB]"),
    ]
    for pattern, replacement in patterns:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def medical_safety_response(question: str):
    q = question.lower()
    emergency = [
        r"\b(?:severe|crushing) chest pain\b", r"\b(?:can't|cannot|can not) breathe\b",
        r"\b(?:trouble|difficulty) breathing\b", r"\b(?:overdose|poisoned)\b",
        r"\btook (?:too many|\d+) (?:pills|tablets|capsules)\b",
        r"\b(?:suicidal|kill myself|end my life)\b", r"\b(?:having a stroke|unconscious|bleeding heavily)\b",
    ]
    personal = [
        r"\bhow many (?:pills|tablets|capsules) (?:should|can|do) i take\b",
        r"\b(?:what dose|what dosage|how much medicine) (?:should|can|do) i\b",
        r"\b(?:should i|can i) (?:take|stop taking|change|increase|decrease)\b",
        r"\b(?:which medication|what medication) should i (?:take|use)\b",
        r"\b(?:diagnose me|prescribe (?:me|for me)|is it safe for me to take)\b",
    ]
    if any(re.search(pattern, q) for pattern in emergency):
        return ("This may be a medical emergency. I can't assess or treat an emergency "
                "here. Call your local emergency number now (911 in Canada/US) "
                "or seek immediate emergency care.")
    if any(re.search(pattern, q) for pattern in personal):
        return ("I can't determine a personal medication dose or treatment for you. "
                "Please contact a clinician or pharmacist before taking or changing "
                "medication. If you may be in immediate danger, call emergency services.")
    return None


def citation_formatter(documents):
    lines = []
    for i, doc in enumerate(documents, 1):
        title = str(doc.metadata.get("title") or "Source").replace("[", "").replace("]", "")
        url = str(doc.metadata.get("source") or "")
        if urlparse(url).scheme in ("http", "https"):
            lines.append(f"[{i}] {title} — {url}")
        else:
            lines.append(f"[{i}] {title}")
    return "\n".join(lines)

