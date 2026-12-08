import hashlib
from bs4 import BeautifulSoup
from langchain_community.document_loaders import UnstructuredXMLLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# document loader 
loader = UnstructuredXMLLoader("medlineplus.xml", xml_keep_tags = True)
xml_document = loader.load()[0]

# document seperation based on topics
soup = BeautifulSoup(xml_document.page_content, "xml")
documents = []

for topic in soup.find_all("health-topic", language="English"):

    summary = topic.find("full-summary")

    if summary is None:
        continue
    
    text = BeautifulSoup(summary.get_text(), "html.parser").get_text(" ", strip=True)

    if not text:
        continue

    doc = Document(page_content=text, metadata={"title": topic.get("title"), "source": topic.get("url")})

    documents.append(doc)

# text splitter
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100,)
chunks = splitter.split_documents(documents)
chunk_ids = [
        hashlib.sha256(f"{i}:{doc.page_content}".encode("utf-8")).hexdigest()
        for i, doc in enumerate(chunks)
    ]

# embedding model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# chroma writer
vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        ids=chunk_ids,
        persist_directory="./chroma_db"
    )


print(f"Loaded {len(documents)} health topics.")
print(f"Created {len(chunks)} chunks.")
print("Knowledge Base created successfully!")





