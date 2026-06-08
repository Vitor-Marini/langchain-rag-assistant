from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
import os
from src.config import DATA_DIR, DB_DIR, EMBEDDING_MODEL, KB_DOC


def initialize_vectorial_db():
    "Read KB docs, divide in chunks and save on chromaDB"

    #Config embedding model
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    
    #Check db existence, if true load db
    if os.path.exists(DB_DIR) and os.listdir(DB_DIR):
        return Chroma(persist_directory=DB_DIR,embedding_function= embeddings)

    #Load knowloadge base
    kb = os.path.join(DATA_DIR, KB_DOC)
    if not os.path.exists(kb):
        raise FileNotFoundError(f"Missing knowledge base doc")
    
    loader = TextLoader(kb,encoding="utf-8")
    documments = loader.load()

    #Divide in logic chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "]
    )
    chunks = text_splitter.split_documents(documments)

    #Create vector database
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    return vector_db

