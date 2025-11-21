import os
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, TextSplitter
from langchain_community.vectorstores import FAISS, Chroma
from langchain_openai import OpenAIEmbeddings
import dotenv
from dotenv import load_dotenv



def load_pdfs_from_directory(directory: Path) -> List[str]:
    pdf_texts = []
    for pdf_file in directory.glob("*.pdf"):
        print(f"Loading PDF: {pdf_file.name}")
        loader = PyPDFLoader(str(pdf_file))
        pages = loader.load_and_split()
        for page in pages:
            pdf_texts.append(page.page_content)
    return pdf_texts

def chunk_document(docs):
    spliter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    return spliter.split_documents(docs)

def build_index():
    load_dotenv()
    data_dir = Path(__file__).parent.parent / "data"
    pdf_texts = load_pdfs_from_directory(data_dir)
    documents = chunk_document(pdf_texts)
    
    embeddings = OpenAIEmbeddings()
    
    # Choose either FAISS or Chroma for vector store
    vector_store = Chroma.from_documents(documents, embeddings, persist_directory="./chroma_db", collection_name="pdf_collection")
    # vector_store = Chroma.from_documents(documents, embeddings, collection_name="pdf_collection")
    
    return vector_store

if __name__ == "__main__":
    build_index()
    # data_dir = Path(__file__).parent.parent / "data"
    # pdf_texts = load_pdfs_from_directory(data_dir)
    # print(pdf_texts)
    # print(f"Loaded {len(pdf_texts)} pages from PDFs.")