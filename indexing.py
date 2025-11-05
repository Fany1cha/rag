from langchain_community.document_loaders import (
    TextLoader,
    UnstructuredPDFLoader,
    UnstructuredMarkdownLoader,
    UnstructuredWordDocumentLoader,
    PyPDFLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import torch
#什么意思
import re
import json




def load_documents():
    text_documents = TextLoader(
        "knowledge_base/sample.txt",
        encoding="utf-8",
    ).load()

    md_documents = UnstructuredMarkdownLoader(
        "knowledge_base/sample.md",
    ).load()

    # pdf_documents = UnstructuredPDFLoader(
    #     "knowledge_base/sample.pdf",
    #     mode="elements",
    #     strategy="fast",
    #     languages=["en","chi_sim"],
    # ).load()

    pdf_documents = PyPDFLoader(
        "knowledge_base/sample.pdf",
        extraction_mode="layout",
    ).load()
    word_documents = UnstructuredWordDocumentLoader(
        "knowledge_base/sample.docx",
    ).load()
    return text_documents + md_documents + pdf_documents + word_documents

def clean_content(documents: list):
    cleand_documents = []
    for document in documents:
        text = document.page_content
        # 什么意思
        text = re.sub(r"\n{2,}", "\n\n", text)
        text = text.strip()

        allowed_type = (str, int, float, bool)
        for key,value in document.metadata.items():
            if not isinstance(value, allowed_type):
                try:
                    # 什么意思
                    document.metadata[key] = json.dumps(value, ensure_ascii=False)
                except(TypeError,ValueError):
                    document.metadata[key] = str(value)
        document.page_content = text
        cleand_documents.append(document)
    return cleand_documents

def text_splitters(documents: list):
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n","。"],
        chunk_size=400,
        chunk_overlap=40
    )
    text = text_splitter.split_documents(documents)
    return text

def save_to_db(texts):
    embedding_model = HuggingFaceEmbeddings(
        model_name="./bge-base-zh-v1.5",
        model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
        encode_kwargs={
            "normalize_embeddings": True,
        },
    )
    vectorstore = Chroma.from_documents(
        texts,
        embedding_model,
        persist_directory="vectorstore"
    )
    return vectorstore

if __name__ == "__main__":
    print("Loading documents...")
    text_documents = load_documents()
    print("cleaning content...")
    cleand_doc = clean_content(text_documents)
    print("text splitters...")
    text_splits = text_splitters(cleand_doc)
    print("saving to db...")
    vec = save_to_db(text_splits)
    print(vec.get().keys())
    #什么意思
    print(vec.get(include=["embeddings"])["embeddings"][:5,:5])
