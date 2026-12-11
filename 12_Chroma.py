
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from dotenv import load_dotenv
import os

load_dotenv()

# Load text document
loader = TextLoader("Documents/speech.txt", encoding="utf-8")
docs = loader.load()

# Initialize OpenAI embeddings
openai_embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=os.getenv("OPENAI_API_KEY")
)

# Initialize text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
    length_function=len,
    separators=["\n\n", "\n", " ", ""]
)

# Split documents into chunks
chunks = splitter.split_documents(docs)

# Create Chroma vector database
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=openai_embeddings,
    persist_directory="chroma_db"
)

print("Chroma vector database created successfully!")

# Load existing Chroma database
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=openai_embeddings
)

print("Chroma vector database loaded successfully!")
