
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Load PDF
loader = PyPDFLoader("Documents/attention.pdf")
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

# Split documents
chunks = splitter.split_documents(docs)

# Extract text from Document objects
texts = [chunk.page_content for chunk in chunks]

# Generate embeddings
embeddings = openai_embeddings.embed_documents(texts)

# Create FAISS vector store
vectorstore = FAISS.from_documents(chunks, openai_embeddings)

# Save FAISS index locally
vectorstore.save_local("faiss_index")

print("FAISS index created and saved successfully!")

# Reload FAISS index
vectorstore = FAISS.load_local(
    "faiss_index",
    openai_embeddings,
    allow_dangerous_deserialization=True
)

print("FAISS index loaded successfully!")
