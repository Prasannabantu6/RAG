from langchain_astradb import AstraDBVectorStore
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
import os
import hashlib
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=os.getenv("OPENAI_API_KEY"))

astra_store = AstraDBVectorStore(
    collection_name="students",
    embedding=embeddings,
    api_endpoint=os.getenv("ASTRA_DB_API_ENDPOINT"),
    token=os.getenv("ASTRA_DB_APPLICATION_TOKEN"),
)

chunks = [
    Document(page_content="Learn about Embeddings."),
    Document(page_content="Learn about Tokens."),
]

ids = [
    hashlib.md5(chunk.page_content.encode()).hexdigest()
    for chunk in chunks
]

astra_store.add_documents(chunks, ids=ids)