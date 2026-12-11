from langchain_openai import OpenAIEmbeddings   # pip install langchain-openai
from dotenv import load_dotenv      # pip install dotenv
import os

load_dotenv()  # reads a .env file in this folder, if one exists

api_key = os.getenv("OPENAI_API_KEY")

openai_embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small", 
    api_key=api_key
    # dimensions=1024
)

vector = openai_embeddings.embed_query("What is RAG?")
print(f"Dimensions: {len(vector)}")  # 3072 for text-embedding-3-large

print(vector)