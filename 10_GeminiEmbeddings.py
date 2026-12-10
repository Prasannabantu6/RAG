from langchain_google_genai import GoogleGenerativeAIEmbeddings     # python -m pip install langchain-google-genai
from dotenv import load_dotenv
import os

load_dotenv()  # reads a .env file in this folder, if one exists

GEMINI_API_KEY=os.getenv("GEMINI_API_KEY")

gemini_embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview", 
    api_key=GEMINI_API_KEY
    # output_dimensionality=768
)

vector = gemini_embeddings.embed_query("I want to learn Python programming")

print(f"Dimensions: {len(vector)}")  # 3072 by default
print(vector)