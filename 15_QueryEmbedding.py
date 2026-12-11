from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

question = "How can I reduce cloud costs?"

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large", 
    api_key=os.getenv("OPENAI_API_KEY")
                              )

query_vector = embeddings.embed_query(question)

print(f"Question turned into {len(query_vector)} numbers")