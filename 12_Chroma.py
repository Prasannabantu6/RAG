from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

"""This code doesn't work. 
Because we need chunks and embeddings to provide to vectorstore"""

chunks = ["Learn about Embeddings.", "Learn about Tokens."]

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db"
)