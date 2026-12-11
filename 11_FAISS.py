from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

"""This code doesn't work. 
Because we need chunks and embeddings to provide to vectorstore"""

chunks = ["Learn about Embeddings.", "Learn about Tokens."]

vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("faiss_index")

# Later: reload without recomputing embeddings
vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)