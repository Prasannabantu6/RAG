from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_classic.chains.retrieval_qa.base import RetrievalQA

from dotenv import load_dotenv
import os 

load_dotenv()

API_KEY=os.getenv("OPENAI_API_KEY")

def ask_question(question: str, persist_dir: str = "chroma_db", k: int = 3):
    # Reload the database built by the Phase 1 project
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embeddings)

    # STEP 1-4: ask, embed, find matches, get best results
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    # STEP 5: write the final answer
    llm = ChatOpenAI(model="gpt-4o-mini", api_key=API_KEY)
    
    qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

    response = qa.invoke(question)
    return response["result"]


if __name__ == "__main__":
    answer = ask_question("What is RAG?")
    print(answer)