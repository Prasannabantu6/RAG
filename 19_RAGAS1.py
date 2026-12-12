
import os

from dotenv import load_dotenv

from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError(
        "OPENAI_API_KEY not found. Add it to your .env file."
    )


# --------------------------------------------------
# 2. Initialize OpenAI embeddings
# --------------------------------------------------

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large"
)


# --------------------------------------------------
# 3. Load existing Chroma vector database
# --------------------------------------------------

DB_PATH = "chroma_db"

if not os.path.isdir(DB_PATH):
    raise FileNotFoundError(
        f"Chroma database not found: {DB_PATH}"
    )

store = Chroma(
    persist_directory=DB_PATH,
    embedding_function=embeddings
)

if store._collection.count() == 0:
    raise ValueError(
        "Chroma database is empty. Index your documents first."
    )

print("Chroma database loaded successfully.")


# --------------------------------------------------
# 4. Create retriever
# --------------------------------------------------

retriever = store.as_retriever(
    search_kwargs={"k": 3}
)


# --------------------------------------------------
# 5. Create prompt template
# --------------------------------------------------

prompt = ChatPromptTemplate.from_template(
    """
    Answer the question using ONLY the provided context.

    If the answer is not available in the context,
    clearly state that you do not have enough information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
)


# --------------------------------------------------
# 6. Initialize LLM
# --------------------------------------------------

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


# --------------------------------------------------
# 7. Create output parser
# --------------------------------------------------

parser = StrOutputParser()


# --------------------------------------------------
# 8. Format retrieved documents
# --------------------------------------------------

def format_docs(docs):

    return "\n\n".join(
        doc.page_content for doc in docs
    )


# --------------------------------------------------
# 9. Create RAG chain
# --------------------------------------------------

chain = prompt | llm | parser


# --------------------------------------------------
# 10. Create question-answer function
# --------------------------------------------------

def ask_question(question):

    if not question.strip():
        print("Please enter a valid question.")
        return

    # Retrieve relevant documents
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        print("No relevant documents found.")
        return

    # Format retrieved context
    context = format_docs(retrieved_docs)

    # Generate answer
    answer = chain.invoke({
        "context": context,
        "question": question
    })

    # Display results
    print("\n" + "=" * 60)
    print("QUESTION:")
    print(question)

    print("\nANSWER:")
    print(answer)

    print("\nSOURCE DOCUMENTS:")

    for index, doc in enumerate(retrieved_docs, start=1):

        print(f"\nDocument {index}:")
        print(doc.page_content[:500])

        print("Metadata:", doc.metadata)

    print("\n" + "=" * 60)


# --------------------------------------------------
# 11. Execute RAG pipeline
# --------------------------------------------------

if __name__ == "__main__":

    print("\nRAG Pipeline Ready!")

    while True:

        question = input(
            "\nEnter your question (or type 'exit'): "
        )

        if question.lower().strip() == "exit":
            print("Exiting RAG pipeline.")
            break

        try:
            ask_question(question)

        except Exception as e:
            print(f"\nError: {e}")
