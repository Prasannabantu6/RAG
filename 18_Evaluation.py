
import os
import pandas as pd

from dotenv import load_dotenv
from datasets import Dataset

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_classic.chains.retrieval_qa.base import RetrievalQA

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)


# --------------------------------------------------
# STEP 1: Load environment variables
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    raise ValueError(
        "OPENAI_API_KEY is missing. "
        "Please configure it in your .env file."
    )


# --------------------------------------------------
# STEP 2: Initialize the RAG pipeline
# --------------------------------------------------

def initialize_rag_pipeline():

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=API_KEY
    )

    vectorstore = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        api_key=API_KEY,
        temperature=0
    )

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )

    return qa


# --------------------------------------------------
# STEP 3: Prepare evaluation questions
# --------------------------------------------------

eval_questions = [
    "What is Retrieval Augmented Generation?",
    "What is the purpose of embeddings in RAG?",
    "What is the role of a vector database in RAG?",
    "Which year was the Attention Is All You Need paper published?"
]

# IMPORTANT:
# Replace these answers with verified answers
# based on the documents in your knowledge base.

eval_ground_truths = [
    "Retrieval Augmented Generation combines information retrieval "
    "with language generation to produce answers grounded in external data.",

    "Embeddings convert text into numerical vectors that represent "
    "semantic meaning and enable similarity-based retrieval.",

    "A vector database stores embeddings and retrieves relevant "
    "documents based on semantic similarity.",

    "The Attention Is All You Need paper was published in 2017."
]


# --------------------------------------------------
# STEP 4: Execute the actual RAG pipeline
# --------------------------------------------------

def generate_evaluation_data(qa, questions):

    answers = []
    contexts = []

    for question in questions:

        print("\nProcessing:", question)

        response = qa.invoke({
            "query": question
        })

        # Collect generated answer
        answer = response["result"]

        # Collect retrieved documents
        retrieved_docs = response["source_documents"]

        retrieved_contexts = [
            doc.page_content
            for doc in retrieved_docs
        ]

        answers.append(answer)
        contexts.append(retrieved_contexts)

        print("Generated Answer:", answer)
        print("Retrieved Documents:", len(retrieved_contexts))

    return answers, contexts


# --------------------------------------------------
# STEP 5: Run RAGAS evaluation
# --------------------------------------------------

def evaluate_rag_pipeline():

    print("\nInitializing RAG pipeline...")

    qa = initialize_rag_pipeline()

    print("\nGenerating answers and retrieving contexts...")

    eval_answers, eval_contexts = generate_evaluation_data(
        qa,
        eval_questions
    )

    # Create RAGAS evaluation dataset
    eval_dataset = Dataset.from_dict({

        "question": eval_questions,

        "answer": eval_answers,

        "contexts": eval_contexts,

        "ground_truth": eval_ground_truths

    })

    print("\nRunning RAGAS evaluation...")

    result = evaluate(
        dataset=eval_dataset,

        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ],

        llm=ChatOpenAI(
            model="gpt-4o-mini",
            api_key=API_KEY,
            temperature=0
        ),

        embeddings=OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=API_KEY
        )
    )

    # Convert results into a DataFrame
    results_df = result.to_pandas()

    print("\n========== RAGAS EVALUATION RESULTS ==========\n")

    print(results_df.to_string(index=False))

    # Save results
    results_df.to_csv(
        "ragas_evaluation_results.csv",
        index=False
    )

    print("\nEvaluation completed successfully.")

    print("Results saved to ragas_evaluation_results.csv")


# --------------------------------------------------
# STEP 6: Execute
# --------------------------------------------------

if __name__ == "__main__":

    evaluate_rag_pipeline()
