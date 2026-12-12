
import os
import asyncio
import pandas as pd

from dotenv import load_dotenv
from openai import AsyncOpenAI

from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# RAGAS metrics
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)

from ragas.llms import llm_factory
from ragas.embeddings import OpenAIEmbeddings as RagasOpenAIEmbeddings


# --------------------------------------------------
# STEP 1: Load environment variables
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    raise ValueError("OPENAI_API_KEY not found in .env file")


# --------------------------------------------------
# STEP 2: Initialize Chroma database
# --------------------------------------------------

DB_PATH = "chroma_db"

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=API_KEY
)

store = Chroma(
    persist_directory=DB_PATH,
    embedding_function=embeddings
)

if store._collection.count() == 0:
    raise ValueError("Chroma database is empty.")

print("Chroma database loaded successfully.")

print("Total documents:", store._collection.count())


# --------------------------------------------------
# STEP 3: Initialize retriever
# --------------------------------------------------

retriever = store.as_retriever(
    search_kwargs={"k": 3}
)


# --------------------------------------------------
# STEP 4: Create prompt template
# --------------------------------------------------

prompt = ChatPromptTemplate.from_template(
    """
    Answer using only the provided context.

    If the answer is not available in the context,
    state that you do not have enough information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
)


# --------------------------------------------------
# STEP 5: Initialize LLM
# --------------------------------------------------

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=API_KEY,
    temperature=0
)


# --------------------------------------------------
# STEP 6: Create RAG chain
# --------------------------------------------------

parser = StrOutputParser()

chain = prompt | llm | parser


def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )


# --------------------------------------------------
# STEP 7: Evaluation questions
# --------------------------------------------------

eval_questions = [
    "What is the Transformer architecture?",
    "What is self-attention?",
    "What is multi-head attention?"
]

eval_ground_truths = [
    "The Transformer is a neural network architecture "
    "based on attention mechanisms.",

    "Self-attention allows each token to attend to "
    "other tokens in a sequence.",

    "Multi-head attention uses multiple attention "
    "mechanisms in parallel."
]


# --------------------------------------------------
# STEP 8: Initialize RAGAS evaluator
# --------------------------------------------------

judge_client = AsyncOpenAI(
    api_key=API_KEY
)

ragas_llm = llm_factory(
    "gpt-4o-mini",
    client=judge_client
)

ragas_embeddings = RagasOpenAIEmbeddings(
    client=judge_client,
    model="text-embedding-3-small"
)

faithfulness = Faithfulness(
    llm=ragas_llm
)

answer_relevancy = AnswerRelevancy(
    llm=ragas_llm,
    embeddings=ragas_embeddings
)

context_precision = ContextPrecision(
    llm=ragas_llm
)

context_recall = ContextRecall(
    llm=ragas_llm
)


# --------------------------------------------------
# STEP 9: Run RAGAS evaluation
# --------------------------------------------------

async def evaluate_rag():

    results = []

    for q, ground_truth in zip(
        eval_questions,
        eval_ground_truths
    ):

        print("\n" + "=" * 60)
        print("Processing:", q)

        # Retrieve documents
        docs = retriever.invoke(q)

        contexts = [
            doc.page_content for doc in docs
        ]

        if not contexts:
            raise ValueError(
                f"No documents retrieved for: {q}"
            )

        # Display retrieved documents
        print("\nRetrieved documents:")

        for i, context in enumerate(contexts, 1):
            print(f"\nDocument {i}:")
            print(context[:500])

        # Generate answer
        answer = chain.invoke({
            "context": format_docs(docs),
            "question": q
        })

        print("\nGenerated answer:")
        print(answer)

        # ------------------------------------------
        # Faithfulness
        # ------------------------------------------

        faith_score = await faithfulness.ascore(
            user_input=q,
            response=answer,
            retrieved_contexts=contexts
        )

        # ------------------------------------------
        # Answer Relevancy
        # ------------------------------------------

        relevancy_score = await answer_relevancy.ascore(
            user_input=q,
            response=answer
        )

        # ------------------------------------------
        # Context Precision
        # ------------------------------------------

        precision_score = await context_precision.ascore(
            user_input=q,
            reference=ground_truth,
            retrieved_contexts=contexts
        )

        # ------------------------------------------
        # Context Recall
        # ------------------------------------------

        recall_score = await context_recall.ascore(
            user_input=q,
            reference=ground_truth,
            retrieved_contexts=contexts
        )

        # ------------------------------------------
        # Store results
        # ------------------------------------------

        results.append({

            "question": q,

            "answer": answer,

            "faithfulness": faith_score.value,

            "answer_relevancy": relevancy_score.value,

            "context_precision": precision_score.value,

            "context_recall": recall_score.value

        })

        print("\nEvaluation scores:")

        print("Faithfulness:", faith_score.value)

        print("Answer Relevancy:", relevancy_score.value)

        print("Context Precision:", precision_score.value)

        print("Context Recall:", recall_score.value)


    # --------------------------------------------------
    # STEP 10: Display results
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    print("\n========== RAGAS EVALUATION RESULTS ==========\n")

    print(results_df.to_string(index=False))


    # --------------------------------------------------
    # STEP 11: Export results
    # --------------------------------------------------

    results_df.to_csv(
        "ragas_evaluation_results.csv",
        index=False
    )

    print("\nEvaluation completed successfully!")

    print("Results saved to ragas_evaluation_results.csv")


# --------------------------------------------------
# STEP 12: Execute
# --------------------------------------------------

if __name__ == "__main__":

    asyncio.run(evaluate_rag())
