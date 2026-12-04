
import json
import os

from pathlib import Path

from dotenv import load_dotenv

from langchain_openai import (
    ChatOpenAI,
    OpenAIEmbeddings
)

from ragas import (
    EvaluationDataset,
    evaluate
)

from ragas.llms import LangchainLLMWrapper

from ragas.embeddings import (
    LangchainEmbeddingsWrapper
)

from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall
)


load_dotenv()

ROOT = Path(__file__).resolve().parent

REPORT_DIR = ROOT / "reports"


evaluator_llm = LangchainLLMWrapper(
    ChatOpenAI(
        model=os.getenv(
            "EVALUATOR_MODEL",
            "gpt-4o-mini"
        ),
        temperature=0
    )
)

evaluator_embeddings = LangchainEmbeddingsWrapper(
    OpenAIEmbeddings(
        model=os.getenv(
            "EVALUATOR_EMBEDDING_MODEL",
            "text-embedding-3-small"
        )
    )
)


def run_evaluation():

    with open(
        REPORT_DIR / "results.json",
        encoding="utf-8"
    ) as file:

        results = json.load(file)

    systems = sorted({
        row["system"]
        for row in results
    })

    for system in systems:

        rows = [
            row
            for row in results
            if row["system"] == system
            and not row["error"]
            and row["answerable"]
        ]

        if not rows:
            continue

        dataset = EvaluationDataset.from_list([
            {
                "user_input": row["question"],
                "response": row["answer"],
                "retrieved_contexts": row["retrieved_contexts"],
                "reference": row["reference_answer"]
            }
            for row in rows
        ])

        scores = evaluate(
            dataset=dataset,
            metrics=[
                Faithfulness(),
                ResponseRelevancy(),
                LLMContextPrecisionWithReference(),
                LLMContextRecall()
            ],
            llm=evaluator_llm,
            embeddings=evaluator_embeddings
        )

        print(f"\n{system}")

        print(scores)

        df = scores.to_pandas()

        df["question_id"] = [
            row["question_id"]
            for row in rows
        ]

        df["system"] = system

        df.to_csv(
            REPORT_DIR / f"{system}_ragas.csv",
            index=False
        )


if __name__ == "__main__":

    run_evaluation()
