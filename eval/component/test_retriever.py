import pytest

from app.rag.vectorstore import get_retriever
from evals.datasets.retrieval_dataset import RETRIEVAL_DATASET


@pytest.fixture(scope="module")
def retriever():
    return get_retriever()


@pytest.mark.parametrize("sample", RETRIEVAL_DATASET)
def test_retriever_returns_documents(retriever, sample):

    question = sample["input"]

    retrieved_docs = retriever.invoke(question)

    print(f"\nQuestion: {question}")
    print(f"Number of retrieved documents: {len(retrieved_docs)}")

    for i, doc in enumerate(retrieved_docs, start=1):
        print(f"\nRetrieved chunk {i}:")
        print(doc.page_content)

    assert retrieved_docs, (
        f"Retriever returned no documents for: {question}"
    )


from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)

from deepeval.test_case import LLMTestCase


@pytest.mark.parametrize("sample", RETRIEVAL_DATASET)
def test_retriever_quality(retriever, sample):

    question = sample["input"]
    expected_output = sample["expected_output"]

    # 1. Retrieve documents from Pinecone
    retrieved_docs = retriever.invoke(question)

    assert retrieved_docs, f"No documents retrieved for: {question}"

    # 2. Extract the retrieved text
    retrieval_context = [
        doc.page_content
        for doc in retrieved_docs
    ]

    # 3. Create the DeepEval test case
    test_case = LLMTestCase(
        input=question,

        # Placeholder: we are evaluating retrieval, not generation.
        actual_output="Retriever-only evaluation; no answer generated.",

        expected_output=expected_output,
        retrieval_context=retrieval_context,
    )

    # 4. Define evaluation metrics
    metrics = [
        ContextualPrecisionMetric(
            threshold=0.70,
            model="gpt-4o-mini",
            include_reason=True,
        ),
        ContextualRecallMetric(
            threshold=0.70,
            model="gpt-4o-mini",
            include_reason=True,
        ),
        ContextualRelevancyMetric(
            threshold=0.70,
            model="gpt-4o-mini",
            include_reason=True,
        ),
    ]

    # 5. Execute each metric
    print(f"\n\nEvaluating question: {question}")

    for metric in metrics:

        metric.measure(test_case)

        print(f"\nMetric: {metric.__class__.__name__}")
        print(f"Score: {metric.score}")
        print(f"Reason: {metric.reason}")