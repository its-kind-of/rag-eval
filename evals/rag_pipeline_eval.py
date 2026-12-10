from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)
from deepeval.evaluate import AsyncConfig


from src.rag_pipeline import RagPipeline
from evals.harness import (
    load_goldens, 
    summarize_by_metric, 
    print_summary
)
from evals.groq_job import GroqJudge

load_dotenv()

GOLDEN_PATH = "goldens/faithfullness_dataset.json"
JUDGE_MODEL = GroqJudge()
THRESHOLD = 0.7

MAX_TEST_CASES = 3

def buil_test_cases(rag, goldens):
    test_cases = []

    for index, golden in enumerate(goldens, start=1):
        query = golden['query']
        print(f"\n[{index}/{len(goldens)}] Generating: {query}")

        result = rag.invoke(query)

        context = result['context']

        if isinstance(context, str):
            context = [context]

        test_cases.append(
            LLMTestCase(
                input=query, 
                actual_output=result['answer'], 
                retrieval_context=context,
            )
        )

    return test_cases

def build_metrics():
    return [
        ContextualRelevancyMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
            async_mode=False,
        ),
        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=False,
            async_mode=False,
        ),
        AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=False,
            async_mode=False,
        ),
    ]



def run(rag):
    goldens = load_goldens(GOLDEN_PATH)[:MAX_TEST_CASES]

    if not goldens:
        raise ValueError('No golden test cases found.')

    test_cases = buil_test_cases(rag, goldens)

    print(f"\nEvaluating {len(test_cases)} RAG test cases...")
    print(f"JUDGE: {JUDGE_MODEL.get_model_name()}")

    result = evaluate(
        test_cases=test_cases, 
        metrics=build_metrics(), 
        async_config=AsyncConfig(run_async=False), 
    )

    return summarize_by_metric(result)


def run_local():
    """standalone convenience: build the pipeline, then run."""
    return run(RagPipeline())

if __name__=="__main__":
    print_summary("rag_pipeline", run_local())
