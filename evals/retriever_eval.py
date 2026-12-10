import os 
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric
from evals.GroqJob import GroqJudge
from deepeval.evaluate import evaluate, AsyncConfig, ErrorConfig

from src.reranker import RerankingRetriver
from evals.harness import load_goldens, summarize_by_metric, print_summary

load_dotenv()

GOLDEN_PATH = 'goldens/retriver_goldens.json'
THRESHOLD = 0.7
JUDGE_MODEL = GroqJudge()

print("ACTIVE GROQ MODEL:", JUDGE_MODEL.get_model_name())
    

def run(retriever):
    goldens = load_goldens(GOLDEN_PATH)


    test_cases = []
    for g in goldens:
        retrieved = retriever.invoke(g['query'])
        retrieval_context = [doc.page_content for doc in retrieved]

        test_cases.append(
            LLMTestCase(
                input=g['query'],
                expected_output=g['ideal_answer'], 
                retrieval_context=retrieval_context, 
                actual_output="(generator not evaluated in this run)"
            )
        )

    metrics = [
        ContextualRecallMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True, async_mode=False),
        ContextualPrecisionMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True, async_mode=False)
    ]

    result = evaluate(
        test_cases=test_cases, 
        metrics=metrics,
        hyperparameters={
            'retriver':'reranker', 
            'embedding_model': 'text-embedding-3-large', 
            'chunk_size': 1000, 
            'chunk_overlap': 150, 
            'top_k': 5, 
            'judge_model': os.getenv("GROQ_MODEL_ID"), 
            'golden_set': GOLDEN_PATH,
        }, 
        async_config=AsyncConfig(
            run_async=False, 
            # max_concurrent=2, 
            # throttle_value=1, 
        ), 
        error_config=ErrorConfig(
            ignore_errors=False
        )
    )
    
    return summarize_by_metric(result)

def run_local():
    """Standalone convenience: build the retriver, then run"""
    return run(RerankingRetriver())

if __name__ == "__main__":
    print_summary("retriver", run_local())