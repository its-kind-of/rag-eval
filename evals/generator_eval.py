from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.evaluate import AsyncConfig

from src.generator import generate
from evals.groq_job import GroqJudge
from evals.harness import load_goldens, summarize_by_metric, print_summary

load_dotenv()

GOLDEN_PATH = "goldens/faithfullness_dataset.json"
JUDGE_MODEL = GroqJudge()
THRESHOLD = 0.7

def run(): 
    goldens = load_goldens(GOLDEN_PATH)[:3]

    test_cases = []
    for g in goldens:
        context = g["ideal_context"]
        answer = generate(g["query"], context)

        test_cases.append(
            LLMTestCase(
                input=g['query'], 
                actual_output=answer, 
                retrieval_context=context,
            )
        )

    metrics = [
        FaithfulnessMetric(
            threshold=THRESHOLD, 
            model=JUDGE_MODEL, 
            include_reason=True,
            async_mode=False
        ), 

        AnswerRelevancyMetric(
            threshold=THRESHOLD, 
            model=JUDGE_MODEL, 
            include_reason=True,
            async_mode=False

        ),
    ]

    result = evaluate(test_cases=test_cases, metrics=metrics, async_config=AsyncConfig(run_async=False))
    return summarize_by_metric(result)


if __name__=="__main__":
    print_summary("generator", run())