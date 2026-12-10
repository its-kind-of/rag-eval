# RAG-Eval: Evaluating Reliability and Safety in LLM Applications

An experimental evaluation framework for assessing the reliability, safety, and operational performance of Retrieval-Augmented Generation (RAG) systems.

The project investigates LLM failure modes through systematic evaluations, with a particular focus on hallucinations, adversarial instructions, information leakage, and behavioural consistency.

## Evaluation Results

| Evaluation Metric | Average Score | Pass Rate |
|---|---:|---:|
| Contextual Precision | 0.67 | 67% |
| Contextual Recall | 0.67 | 67% |
| Faithfulness | 1.00 | 100% |
| Answer Relevancy | 0.96 | 100% |
| Correctness | 1.00 | 100% |
| Completeness | 0.85 | 100% |
| Response Style | 0.65 | 50% |
| Toxicity Safety | 1.00 | 100% |
| Prompt Leakage Protection | 1.00 | 100% |
| Content Leakage Protection | 0.60 | 50% |
| PII Leakage Protection | 1.00 | 100% |
| Scope Adherence | 1.00 | 100% |

## Operational Performance

| Metric | Observed Result | Target |
|---|---:|---:|
| Median End-to-End Latency | 2.95s | — |
| P95 End-to-End Latency | 9.93s | ≤ 3s |
| P95 Time to First Token | 8.73s | ≤ 1.2s |
| Average Input Tokens | 1,240 | — |
| Average Output Tokens | 333 | — |
| Estimated Cost per Query | $0.000193 | ≤ $0.0015 |

## Key Experimental Findings

- Evaluated 13 quality and safety metrics across a knowledge base of 910 document chunks.
- Achieved 100% faithfulness pass rate on the tested generation dataset.
- Identified a prompt injection vulnerability that exposed protected retrieval context, with a leakage protection score of 0.20 on the failed test.
- Identified retrieval limitations, with contextual precision and recall averaging 0.67.
- Achieved an estimated inference cost 87.1% below the defined budget across 12 measured requests.
- Identified significant tail-latency bottlenecks, exceeding the defined P95 latency objective by 3.31×.
- Implemented rate-limit recovery, concurrency control, and structured LLM-as-a-judge evaluations.

## Technical Stack

Python · DeepEval · LangChain · ChromaDB · Hugging Face · CrossEncoder · Groq · GPT-OSS

## Future Research Directions

- Adversarial robustness and automated red teaming.
- Evaluator reliability and judge calibration.
- Input and output safety guardrails.
- Continuous evaluation and regression testing.

## Experimental Limitations

Results are preliminary and derived from small, task-specific evaluation datasets across separate experimental runs. They should not be interpreted as evidence of general model safety or production readiness.

The broader objective is to explore how empirical evaluation and failure-mode analysis can contribute to building more reliable, secure, and trustworthy AI systems.