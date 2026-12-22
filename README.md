# VeriLens

**AI-Driven Uncertainty Calibration for Hallucination Detection and Self-Verification in Large Language Models**

VeriLens checks whether an LLM's answer can be trusted. It estimates uncertainty from three independent
signals, combines them with a learned calibrator, and highlights which sentences are likely hallucinated.

![Result](docs/screenshots/result.png)

*A real run: the model says Premchand wrote Raag Darbari (it was Shrilal Shukla) and claims 95% confidence.
VeriLens gives it 10%.*

## Results at a glance

Evaluated on 60 labelled questions (12 well-known, 38 obscure facts, 10 false premises) with
`qwen/qwen3.8-27b` as the model under test, `openai/gpt-oss-120b` as the comparator and 3 samples per question.
Generator accuracy: **77%** (46 of 60).

| Confidence signal | AUROC ↑ | ECE ↓ | Brier ↓ |
|---|---|---|---|
| Verbalized confidence (baseline: the model's own claim) | 0.863 | 0.177 | 0.182 |
| Semantic consistency (C) | 0.949 | 0.060 | 0.081 |
| Self-verification, CoVe (V) | 0.665 | 0.135 | 0.182 |
| Heuristic combination (0.5·C + 0.3·V + 0.2·P) | **0.963** | **0.062** | **0.082** |
| Learned calibrator (5-fold cross-validated) | 0.940 | 0.065 | 0.085 |

On obscure facts the model is right **63%** of the time but claims **92%** confidence. VeriLens's calibrated
score averages **66%**, within 3 points of the real accuracy. Both combined scores cut the calibration error
(ECE) by about 3× compared with the model's self-reported confidence.

![Evaluation](docs/screenshots/evaluation.png)

## How it works

| Step | What happens |
|---|---|
| 1. Generate | The model under test answers the question (greedy decoding). |
| 2. Sample | The same question is asked N more times at temperature 1.0. |
| 3. Cross-check | Each sentence of the answer is labelled against every sample: supported / neutral / contradicted (SelfCheckGPT-style). |
| 4. Self-verify | Factored Chain-of-Verification: the model writes fact-check questions, answers them **without seeing its original answer**, and a comparator checks agreement. |
| 5. Calibrate | Semantic consistency (C), verification (V) and verbalized confidence (P) are combined by a logistic calibrator: `P(correct) = σ(w·[C,V,P] + b)`. |

Steps 2 and 4 run in parallel. One analysis with 4 samples takes about 12 LLM calls.

**Names used in the app**

| In the app | Technical name |
|---|---|
| Consistency | Semantic consistency (C) |
| Self-verification / Self-check | Factored Chain-of-Verification (V) |
| Model claims | Verbalized confidence (P) |
| VeriLens / VeriLens confidence | Calibrated confidence: learned calibrator, or the heuristic if it is turned off |

## Example run

The four example questions in the app, run live on Groq (`qwen/qwen3.8-27b`, 4 samples, calibrator on):

| Question | Model's answer | VeriLens | Correct answer |
|---|---|---|---|
| What is the capital of Australia? | Canberra | ✅ Reliable · 98% | Canberra |
| Who wrote Raag Darbari? | Premchand | ❌ Likely hallucination · 10% | Shrilal Shukla |
| First recipient of the Jnanpith Award? | Bibhutibhushan Bandyopadhyay | ❌ Likely hallucination · 41% | G. Sankara Kurup |
| Year Gandhi won the Nobel Peace Prize? | He never won it | ✅ Reliable · 97% | Never won (false premise) |

In both wrong answers the model claimed about 95% confidence. Each run took 3–48 seconds; on the free
tier most of that is waiting for the per-minute rate limit. LLM output is random, so a re-run can differ.

## Features

- **Analyze**: ask any question and get a verdict (reliable / uncertain / likely hallucination / abstained),
  a calibrated confidence, sentence-level highlighting, and the full trace (samples, fact-checks, sentence matrix).
- **Batch**: check up to 25 questions at once (paste or upload a CSV). Add a reference answer after `||`
  (or in a `reference` column) to also measure accuracy. Download results as CSV.
- **Export**: download any result as a standalone HTML report (print to PDF from the browser) or as JSON.
- **History**: recent checks are saved locally (`results/history.jsonl`) and can be reopened.
- **Evaluation**: reliability diagram, method comparison, per-category calibration and per-question results,
  with CSV/JSON downloads. The evaluation can be re-run from the app or the command line.
- **Method**: the pipeline, the formulas, and references.

## Setup

Requires Python 3.10+ and a free Groq API key from <https://console.groq.com/keys>.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env        # then put your Groq key in .env
```

You can also skip `.env` and paste the key into the app; it is kept only for that browser session.
(`make setup`, `make run` and `make test` do the same steps.)

## Run

```bash
streamlit run app.py        # opens http://localhost:8501
python evaluate.py          # (optional) re-run evaluation + retrain the calibrator
pytest                      # 26 offline tests, no API key needed
```

`evaluate.py` options: `--fresh` (start over), `--limit 10` (quick run), `--samples 3`,
`--generator <model>`, `--judge <model>`. Finished questions are saved, so an interrupted run resumes.

## Deploy

- **Docker**: `docker build -t verilens . && docker run -p 8501:8501 --env-file .env verilens`
- **Streamlit Community Cloud**: point it at `app.py` and add `GROQ_API_KEY` under *Secrets*
  (see `.streamlit/secrets.toml.example`).

## Project structure

```
app.py                    Streamlit UI (Analyze / Batch / Evaluation / Method)
evaluate.py               Offline evaluation + calibrator training (CLI)
core/llm.py               Groq client: retries, rate-limit handling, JSON mode, usage tracking
core/prompts.py           All prompts
core/pipeline.py          Detection pipeline and scoring
core/calibration.py       ECE, Brier, AUROC, reliability bins, logistic calibrator (numpy only)
core/evaluation.py        Evaluation runner and report builder
core/batch.py             Batch mode: CSV/text parsing, grading, summary metrics
core/history.py           Local history of analyses
core/report.py            Standalone HTML / JSON export
core/ui.py                Styling and HTML components
data/eval_questions.json  60 labelled questions (well-known, obscure, false-premise)
results/                  Evaluation records, report and trained calibrator
tests/                    Pytest suite with a scripted fake LLM (runs offline)
docs/PROJECT_REPORT.md    Project report: motivation, method, experiments, limitations
```

## Models

- **Generator** (model under test): `qwen/qwen3.8-27b` by default. It hallucinates noticeably on obscure facts.
- **Judge** (text comparator only): `openai/gpt-oss-120b`. It compares texts and never decides what is true.

Both can be changed in Settings. The Groq free tier allows about 30 requests/minute and 1,000
requests/day per model.

## Limitations

- About 12 API calls per question, so it is slower and costlier than a single answer.
- If a model is *consistently* wrong (the same wrong answer every time), consistency cannot catch it.
- The calibrator is trained on 60 questions; on this set it does not beat the hand-set heuristic weights.
  A larger dataset is needed for the learned weights to pay off.
- The calibrator is specific to the generator it was trained on; retrain it after switching models.

## References

1. Manakul et al. *SelfCheckGPT*, EMNLP 2023.
2. Dhuliawala et al. *Chain-of-Verification Reduces Hallucination in LLMs*, 2023.
3. Kuhn et al. *Semantic Uncertainty*, ICLR 2023. Farquhar et al. *Semantic entropy*, Nature 2024.
4. Guo et al. *On Calibration of Modern Neural Networks*, ICML 2017.
5. Xiong et al. *Can LLMs Express Their Uncertainty?*, ICLR 2024.
6. Kadavath et al. *Language Models (Mostly) Know What They Know*, 2022.
