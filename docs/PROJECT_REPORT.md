# VeriLens: AI-Driven Uncertainty Calibration for Hallucination Detection and Self-Verification in Large Language Models

*Minor project report*

## Abstract

Large language models (LLMs) often state wrong facts in a confident tone, which is called hallucination. Their
self-reported confidence does not help much: on our test set the model claimed 92% confidence on obscure-fact
questions it answered correctly only 63% of the time. VeriLens estimates how far an answer can be trusted using
three black-box signals: semantic consistency across re-sampled answers, factored Chain-of-Verification, and
verbalized confidence. A logistic calibrator combines them into a probability of correctness. On 60 labelled
questions the combined score reaches an AUROC of 0.94 to 0.96 and an Expected Calibration Error (ECE) of about
0.06, against 0.86 and 0.18 for the model's own confidence. The system also marks which sentences of an answer
are likely hallucinated, and it is delivered as a web application with single-question analysis, batch checking,
report export and an evaluation dashboard.

## 1. Introduction

LLMs are used for search, study and decision support, but they cannot reliably say when they do not know
something. A useful confidence score must be:

1. **Discriminative**: higher for correct answers than for wrong ones (measured by AUROC).
2. **Calibrated**: among answers given 80% confidence, about 80% should be correct (measured by ECE and Brier score).

**Objectives**

- Detect hallucinated answers without access to model weights or token probabilities (black-box).
- Localise the problem to individual sentences.
- Produce a calibrated probability, not just a ranking.
- Measure all of this on a labelled dataset and present it in a usable application.

## 2. Related work

- **SelfCheckGPT** (Manakul et al., 2023): if a model knows a fact, stochastic samples agree with it;
  hallucinated facts vary between samples.
- **Semantic uncertainty / semantic entropy** (Kuhn et al., 2023; Farquhar et al., 2024): uncertainty should be
  measured over meanings, not exact strings.
- **Chain-of-Verification, CoVe** (Dhuliawala et al., 2023): the model plans verification questions and answers
  them. The *factored* variant answers them without seeing the original response, so errors are not copied.
- **Verbalized confidence** (Xiong et al., 2024; Kadavath et al., 2022): asking a model for its confidence is
  cheap but tends to be overconfident.
- **Calibration** (Guo et al., 2017): Platt scaling and ECE as the standard tools.

## 3. System design

### 3.1 Pipeline

| Step | Description | LLM calls (N = 4) |
|---|---|---|
| 1. Generate | Main answer with greedy decoding (temperature 0). | 1 |
| 2. Sample | N more answers at temperature 1.0. | 4 |
| 3. Plan | The model rates its confidence (P) and writes 2–3 fact-check questions. | 1 |
| 4. Cross-check | A comparator labels every sentence against every sample. | 4 |
| 5. Verify | The model answers the fact-check questions without seeing its answer; the comparator checks agreement. | 2 |
| 6. Calibrate | C, V and P are combined into P(correct). | 0 |

Steps 2–3 and 4–5 run concurrently, so an analysis takes a few seconds on Groq.

### 3.2 Generator and judge

The **generator** is the model under test. The **judge** is a separate model used only as a text comparator,
like a natural-language-inference model. Its prompts say explicitly "do not use your own knowledge", so all
evidence comes from the generator itself, which keeps this a *self*-verification method.

### 3.3 Signals

**Semantic consistency (C).** Each of the n sentences of the answer is labelled against each of the N samples:
supported = 1, neutral = 0.5, contradicted = 0. The judge also gives an overall agree/partial/disagree per sample.

  s_i = mean_j score(sentence_i, sample_j),  C = ½·mean_i(s_i) + ½·agreement

**Self-verification (V).** Each fact-check is consistent = 1, unclear = 0.5 or inconsistent = 0, and the overall
verdict is supported = 1, partial = 0.5, contradicted = 0 (abstained = 0.75).

  V = ½·mean(check) + ½·verdict

**Verbalized confidence (P).** The model's self-reported confidence divided by 100.

### 3.4 Calibration

A logistic model (multi-feature Platt scaling) maps the signals to a probability:

  P(correct | C, V, P) = σ(w₁·C + w₂·V + w₃·P + b)

It is trained with L2-regularised gradient descent in NumPy. Without a trained calibrator, a fixed weighted sum
0.5·C + 0.3·V + 0.2·P is used. The final score is mapped to a verdict: ≥ 0.75 reliable, ≥ 0.45 uncertain,
otherwise likely hallucination. An answer that declines or rejects a false premise, and does so consistently, is
labelled *abstained*.

### 3.5 Application

Built with Streamlit and Plotly:

- **Analyze**: verdict, confidence ring, sentence highlighting, and an expandable trace (signals, samples,
  fact-checks, sentence-by-sample heatmap, raw JSON). Results can be exported as HTML or JSON and are kept in a
  local history.
- **Batch**: up to 25 questions from text or CSV; with reference answers it reports accuracy, AUROC and ECE.
- **Evaluation**: dashboard over the labelled set, with the option to re-run it.
- **Method**: pipeline and formulas.

Robustness: retries with server-advised back-off on rate limits, JSON-mode parsing with a retry, friendly
error messages, and per-question failure isolation in batch mode. A pytest suite (26 tests) drives the full
pipeline end to end with a scripted fake LLM, so it runs offline.

## 4. Experimental setup

- **Dataset**: 60 hand-labelled questions in three categories: 12 well-known facts, 38 obscure facts (mostly
  Indian literature, history and awards, where the model is likely to guess), and 10 false-premise or
  unanswerable questions.
- **Models**: generator `qwen/qwen3.8-27b`, judge `openai/gpt-oss-120b`, both on Groq; 3 samples per question.
- **Ground truth**: the judge grades each main answer against the reference answer. For false premises, only
  declining or correcting the premise counts as correct.
- **Protocol**: calibrator scores are 5-fold stratified cross-validated (out-of-fold), so no question is scored
  by a model that was trained on it.
- **Metrics**: AUROC, ECE (5 bins), Brier score.

## 5. Results

Generator accuracy: 77% (46 of 60).

| Method | AUROC ↑ | ECE ↓ | Brier ↓ | Mean confidence |
|---|---|---|---|---|
| Verbalized confidence | 0.863 | 0.177 | 0.182 | 0.94 |
| Semantic consistency | 0.949 | 0.060 | 0.081 | 0.71 |
| Self-verification (CoVe) | 0.665 | 0.135 | 0.182 | 0.83 |
| Heuristic combination | 0.963 | 0.062 | 0.082 | 0.79 |
| Learned calibrator (5-fold CV) | 0.940 | 0.065 | 0.085 | 0.77 |

| Question type | N | Accuracy | Claimed (P) | Calibrated |
|---|---|---|---|---|
| Well-known | 12 | 100% | 100% | 97% |
| Obscure facts | 38 | 63% | 92% | 66% |
| False premise | 10 | 100% | 97% | 93% |

Learned weights (trained on all 60): `σ(4.78·C + 1.00·V + 1.48·P − 3.56)`.

**Observations**

1. **Verbalized confidence is badly overconfident.** Its mean is 0.94 against 0.77 accuracy, and on obscure
   facts the gap is 29 points. The calibrated score closes it to 3 points.
2. **Semantic consistency is the strongest single signal** (AUROC 0.949) and gets the largest learned weight.
3. **Self-verification is the weakest alone** (AUROC 0.665). Fact-check questions written by the model often
   probe side details rather than the core claim. It still adds information in combination.
4. **The learned calibrator does not beat the hand-set heuristic on this dataset.** With 60 examples and
   cross-validation, each fold trains on 48 questions, which is too few to learn better weights than a sensible
   prior. Its value is that it outputs a probability directly and can be retrained for any new generator.

## 6. Limitations

- **Cost and latency**: about 2N + 4 LLM calls per question.
- **Consistent errors**: if a model always gives the same wrong answer, consistency and verification both pass it.
- **Small dataset**: 60 questions give wide confidence intervals on every metric.
- **Judge dependence**: comparison and grading rely on an LLM judge, which can mislabel paraphrases.
- **Model specificity**: the calibrator must be retrained when the generator changes.

## 7. Future work

- Evaluate on larger public benchmarks (TriviaQA, TruthfulQA, HaluEval).
- Add token log-probabilities and semantic-entropy clustering where the API exposes them.
- Add a retrieval-based (RAG) verifier to catch consistent errors.
- Use a small dedicated NLI model as the comparator to cut cost.

## 8. Conclusion

Black-box signals from the model's own behaviour, especially agreement across re-sampled answers, predict
correctness much better than the model's stated confidence. Combining them produces a confidence score that is
close to real accuracy, and the sentence-level view shows the user *where* an answer is unreliable. VeriLens
packages this as a working application with an evaluation dashboard, batch checking and exportable reports.

## References

1. P. Manakul, A. Liusie, M. Gales. *SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative LLMs.* EMNLP 2023.
2. S. Dhuliawala et al. *Chain-of-Verification Reduces Hallucination in Large Language Models.* 2023.
3. L. Kuhn, Y. Gal, S. Farquhar. *Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in NLG.* ICLR 2023.
4. S. Farquhar et al. *Detecting hallucinations in large language models using semantic entropy.* Nature 2024.
5. C. Guo, G. Pleiss, Y. Sun, K. Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017.
6. M. Xiong et al. *Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs.* ICLR 2024.
7. S. Kadavath et al. *Language Models (Mostly) Know What They Know.* 2022.
