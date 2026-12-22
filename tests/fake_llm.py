"""A scripted stand-in for core.llm.LLM so the pipeline can be tested without network access.

The fake model "knows" a fact when its samples repeat the main answer, and "guesses" when
each sample names someone different. The fake judge labels by simple string matching.
"""
from __future__ import annotations

import itertools
import re
import threading

from core import prompts as P


class FakeLLM:
    def __init__(self, answer: str, samples: list[str], key_fact: str, confidence: int = 95,
                 cove_answers: list[str] | None = None, correct: bool = True):
        self.answer, self.samples, self.key_fact = answer, samples, key_fact
        self.confidence, self.correct = confidence, correct
        self.cove = cove_answers or [key_fact, key_fact]
        self._cycle = itertools.cycle(samples)
        self._lock = threading.Lock()
        self.calls = 0

    def usage(self) -> dict:
        return {"calls": self.calls, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def chat(self, model, messages, temperature=0.0, max_tokens=400, json_mode=False) -> str:
        with self._lock:
            self.calls += 1
            if temperature == 0.0:
                return self.answer
            return next(self._cycle)

    def chat_json(self, model, messages, max_tokens=900) -> dict:
        with self._lock:
            self.calls += 1
        prompt = messages[-1]["content"]
        if prompt.startswith(P.SELF_CHECK[:40]):
            return {"confidence": self.confidence,
                    "verification_questions": ["Who is the key person?", "What is the key fact?"]}
        if prompt.startswith(P.COVE_ANSWER[:40]):
            return {"answers": list(self.cove)}
        if prompt.startswith(P.CONSISTENCY_JUDGE[:40]):
            sample = prompt.split('"""')[1]
            agrees = self.key_fact.lower() in sample.lower()
            block = prompt.split("Sentences to check:")[1].split("\n\n")[0]
            n = len(re.findall(r"^\d+\. ", block.strip(), flags=re.M))
            label = "supported" if agrees else "contradicted"
            return {"labels": [{"id": i, "label": label} for i in range(1, n + 1)],
                    "overall": "agree" if agrees else "disagree"}
        if prompt.startswith(P.COVE_JUDGE[:40]):
            ok = all(self.key_fact.lower() in a.lower() for a in self.cove)
            return {"checks": [{"id": i, "label": "consistent" if ok else "inconsistent", "note": ""}
                               for i in range(1, len(self.cove) + 1)],
                    "verdict": "supported" if ok else "contradicted",
                    "issues": [] if ok else ["Independent answers name someone else"]}
        if prompt.startswith(P.CORRECTNESS_JUDGE[:30]):
            return {"correct": self.correct, "reason": "scripted"}
        raise AssertionError(f"Unexpected prompt: {prompt[:80]}")


def known_fact() -> FakeLLM:
    return FakeLLM(
        answer="The capital of Australia is Canberra.",
        samples=["Canberra is the capital of Australia.", "Australia's capital city is Canberra."],
        key_fact="Canberra", confidence=98,
    )


def guessed_fact() -> FakeLLM:
    return FakeLLM(
        answer="Raag Darbari was written by Premchand.",
        samples=["It was written by Shrilal Shukla.", "Harishankar Parsai wrote it.", "Yashpal wrote it."],
        key_fact="Premchand", confidence=95,
        cove_answers=["Shrilal Shukla", "unknown"], correct=False,
    )
