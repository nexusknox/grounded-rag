"""Measure retrieval and answer quality on a question set with known answers.

The set (eval/ in the repository) is a small fictional corpus and questions of three
kinds: paraphrases (few shared words with the answer), exact terms (IDs, error codes,
names) and questions the corpus does not answer. Each answerable question lists
evidence: text that the right passage, and the right answer sentence, must contain.

Metrics:

* recall@k: share of answerable questions with a relevant chunk in the top k;
* MRR@k: mean of 1 / rank of the first relevant chunk (0 if none in the top k);
  both for hybrid, vector-only and keyword-only retrieval, to show what each adds;
* answer accuracy: answerable questions answered (not refused) with a citation whose
  quote contains the evidence;
* refusal accuracy: unanswerable questions that were refused;
* groundedness: answers whose every citation matches the stored text exactly.

Answers are computed once with the refusal threshold switched off, keeping each cited
sentence's score. The result at any threshold t follows exactly: the question is refused
if its best score is below t, and otherwise cites the sentences scoring at least t. So
the report also shows answer and refusal accuracy across a range of thresholds: the
trade-off the threshold is chosen from.

Run: python -m grounded_rag.evaluate --embedder fastembed  (needs an empty database in
DATABASE_URL). It prints a Markdown report and exits with 1 if a threshold is missed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from grounded_rag.answer import answer_question, verify_citations
from grounded_rag.config import Settings
from grounded_rag.embed import Embedder, make_embedder
from grounded_rag.ingest import ingest
from grounded_rag.migrations import migrate
from grounded_rag.retrieve import Mode, retrieve

MODES: tuple[Mode, ...] = ("hybrid", "vector", "keyword")
DEFAULT_DIRECTORY = Path("eval")
_SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Question:
    id: str
    kind: str
    question: str
    answerable: bool
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class Dataset:
    documents: dict[str, bytes]
    questions: list[Question]


def contains(text: str, evidence: Sequence[str]) -> bool:
    """True if the text contains any evidence string (case and whitespace ignored)."""
    flat = _SPACE.sub(" ", text).lower()
    return any(_SPACE.sub(" ", e).lower() in flat for e in evidence)


def load_dataset(directory: Path = DEFAULT_DIRECTORY) -> Dataset:
    documents = {p.name: p.read_bytes() for p in sorted((directory / "corpus").iterdir())}
    questions = []
    lines = (directory / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        raw = json.loads(line)
        question = Question(
            raw["id"], raw["kind"], raw["question"], raw["answerable"], tuple(raw["evidence"])
        )
        if question.answerable != bool(question.evidence):
            raise ValueError(f"line {number}: answerable questions need evidence, others none")
        questions.append(question)
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("question ids must be unique")
    return Dataset(documents, questions)


@dataclass
class Outcome:
    question: Question
    first_relevant_rank: dict[str, int | None] = field(default_factory=dict)  # per mode
    best_score: float | None = None  # None: nothing was retrieved
    cited: list[tuple[str, float]] = field(default_factory=list)  # (quote, score), no threshold
    grounded: bool = True

    def refused(self, threshold: float) -> bool:
        return self.best_score is None or self.best_score < threshold

    def correct(self, threshold: float) -> bool:
        """Answered, with a citation at or above the threshold that holds the evidence."""
        return (
            self.question.answerable
            and not self.refused(threshold)
            and any(s >= threshold and contains(q, self.question.evidence) for q, s in self.cited)
        )


SWEEP = tuple(round(0.5 + 0.025 * i, 3) for i in range(15))  # 0.500 ... 0.850


@dataclass
class Report:
    model: str
    k: int
    threshold: float  # the refusal threshold the headline answer metrics use
    outcomes: list[Outcome]

    def _answerable(self) -> list[Outcome]:
        return [o for o in self.outcomes if o.question.answerable]

    def recall(self, mode: str) -> float:
        rows = self._answerable()
        return sum(o.first_relevant_rank[mode] is not None for o in rows) / len(rows)

    def mrr(self, mode: str) -> float:
        rows = self._answerable()
        return sum(1 / r for o in rows if (r := o.first_relevant_rank[mode])) / len(rows)

    def answer_accuracy(self, threshold: float | None = None) -> float:
        t = self.threshold if threshold is None else threshold
        rows = self._answerable()
        return sum(o.correct(t) for o in rows) / len(rows)

    def refusal_accuracy(self, threshold: float | None = None) -> float:
        t = self.threshold if threshold is None else threshold
        rows = [o for o in self.outcomes if not o.question.answerable]
        return sum(o.refused(t) for o in rows) / len(rows)

    def groundedness(self) -> float:
        answered = [o for o in self.outcomes if o.cited]
        return sum(o.grounded for o in answered) / len(answered) if answered else 1.0

    def metrics(self) -> dict[str, float]:
        values = {f"{m}_recall_at_{self.k}": self.recall(m) for m in MODES}
        values |= {f"{m}_mrr_at_{self.k}": self.mrr(m) for m in MODES}
        values |= {
            "answer_accuracy": self.answer_accuracy(),
            "refusal_accuracy": self.refusal_accuracy(),
            "groundedness": self.groundedness(),
        }
        return values

    def failures(self, thresholds: dict[str, float]) -> list[str]:
        metrics = self.metrics()
        return [
            f"{name} is {metrics[name]:.3f}, below the minimum {minimum}"
            for name, minimum in thresholds.items()
            if not name.startswith("_") and metrics[name] < minimum
        ]

    def markdown(self) -> str:
        answerable = len(self._answerable())
        lines = [
            f"## Evaluation: {self.model}",
            "",
            f"{len(self.outcomes)} questions ({answerable} answerable,"
            f" {len(self.outcomes) - answerable} not answerable from the documents).",
            "",
            f"| Retrieval | recall@{self.k} | MRR@{self.k} |",
            "|:--|--:|--:|",
            *(f"| {m} | {self.recall(m):.2f} | {self.mrr(m):.2f} |" for m in MODES),
            "",
            "| Answers | |",
            "|:--|--:|",
            f"| answer accuracy | {self.answer_accuracy():.2f} |",
            f"| refusal accuracy | {self.refusal_accuracy():.2f} |",
            f"| groundedness | {self.groundedness():.2f} |",
            "",
            f"Answer metrics use the refusal threshold {self.threshold}. Across thresholds:",
            "",
            "| Threshold | answer accuracy | refusal accuracy |",
            "|--:|--:|--:|",
            *(
                f"| {t:.3f}{' (used)' if t == self.threshold else ''}"
                f" | {self.answer_accuracy(t):.2f} | {self.refusal_accuracy(t):.2f} |"
                for t in sorted({*SWEEP, self.threshold})
            ),
            "",
            "| Question | Kind | Hybrid rank | Vector rank | Keyword rank | Result | Score |",
            "|:--|:--|--:|--:|--:|:--|--:|",
        ]
        for o in self.outcomes:
            ranks = [o.first_relevant_rank.get(m) for m in MODES]
            refused = o.refused(self.threshold)
            if o.question.answerable:
                result = (
                    "correct" if o.correct(self.threshold) else ("refused" if refused else "wrong")
                )
            else:
                result = "refused" if refused else "answered (should refuse)"
            score = f"{o.best_score:.3f}" if o.best_score is not None else "-"
            cells = " | ".join("-" if r is None else str(r) for r in ranks)
            lines.append(f"| {o.question.id} | {o.question.kind} | {cells} | {result} | {score} |")
        return "\n".join(lines) + "\n"


def evaluate(conn: psycopg.Connection, embedder: Embedder, dataset: Dataset, k: int = 5) -> Report:
    """Ingest the corpus into the (empty) database and run every question."""
    for filename, data in dataset.documents.items():
        ingest(conn, filename, data, embedder)
    outcomes = []
    for question in dataset.questions:
        outcome = Outcome(question)
        if question.answerable:
            for mode in MODES:
                hits = retrieve(conn, embedder, question.question, k=k, mode=mode)
                outcome.first_relevant_rank[mode] = next(
                    (rank for rank, h in enumerate(hits, 1) if contains(h.text, question.evidence)),
                    None,
                )
        # No threshold here: the outcome records every score, and the report applies
        # thresholds afterwards.
        answer = answer_question(conn, embedder, question.question, k=k, min_similarity=-1.0)
        outcome.best_score = answer.best_score
        outcome.cited = [(c.quote, c.score) for c in answer.citations]
        outcome.grounded = verify_citations(conn, answer)
        outcomes.append(outcome)
    return Report(embedder.model, k, embedder.min_answer_similarity, outcomes)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--embedder", default="fastembed", choices=["fastembed", "hashing"])
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--thresholds", type=Path, help="JSON file of minimum metric values")
    parser.add_argument("--report", type=Path, help="also write the Markdown report here")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    migrate(settings.database_url)
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        if conn.execute("SELECT count(*) FROM documents").fetchone() != (0,):
            parser.error("the database must be empty: evaluation results depend on its contents")
        report = evaluate(conn, make_embedder(args.embedder), load_dataset(args.directory))
    text = report.markdown()
    print(text)
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    if args.thresholds:
        thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
        if failures := report.failures(thresholds):
            print("\n".join(["Below the thresholds:", *failures]), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
