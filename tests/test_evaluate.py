"""The evaluation suite: its data is consistent, its arithmetic is right, and it runs."""

import json
from pathlib import Path

import psycopg
import pytest

from grounded_rag.answer import answer_question, sentence_spans
from grounded_rag.embed import HashingEmbedder
from grounded_rag.evaluate import (
    MODES,
    Outcome,
    Question,
    Report,
    contains,
    evaluate,
    load_dataset,
    main,
)
from grounded_rag.migrations import migrate
from grounded_rag.parse import parse

EVAL = Path(__file__).parent.parent / "eval"


# ------------------------------------------------------------------------------ the data


def test_every_evidence_string_is_one_sentence_of_the_corpus() -> None:
    # If an evidence string spanned two sentences, or had a typo, no answer could ever
    # match it and the question would count as wrong for the wrong reason.
    dataset = load_dataset(EVAL)
    sentences = [
        block.text[s:e]
        for name, data in dataset.documents.items()
        for block in parse(data, name).blocks
        for s, e in sentence_spans(block.text)
    ]
    for question in dataset.questions:
        for evidence in question.evidence:
            matches = [s for s in sentences if contains(s, [evidence])]
            assert matches, f"{question.id}: {evidence!r} is not inside any one sentence"


def test_the_question_set_has_each_kind() -> None:
    questions = load_dataset(EVAL).questions
    kinds = {q.kind for q in questions}
    assert kinds == {"paraphrase", "exact", "off-topic", "on-topic"}
    assert sum(q.answerable for q in questions) >= 20
    assert sum(not q.answerable for q in questions) >= 10
    thresholds = json.loads((EVAL / "thresholds.json").read_text())
    assert thresholds["groundedness"] == 1.0


def test_contains_ignores_case_and_whitespace() -> None:
    assert contains("Refunds are\n  issued within 14 days.", ["refunds ARE issued"])
    assert not contains("Refunds are issued.", ["refunds were issued"])


def test_bad_datasets_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "a.md").write_text("# A\n\nText.")
    line = {"id": "x", "kind": "exact", "question": "q", "answerable": True, "evidence": []}
    (tmp_path / "questions.jsonl").write_text(json.dumps(line))
    with pytest.raises(ValueError, match="answerable questions need evidence"):
        load_dataset(tmp_path)
    line |= {"evidence": ["Text"]}
    (tmp_path / "questions.jsonl").write_text(json.dumps(line) + "\n" + json.dumps(line))
    with pytest.raises(ValueError, match="unique"):
        load_dataset(tmp_path)


# ------------------------------------------------------------------------------ arithmetic


def outcome(
    answerable: bool, rank: int | None, score: float, *, evidence_cited: bool = True
) -> Outcome:
    question = Question("q", "exact", "q?", answerable, ("refund",) if answerable else ())
    quote = "Refunds take 14 days." if evidence_cited else "Orders ship fast."
    o = Outcome(question, best_score=score, cited=[(quote, score)])
    o.first_relevant_rank = {m: rank for m in MODES} if answerable else {}
    return o


def test_metrics_at_the_report_threshold_and_across_thresholds() -> None:
    report = Report(
        "m",
        5,
        0.7,
        [
            outcome(True, 1, 0.80),  # correct
            outcome(True, 2, 0.75),  # correct
            outcome(True, None, 0.60),  # refused at 0.7, correct at 0.55
            outcome(True, 4, 0.90, evidence_cited=False),  # answered with the wrong sentence
            outcome(False, None, 0.50),  # refused
            outcome(False, None, 0.80),  # answered: should have been refused
        ],
    )
    assert report.recall("hybrid") == pytest.approx(3 / 4)
    assert report.mrr("hybrid") == pytest.approx((1 + 1 / 2 + 0 + 1 / 4) / 4)
    assert (report.answer_accuracy(), report.refusal_accuracy()) == (2 / 4, 1 / 2)
    assert (report.answer_accuracy(0.55), report.refusal_accuracy(0.55)) == (3 / 4, 1 / 2)
    assert (report.answer_accuracy(0.85), report.refusal_accuracy(0.85)) == (0, 1)
    assert report.groundedness() == 1.0
    report.outcomes[0].grounded = False
    assert report.groundedness() == pytest.approx(5 / 6)

    failures = report.failures({"_comment": 1, "answer_accuracy": 0.6, "hybrid_recall_at_5": 0.7})
    assert failures == ["answer_accuracy is 0.500, below the minimum 0.6"]
    text = report.markdown()
    assert "| hybrid | 0.75 | 0.44 |" in text
    assert "| answer accuracy | 0.50 |" in text
    assert "| 0.700 (used) | 0.50 | 0.50 |" in text
    assert "| 0.850 | 0.00 | 1.00 |" in text
    assert "answered (should refuse)" in text


def test_a_question_with_nothing_retrieved_counts_as_refused() -> None:
    o = Outcome(Question("q", "off-topic", "q?", False, ()))
    assert o.refused(0.0)
    assert not o.correct(0.0)


def test_judging_later_matches_answering_with_the_threshold(database_url: str) -> None:
    # The sweep is only honest if applying a threshold afterwards gives exactly what
    # answering with that threshold gives. Check it question by question.
    migrate(database_url)
    embedder = HashingEmbedder()
    dataset = load_dataset(EVAL)
    with psycopg.connect(database_url, autocommit=True) as conn:
        report = evaluate(conn, embedder, dataset)
        for threshold in (0.1, 0.2, 0.3, 0.45):
            for o in report.outcomes:
                direct = answer_question(
                    conn, embedder, o.question.question, min_similarity=threshold
                )
                assert o.refused(threshold) == direct.refused, (o.question.id, threshold)
                kept = [q for q, s in o.cited if s >= threshold]
                assert kept == ([] if direct.refused else [c.quote for c in direct.citations])


# ------------------------------------------------------------------------------ running it


def test_the_suite_runs_end_to_end(database_url: str) -> None:
    # The hashing embedder is not semantic, so this checks the machinery, not quality:
    # every citation must check out, and exact terms must be found by keyword search.
    migrate(database_url)
    with psycopg.connect(database_url, autocommit=True) as conn:
        report = evaluate(conn, HashingEmbedder(), load_dataset(EVAL))
    assert report.groundedness() == 1.0
    exact = [o for o in report.outcomes if o.question.kind == "exact"]
    assert all(o.first_relevant_rank["keyword"] is not None for o in exact), report.markdown()
    assert all(o.first_relevant_rank["hybrid"] is not None for o in exact), report.markdown()


def test_command_line(
    database_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATABASE_URL", database_url)
    strict = tmp_path / "strict.json"
    strict.write_text(json.dumps({"answer_accuracy": 1.01}))
    report = tmp_path / "report.md"
    args = ["--embedder", "hashing", "--directory", str(EVAL), "--report", str(report)]

    assert main([*args, "--thresholds", str(strict)]) == 1
    assert report.read_text().startswith("## Evaluation: hashing-256")
    assert "answer_accuracy is" in capsys.readouterr().err

    with pytest.raises(SystemExit):  # the database now holds the corpus
        main(args)
    assert "must be empty" in capsys.readouterr().err
