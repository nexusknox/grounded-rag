import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { AnswerView, sourceLabel } from "./AnswerView";
import type { Answer, Citation } from "./api";

const citation = (over: Partial<Citation> = {}): Citation => ({
  number: 1,
  document_id: 1,
  filename: "returns.md",
  heading_path: ["Returns", "Refunds"],
  page_start: null,
  page_end: null,
  quote: "Refunds are issued within 14 days.",
  start: 0,
  end: 34,
  ...over,
});

const answer = (over: Partial<Answer> = {}): Answer => ({
  question: "When are refunds issued?",
  answer: "Refunds are issued within 14 days. [1]",
  refused: false,
  mode: "extractive",
  note: null,
  best_score: 0.81,
  citations: [citation()],
  ignored: [],
  ...over,
});

describe("sourceLabel", () => {
  it("joins file, headings and pages", () => {
    expect(sourceLabel(citation())).toBe("returns.md › Returns › Refunds");
    expect(sourceLabel(citation({ page_start: 2, page_end: 2 }))).toBe(
      "returns.md › Returns › Refunds · p. 2",
    );
    expect(sourceLabel(citation({ heading_path: [], page_start: 2, page_end: 4 }))).toBe(
      "returns.md · pp. 2–4",
    );
  });
});

describe("AnswerView", () => {
  it("links each marker to its numbered source", () => {
    render(<AnswerView answer={answer()} />);
    expect(screen.getByRole("link", { name: "[1]" })).toHaveAttribute("href", "#citation-1");
    const sources = screen.getByRole("list", { name: "Sources" });
    const item = within(sources).getByRole("listitem");
    expect(item).toHaveAttribute("id", "citation-1");
    expect(item).toHaveTextContent("Refunds are issued within 14 days.");
    expect(item).toHaveTextContent("returns.md › Returns › Refunds");
    expect(screen.getByText(/Extractive answer · best match 0.81/)).toBeInTheDocument();
  });

  it("shows a refusal without sources", () => {
    const refusal = "The documents don't contain an answer to this question.";
    render(<AnswerView answer={answer({ answer: refusal, refused: true, citations: [] })} />);
    expect(screen.getByText(refusal)).toHaveClass("refused");
    expect(screen.queryByRole("list", { name: "Sources" })).not.toBeInTheDocument();
  });

  it("explains passages left out as hidden instructions", () => {
    const ignored = [citation({ filename: "notes.md", heading_path: ["Refund notes"] })];
    render(<AnswerView answer={answer({ ignored })} />);
    const note = screen.getByRole("note");
    expect(note).toHaveTextContent("1 passage was left out");
    expect(note).toHaveTextContent("notes.md › Refund notes");
  });

  it("names the model and shows why an LLM answer was replaced", () => {
    render(<AnswerView answer={answer({ mode: "ollama:llama3.2" })} />);
    expect(screen.getByText(/Written by ollama:llama3.2/)).toBeInTheDocument();
    const note = "ollama:llama3.2 answer not used (citation 1's quote was not found in passage 1)";
    render(<AnswerView answer={answer({ note })} />);
    expect(screen.getByText(note)).toHaveClass("note");
  });
});
