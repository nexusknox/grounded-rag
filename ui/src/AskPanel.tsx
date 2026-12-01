import { useState, type FormEvent } from "react";

import { AnswerView } from "./AnswerView";
import { ApiError, ask, type Answer, type AnswerMode } from "./api";

export function AskPanel({ hasDocuments }: { hasDocuments: boolean }) {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<AnswerMode>("extractive");
  const [busy, setBusy] = useState(false);
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    const text = question.trim();
    if (!text) return;
    setBusy(true);
    setError(null);
    try {
      setAnswer(await ask(text, mode));
    } catch (e) {
      setAnswer(null);
      setError(e instanceof ApiError ? e.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel ask" aria-labelledby="ask-heading">
      <h2 id="ask-heading">Ask</h2>
      {!hasDocuments && <p className="hint">Add a document first; answers come only from your documents.</p>}
      <form onSubmit={(e) => void submit(e)}>
        <label htmlFor="question">Question</label>
        <textarea
          id="question"
          value={question}
          maxLength={1000}
          rows={3}
          onChange={(e) => setQuestion(e.target.value)}
        />
        <div className="form-row">
          <label htmlFor="mode">Answer with</label>
          <select id="mode" value={mode} onChange={(e) => setMode(e.target.value as AnswerMode)}>
            <option value="extractive">Quotes from the documents</option>
            <option value="llm">Local LLM (Ollama), quotes checked</option>
          </select>
          <button type="submit" disabled={busy || !question.trim()}>
            {busy ? "Answering…" : "Ask"}
          </button>
        </div>
      </form>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {answer && <AnswerView answer={answer} />}
    </section>
  );
}
