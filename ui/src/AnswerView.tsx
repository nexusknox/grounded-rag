import type { Answer, Citation } from "./api";

/** Where a quote came from: "returns.md › Returns › Refunds · p. 2". */
export function sourceLabel(c: Citation): string {
  const place = [c.filename, ...c.heading_path].join(" › ");
  if (c.page_start === null) return place;
  const pages =
    c.page_end !== null && c.page_end !== c.page_start
      ? `pp. ${c.page_start}–${c.page_end}`
      : `p. ${c.page_start}`;
  return `${place} · ${pages}`;
}

/** The answer text with each [n] marker turned into a link to its citation. */
function AnswerText({ text }: { text: string }) {
  const parts = text.split(/(\[\d+\])/);
  return (
    <p className="answer-text">
      {parts.map((part, i) => {
        const marker = /^\[(\d+)\]$/.exec(part);
        return marker ? (
          <sup key={i}>
            <a href={`#citation-${marker[1]}`}>{part}</a>
          </sup>
        ) : (
          <span key={i}>{part}</span>
        );
      })}
    </p>
  );
}

export function AnswerView({ answer }: { answer: Answer }) {
  return (
    <section className="answer" aria-label="Answer">
      {answer.refused ? (
        <p className="refused">{answer.answer}</p>
      ) : (
        <AnswerText text={answer.answer} />
      )}

      {answer.note && <p className="note">{answer.note}</p>}

      {answer.citations.length > 0 && (
        <ol className="citations" aria-label="Sources">
          {answer.citations.map((c) => (
            <li key={c.number} id={`citation-${c.number}`} value={c.number}>
              <blockquote>{c.quote}</blockquote>
              <cite>{sourceLabel(c)}</cite>
            </li>
          ))}
        </ol>
      )}

      {answer.ignored.length > 0 && (
        <div className="ignored" role="note">
          <p>
            {answer.ignored.length === 1
              ? "1 passage was left out because it reads like instructions to an AI:"
              : `${answer.ignored.length} passages were left out because they read like instructions to an AI:`}
          </p>
          <ul>
            {answer.ignored.map((c, i) => (
              <li key={i}>{sourceLabel(c)}</li>
            ))}
          </ul>
        </div>
      )}

      <p className="answer-meta">
        {answer.mode === "extractive" ? "Extractive answer" : `Written by ${answer.mode}`}
        {answer.best_score !== null && ` · best match ${answer.best_score.toFixed(2)}`}
      </p>
    </section>
  );
}
