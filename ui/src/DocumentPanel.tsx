import { useRef, useState } from "react";

import { ApiError, deleteDocument, uploadDocument, type DocumentInfo } from "./api";

interface Props {
  documents: DocumentInfo[];
  onChanged: () => Promise<void>;
}

const ACCEPT = ".pdf,.docx,.md,.markdown,.txt";

export function passages(n: number): string {
  return n === 1 ? "1 passage" : `${n} passages`;
}

function message(error: unknown): string {
  return error instanceof ApiError ? error.message : "Something went wrong.";
}

export function DocumentPanel({ documents, onChanged }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function upload(files: FileList | null) {
    const file = files?.[0];
    if (!file) return;
    setBusy(true);
    setError(null);
    setStatus(`Adding ${file.name}…`);
    try {
      const result = await uploadDocument(file);
      setStatus(
        result.created
          ? `Added ${result.filename} (${passages(result.chunks)}).`
          : `${result.filename} was already added.`,
      );
      await onChanged();
    } catch (e) {
      setStatus(null);
      setError(`${file.name}: ${message(e)}`);
    } finally {
      setBusy(false);
      if (input.current) input.current.value = "";
    }
  }

  async function remove(doc: DocumentInfo) {
    setError(null);
    try {
      await deleteDocument(doc.id);
      setStatus(`Deleted ${doc.filename}.`);
      await onChanged();
    } catch (e) {
      setError(message(e));
    }
  }

  return (
    <section className="panel documents" aria-labelledby="documents-heading">
      <h2 id="documents-heading">Documents</h2>
      <label className="upload">
        <span>Add a PDF, Word or Markdown file</span>
        <input
          ref={input}
          type="file"
          accept={ACCEPT}
          disabled={busy}
          onChange={(e) => void upload(e.target.files)}
        />
      </label>
      <p className="status" role="status">
        {status}
      </p>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {documents.length === 0 ? (
        <p className="empty">No documents yet.</p>
      ) : (
        <ul className="document-list">
          {documents.map((doc) => (
            <li key={doc.id}>
              <span className="document-name" title={doc.title}>
                {doc.filename}
              </span>
              <span className="document-meta">{passages(doc.chunks)}</span>
              <button
                type="button"
                className="link-button"
                aria-label={`Delete ${doc.filename}`}
                onClick={() => void remove(doc)}
              >
                Delete
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
