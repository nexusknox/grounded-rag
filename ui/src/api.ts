// Typed client for the grounded-rag HTTP API (see src/grounded_rag/app.py).

export interface DocumentInfo {
  id: number;
  filename: string;
  title: string;
  media_type: string;
  chunks: number;
  created_at: string;
}

export interface Uploaded {
  id: number;
  filename: string;
  created: boolean;
  chunks: number;
}

export interface Citation {
  number: number;
  document_id: number;
  filename: string;
  heading_path: string[];
  page_start: number | null;
  page_end: number | null;
  quote: string;
  start: number;
  end: number;
}

export interface Answer {
  question: string;
  answer: string;
  refused: boolean;
  mode: string;
  note: string | null;
  best_score: number | null;
  citations: Citation[];
  ignored: Citation[];
}

export type AnswerMode = "extractive" | "llm";

/** An error the API explained; `message` is safe to show to the user. */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError(0, "Could not reach the server.");
  }
  if (!response.ok) {
    throw new ApiError(response.status, await errorMessage(response));
  }
  return (response.status === 204 ? undefined : await response.json()) as T;
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    const detail = (body as { detail?: unknown }).detail;
    if (typeof detail === "string") return detail;
    // FastAPI validation errors: a list of {msg, loc}.
    if (Array.isArray(detail) && detail.length > 0) {
      const first = detail[0] as { msg?: unknown };
      if (typeof first.msg === "string") return first.msg;
    }
  } catch {
    // Not JSON: fall through to the generic message.
  }
  return `The server answered ${response.status}.`;
}

export function listDocuments(): Promise<DocumentInfo[]> {
  return request("/api/documents");
}

export function uploadDocument(file: File): Promise<Uploaded> {
  const form = new FormData();
  form.append("file", file);
  return request("/api/documents", { method: "POST", body: form });
}

export function deleteDocument(id: number): Promise<void> {
  return request(`/api/documents/${id}`, { method: "DELETE" });
}

export function ask(question: string, mode: AnswerMode): Promise<Answer> {
  return request("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, mode }),
  });
}
