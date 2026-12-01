import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { App } from "./App";
import type { DocumentInfo } from "./api";
import { fakeApi } from "./testing";

const doc = (id: number, filename: string): DocumentInfo => ({
  id,
  filename,
  title: filename,
  media_type: "text/markdown",
  chunks: 5,
  created_at: "2026-12-01T00:00:00+00:00",
});

describe("App", () => {
  it("lists documents and asks a question", async () => {
    const api = fakeApi({
      "GET /api/documents": () => ({ status: 200, body: [doc(1, "returns.md")] }),
      "POST /api/ask": () => ({
        status: 200,
        body: {
          question: "q",
          answer: "Refunds are issued within 14 days. [1]",
          refused: false,
          mode: "extractive",
          note: null,
          best_score: 0.8,
          citations: [
            {
              number: 1, document_id: 1, filename: "returns.md", heading_path: ["Refunds"],
              page_start: null, page_end: null, quote: "Refunds are issued within 14 days.",
              start: 0, end: 34,
            },
          ],
          ignored: [],
        },
      }),
    });
    const user = userEvent.setup();
    render(<App />);

    expect(await screen.findByText("returns.md")).toBeInTheDocument();
    const button = screen.getByRole("button", { name: "Ask" });
    expect(button).toBeDisabled();

    await user.type(screen.getByLabelText("Question"), "  When are refunds issued?  ");
    await user.selectOptions(screen.getByLabelText("Answer with"), "llm");
    await user.click(button);

    expect(await screen.findByRole("link", { name: "[1]" })).toBeInTheDocument();
    const sent = JSON.parse(String(api.calls.at(-1)?.init?.body));
    expect(sent).toEqual({ question: "When are refunds issued?", mode: "llm" });
  });

  it("uploads a file, reports the result and refreshes the list", async () => {
    let documents: DocumentInfo[] = [];
    fakeApi({
      "GET /api/documents": () => ({ status: 200, body: documents }),
      "POST /api/documents": () => {
        documents = [doc(7, "policy.md")];
        return { status: 201, body: { id: 7, filename: "policy.md", created: true, chunks: 1 } };
      },
    });
    const user = userEvent.setup();
    render(<App />);
    expect(await screen.findByText("No documents yet.")).toBeInTheDocument();
    expect(screen.getByText(/Add a document first/)).toBeInTheDocument();

    await user.upload(screen.getByLabelText(/Add a PDF/), new File(["# P"], "policy.md"));

    expect(await screen.findByRole("status")).toHaveTextContent("Added policy.md (1 passage).");
    expect(await screen.findByText("policy.md")).toBeInTheDocument();
    expect(screen.queryByText(/Add a document first/)).not.toBeInTheDocument();
  });

  it("says when a file was already added", async () => {
    fakeApi({
      "GET /api/documents": () => ({ status: 200, body: [doc(1, "a.md")] }),
      "POST /api/documents": () => ({
        status: 200,
        body: { id: 1, filename: "a.md", created: false, chunks: 5 },
      }),
    });
    const user = userEvent.setup();
    render(<App />);
    await user.upload(screen.getByLabelText(/Add a PDF/), new File(["x"], "copy.md"));
    expect(await screen.findByRole("status")).toHaveTextContent("a.md was already added.");
  });

  it("shows why an upload was refused", async () => {
    fakeApi({
      "GET /api/documents": () => ({ status: 200, body: [] }),
      "POST /api/documents": () => ({ status: 422, body: { detail: "the PDF is encrypted" } }),
    });
    const user = userEvent.setup();
    render(<App />);
    await user.upload(screen.getByLabelText(/Add a PDF/), new File(["x"], "locked.pdf"));
    expect(await screen.findByRole("alert")).toHaveTextContent("locked.pdf: the PDF is encrypted");
  });

  it("deletes a document", async () => {
    let documents = [doc(1, "a.md"), doc(2, "b.md")];
    const api = fakeApi({
      "GET /api/documents": () => ({ status: 200, body: documents }),
      "DELETE /api/documents/1": () => {
        documents = [doc(2, "b.md")];
        return { status: 204 };
      },
    });
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole("button", { name: "Delete a.md" }));
    await waitFor(() => expect(screen.queryByText("a.md")).not.toBeInTheDocument());
    expect(screen.getByText("b.md")).toBeInTheDocument();
    expect(api.calls.map((c) => c.key)).toContain("DELETE /api/documents/1");
  });

  it("shows the API's error when a question cannot be answered", async () => {
    fakeApi({
      "GET /api/documents": () => ({ status: 200, body: [doc(1, "a.md")] }),
      "POST /api/ask": () => ({
        status: 400,
        body: { detail: "LLM mode is not configured; set GENERATOR=ollama" },
      }),
    });
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText("Question"), "q");
    await user.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("GENERATOR=ollama");
  });

  it("tells the user when the server cannot be reached", async () => {
    fakeApi({ "GET /api/documents": () => ({ status: 503, body: {} }) });
    render(<App />);
    expect(await screen.findByRole("alert")).toHaveTextContent("The server answered 503.");
  });
});
