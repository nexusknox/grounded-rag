import { describe, expect, it, vi } from "vitest";

import { ApiError, ask, deleteDocument, listDocuments, uploadDocument } from "./api";
import { fakeApi } from "./testing";

describe("api client", () => {
  it("sends questions as JSON with the chosen mode", async () => {
    const api = fakeApi({
      "POST /api/ask": () => ({ status: 200, body: { answer: "ok" } }),
    });
    await ask("When are refunds issued?", "llm");
    const init = api.calls[0]?.init;
    expect(JSON.parse(String(init?.body))).toEqual({
      question: "When are refunds issued?",
      mode: "llm",
    });
  });

  it("uploads files as multipart form data under the field name the API expects", async () => {
    const api = fakeApi({
      "POST /api/documents": () => ({ status: 201, body: { id: 1 } }),
    });
    await uploadDocument(new File(["# Hi"], "a.md"));
    const body = api.calls[0]?.init?.body;
    expect(body).toBeInstanceOf(FormData);
    expect((body as FormData).get("file")).toBeInstanceOf(File);
  });

  it("returns nothing for 204 responses", async () => {
    fakeApi({ "DELETE /api/documents/3": () => ({ status: 204 }) });
    await expect(deleteDocument(3)).resolves.toBeUndefined();
  });

  it("turns the API's explanation into the error message", async () => {
    fakeApi({
      "POST /api/documents": () => ({ status: 422, body: { detail: "the PDF is encrypted" } }),
    });
    await expect(uploadDocument(new File(["x"], "a.pdf"))).rejects.toEqual(
      new ApiError(422, "the PDF is encrypted"),
    );
  });

  it("reads FastAPI validation errors", async () => {
    fakeApi({
      "POST /api/ask": () => ({
        status: 422,
        body: { detail: [{ msg: "String should have at most 1000 characters", loc: [] }] },
      }),
    });
    await expect(ask("x", "extractive")).rejects.toThrow("at most 1000 characters");
  });

  it("falls back to the status code when the error has no explanation", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("<html>", { status: 502 })));
    await expect(listDocuments()).rejects.toThrow("The server answered 502.");
  });

  it("reports an unreachable server", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("Failed to fetch"))));
    await expect(listDocuments()).rejects.toEqual(new ApiError(0, "Could not reach the server."));
  });
});
