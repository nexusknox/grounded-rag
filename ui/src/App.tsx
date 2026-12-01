import { useCallback, useEffect, useState } from "react";

import { AskPanel } from "./AskPanel";
import { DocumentPanel } from "./DocumentPanel";
import { ApiError, listDocuments, type DocumentInfo } from "./api";

export function App() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setDocuments(await listDocuments());
      setLoadError(null);
    } catch (e) {
      setLoadError(e instanceof ApiError ? e.message : "Could not load documents.");
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  return (
    <div className="app">
      <header>
        <h1>grounded-rag</h1>
        <p>Answers only from your documents, with a source for every sentence.</p>
      </header>
      {loadError && (
        <p className="error" role="alert">
          {loadError}
        </p>
      )}
      <main>
        <DocumentPanel documents={documents} onChanged={refresh} />
        <AskPanel hasDocuments={documents.length > 0} />
      </main>
    </div>
  );
}
