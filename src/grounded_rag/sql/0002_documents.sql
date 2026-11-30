-- One row per distinct document. content_sha256 identifies the extracted content, so
-- uploading the same document again (under any file name) finds the existing row.
CREATE TABLE documents (
    id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    filename       text        NOT NULL,
    media_type     text        NOT NULL
        CHECK (media_type IN ('application/pdf', 'application/docx', 'text/markdown')),
    title          text        NOT NULL,
    content_sha256 char(64)    NOT NULL UNIQUE,
    block_count    integer     NOT NULL CHECK (block_count > 0),
    created_at     timestamptz NOT NULL DEFAULT now()
);

-- The document's text in reading order. Chunks are built from these blocks.
CREATE TABLE document_blocks (
    document_id bigint  NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    position    integer NOT NULL CHECK (position >= 0),
    kind        text    NOT NULL CHECK (kind IN ('heading', 'paragraph', 'list_item', 'table')),
    level       integer NOT NULL DEFAULT 0 CHECK (level BETWEEN 0 AND 9),
    text        text    NOT NULL CHECK (text <> ''),
    page        integer CHECK (page > 0),
    PRIMARY KEY (document_id, position)
);
