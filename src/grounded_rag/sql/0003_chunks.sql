-- Retrieval units. Each chunk sits inside one section of one document; heading_path
-- lists the headings above it, outermost first. block_start/block_end point back to
-- document_blocks so a citation can be traced to the original text.
CREATE TABLE chunks (
    document_id  bigint  NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    position     integer NOT NULL CHECK (position >= 0),
    text         text    NOT NULL CHECK (text <> ''),
    heading_path text[]  NOT NULL DEFAULT '{}',
    block_start  integer NOT NULL,
    block_end    integer NOT NULL,
    page_start   integer CHECK (page_start > 0),
    page_end     integer,
    PRIMARY KEY (document_id, position),
    CHECK (block_end >= block_start),
    CHECK ((page_start IS NULL) = (page_end IS NULL) AND page_end >= page_start),
    FOREIGN KEY (document_id, block_start) REFERENCES document_blocks (document_id, position),
    FOREIGN KEY (document_id, block_end) REFERENCES document_blocks (document_id, position)
);
