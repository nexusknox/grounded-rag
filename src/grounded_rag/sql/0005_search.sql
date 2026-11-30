-- Keyword search. heading_text is the heading path as plain text, so the tsvector can be
-- a generated column (array_to_string is not immutable, so it cannot be used there).
-- Headings get weight A and body text weight B: a match in a heading ranks higher.
ALTER TABLE chunks ADD COLUMN heading_text text NOT NULL DEFAULT '';
UPDATE chunks SET heading_text = array_to_string(heading_path, ' > ');

ALTER TABLE chunks ADD COLUMN search tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('english', heading_text), 'A')
    || setweight(to_tsvector('english', text), 'B')
) STORED;

CREATE INDEX chunks_search ON chunks USING gin (search);

-- Vector indexes are per model (each has its own vector size), so they are created by
-- the application for the model in use: see retrieve.ensure_vector_index.
