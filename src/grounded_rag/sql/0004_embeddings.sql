-- Embedding models in use, with their vector size. Every embedding row names its model
-- and repeats the size, so a foreign key plus a CHECK guarantee that all vectors of one
-- model have that model's size (pgvector needs that to compare or index them).
CREATE TABLE embedding_models (
    model      text    PRIMARY KEY CHECK (model <> ''),
    dimensions integer NOT NULL CHECK (dimensions BETWEEN 1 AND 16000),
    UNIQUE (model, dimensions)
);

-- One vector per chunk per model. The column has no fixed size so that switching models
-- needs no migration; an index for one model is built on a cast to its size (feature 5).
CREATE TABLE chunk_embeddings (
    document_id bigint  NOT NULL,
    position    integer NOT NULL,
    model       text    NOT NULL,
    dimensions  integer NOT NULL,
    embedding   vector  NOT NULL CHECK (vector_dims(embedding) = dimensions),
    PRIMARY KEY (model, document_id, position),
    FOREIGN KEY (document_id, position) REFERENCES chunks (document_id, position)
        ON DELETE CASCADE,
    FOREIGN KEY (model, dimensions) REFERENCES embedding_models (model, dimensions)
);
