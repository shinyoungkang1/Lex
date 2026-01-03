-- Lex Database Initialization
-- Creates all required tables and extensions
-- IMPORTANT: This file must stay in sync with app/models/database.py

-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "vector";

-- UUIDv7 generator function (time-ordered UUID)
-- UUIDv7 provides better indexing performance and natural time ordering
CREATE OR REPLACE FUNCTION uuid_generate_v7()
RETURNS uuid AS $$
DECLARE
    unix_ts_ms BIGINT;
    uuid_bytes BYTEA;
BEGIN
    -- Get current unix timestamp in milliseconds
    unix_ts_ms := (EXTRACT(EPOCH FROM clock_timestamp()) * 1000)::BIGINT;

    -- Build UUID bytes:
    -- Bytes 0-5: 48-bit timestamp (big endian)
    -- Byte 6: version (7) + 4 bits of random
    -- Byte 7: variant (10xx) + 6 bits of random
    -- Bytes 8-15: 64 bits of random
    uuid_bytes := set_byte(
        set_byte(
            set_byte(
                set_byte(
                    set_byte(
                        set_byte(
                            gen_random_bytes(16),
                            0, (unix_ts_ms >> 40)::INT
                        ),
                        1, (unix_ts_ms >> 32)::INT & 255
                    ),
                    2, (unix_ts_ms >> 24)::INT & 255
                ),
                3, (unix_ts_ms >> 16)::INT & 255
            ),
            4, (unix_ts_ms >> 8)::INT & 255
        ),
        5, unix_ts_ms::INT & 255
    );

    -- Set version (7) in byte 6 (top 4 bits)
    uuid_bytes := set_byte(uuid_bytes, 6, (get_byte(uuid_bytes, 6) & 15) | 112);

    -- Set variant (10xx) in byte 8 (top 2 bits)
    uuid_bytes := set_byte(uuid_bytes, 8, (get_byte(uuid_bytes, 8) & 63) | 128);

    RETURN encode(uuid_bytes, 'hex')::uuid;
END;
$$ LANGUAGE plpgsql VOLATILE;

-- Users table
CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v7(),
    email VARCHAR(255) UNIQUE NOT NULL,
    name VARCHAR(255) NOT NULL,
    hashed_password VARCHAR(255),
    is_active BOOLEAN DEFAULT TRUE,
    is_verified BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Cases table
CREATE TABLE IF NOT EXISTS cases (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v7(),
    owner_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title VARCHAR(500) NOT NULL,
    case_number VARCHAR(100),
    court VARCHAR(255),
    judge VARCHAR(255),
    client VARCHAR(255),
    matter_type VARCHAR(100),
    status VARCHAR(50) DEFAULT 'active',
    parties JSONB,
    key_dates JSONB,
    tags TEXT[],
    notes TEXT,
    last_indexed_at TIMESTAMP WITH TIME ZONE,
    chunk_count INTEGER DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Case files table
CREATE TABLE IF NOT EXISTS case_files (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v7(),
    case_id UUID NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    filename VARCHAR(500) NOT NULL,
    filepath VARCHAR(1000) NOT NULL,
    category VARCHAR(50) DEFAULT 'uploads',
    subcategory VARCHAR(100),
    file_type VARCHAR(50),
    file_size INTEGER,
    mime_type VARCHAR(100),
    source_url TEXT,
    access_date TIMESTAMP WITH TIME ZONE,
    verification_status VARCHAR(50),
    verification_source TEXT,
    citation TEXT,
    -- Legal classification (for filtered retrieval)
    document_type VARCHAR(50),      -- contract, motion, brief, order, statute, regulation
    jurisdiction VARCHAR(100),       -- US-Federal, US-CA, UK, etc.
    practice_area VARCHAR(100),      -- corporate, litigation, IP, employment, etc.
    -- Indexing status
    is_indexed BOOLEAN DEFAULT FALSE,
    indexed_at TIMESTAMP WITH TIME ZONE,
    chunk_count INTEGER DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Document chunks table (for RAG)
CREATE TABLE IF NOT EXISTS document_chunks (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v7(),
    file_id UUID NOT NULL REFERENCES case_files(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    page_number INTEGER,
    -- Character position tracking (for benchmark matching and citation resolution)
    start_char INTEGER,
    end_char INTEGER,
    -- Multimodal content
    content_type VARCHAR(20) DEFAULT 'text',
    image_data BYTEA,
    image_format VARCHAR(10),
    image_width INTEGER,
    image_height INTEGER,
    caption TEXT,
    description TEXT,
    surrounding_text TEXT,
    embedding vector(3072),
    embedding_model VARCHAR(50),
    section VARCHAR(255),
    chunk_metadata JSONB DEFAULT '{}',
    -- Full-text search vector (auto-generated from content)
    content_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Document citations table (Phase 2: cross-document linking)
CREATE TABLE IF NOT EXISTS document_citations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v7(),
    source_chunk_id UUID NOT NULL REFERENCES document_chunks(id) ON DELETE CASCADE,
    citation_text TEXT NOT NULL,
    citation_type VARCHAR(50),  -- internal, case_law, statute, regulation, contract_clause, definition
    target_chunk_id UUID REFERENCES document_chunks(id) ON DELETE SET NULL,
    external_reference JSONB,   -- {court, reporter, volume, page, year} for case law
    confidence FLOAT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Document structure table (Phase 3: hierarchical navigation)
CREATE TABLE IF NOT EXISTS document_structure (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v7(),
    file_id UUID NOT NULL REFERENCES case_files(id) ON DELETE CASCADE,
    parent_id UUID REFERENCES document_structure(id) ON DELETE CASCADE,
    level INTEGER NOT NULL,     -- 0=document, 1=article, 2=section, 3=subsection
    label VARCHAR(100),         -- "Article III", "Section 2.1", "(a)"
    title TEXT,                 -- "Representations and Warranties"
    start_chunk_id UUID REFERENCES document_chunks(id) ON DELETE SET NULL,
    end_chunk_id UUID REFERENCES document_chunks(id) ON DELETE SET NULL,
    sort_order INTEGER DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Chat sessions table
CREATE TABLE IF NOT EXISTS chat_sessions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v7(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    case_id UUID REFERENCES cases(id) ON DELETE SET NULL,
    title VARCHAR(500),
    summary TEXT,
    is_pinned BOOLEAN DEFAULT FALSE,
    is_archived BOOLEAN DEFAULT FALSE,
    last_message_at TIMESTAMP WITH TIME ZONE,
    message_count INTEGER DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Chat messages table
CREATE TABLE IF NOT EXISTS chat_messages (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v7(),
    session_id UUID NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role VARCHAR(20) NOT NULL,
    content TEXT NOT NULL,
    file_references JSONB,
    web_sources JSONB,
    citations JSONB,
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Generated documents table
CREATE TABLE IF NOT EXISTS generated_documents (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v7(),
    case_id UUID NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    session_id UUID REFERENCES chat_sessions(id) ON DELETE SET NULL,
    message_id UUID REFERENCES chat_messages(id) ON DELETE SET NULL,
    document_type VARCHAR(100) NOT NULL,
    title VARCHAR(500) NOT NULL,
    filepath VARCHAR(1000) NOT NULL,
    file_format VARCHAR(20) NOT NULL,
    file_size INTEGER,
    version INTEGER DEFAULT 1,
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes for better query performance
CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);
CREATE INDEX IF NOT EXISTS idx_users_created_at ON users(created_at);

CREATE INDEX IF NOT EXISTS idx_cases_owner_id ON cases(owner_id);
CREATE INDEX IF NOT EXISTS idx_cases_status ON cases(status);
CREATE INDEX IF NOT EXISTS idx_cases_created_at ON cases(created_at);

CREATE INDEX IF NOT EXISTS idx_case_files_case_id ON case_files(case_id);
CREATE INDEX IF NOT EXISTS idx_case_files_is_indexed ON case_files(is_indexed);
CREATE INDEX IF NOT EXISTS idx_case_files_category ON case_files(category);
CREATE INDEX IF NOT EXISTS idx_case_files_document_type ON case_files(document_type);
CREATE INDEX IF NOT EXISTS idx_case_files_jurisdiction ON case_files(jurisdiction);
CREATE INDEX IF NOT EXISTS idx_case_files_practice_area ON case_files(practice_area);

CREATE INDEX IF NOT EXISTS idx_document_chunks_file_id ON document_chunks(file_id);
CREATE INDEX IF NOT EXISTS idx_document_chunks_content_type ON document_chunks(content_type);
CREATE INDEX IF NOT EXISTS idx_document_chunks_char_range ON document_chunks(file_id, start_char, end_char);

CREATE INDEX IF NOT EXISTS idx_document_citations_source ON document_citations(source_chunk_id);
CREATE INDEX IF NOT EXISTS idx_document_citations_target ON document_citations(target_chunk_id);
CREATE INDEX IF NOT EXISTS idx_document_citations_type ON document_citations(citation_type);

CREATE INDEX IF NOT EXISTS idx_document_structure_file ON document_structure(file_id);
CREATE INDEX IF NOT EXISTS idx_document_structure_parent ON document_structure(parent_id);
CREATE INDEX IF NOT EXISTS idx_document_structure_level ON document_structure(file_id, level);

CREATE INDEX IF NOT EXISTS idx_chat_sessions_user_id ON chat_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_chat_sessions_case_id ON chat_sessions(case_id);
CREATE INDEX IF NOT EXISTS idx_chat_sessions_last_message ON chat_sessions(last_message_at DESC);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session_id ON chat_messages(session_id);
CREATE INDEX IF NOT EXISTS idx_chat_messages_created_at ON chat_messages(created_at);

CREATE INDEX IF NOT EXISTS idx_generated_documents_case_id ON generated_documents(case_id);
CREATE INDEX IF NOT EXISTS idx_generated_documents_session_id ON generated_documents(session_id);

-- Create vector similarity search index (using HNSW with halfvec cast for 3072 dims)
-- halfvec supports up to 4000 dimensions for indexing
CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding ON document_chunks
USING hnsw ((embedding::halfvec(3072)) halfvec_cosine_ops) WITH (m = 16, ef_construction = 64);

-- Create GIN index for full-text search (BM25-style keyword search)
CREATE INDEX IF NOT EXISTS idx_document_chunks_tsv ON document_chunks
USING gin(content_tsv);

-- Function to update updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Create triggers for updated_at
DROP TRIGGER IF EXISTS update_users_updated_at ON users;
CREATE TRIGGER update_users_updated_at
    BEFORE UPDATE ON users
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

DROP TRIGGER IF EXISTS update_cases_updated_at ON cases;
CREATE TRIGGER update_cases_updated_at
    BEFORE UPDATE ON cases
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

DROP TRIGGER IF EXISTS update_case_files_updated_at ON case_files;
CREATE TRIGGER update_case_files_updated_at
    BEFORE UPDATE ON case_files
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

DROP TRIGGER IF EXISTS update_chat_sessions_updated_at ON chat_sessions;
CREATE TRIGGER update_chat_sessions_updated_at
    BEFORE UPDATE ON chat_sessions
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

DROP TRIGGER IF EXISTS update_document_chunks_updated_at ON document_chunks;
CREATE TRIGGER update_document_chunks_updated_at
    BEFORE UPDATE ON document_chunks
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

DROP TRIGGER IF EXISTS update_document_citations_updated_at ON document_citations;
CREATE TRIGGER update_document_citations_updated_at
    BEFORE UPDATE ON document_citations
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

DROP TRIGGER IF EXISTS update_document_structure_updated_at ON document_structure;
CREATE TRIGGER update_document_structure_updated_at
    BEFORE UPDATE ON document_structure
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

DROP TRIGGER IF EXISTS update_generated_documents_updated_at ON generated_documents;
CREATE TRIGGER update_generated_documents_updated_at
    BEFORE UPDATE ON generated_documents
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();
