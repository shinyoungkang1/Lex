-- Migration: Add citation graph and document structure tables
--
-- Phase 2: document_citations - Cross-document linking for legal citations
-- Phase 3: document_structure - Hierarchical navigation for legal documents
--
-- Run with: psql -d lex -f migrations/003_add_citation_and_structure.sql

-- ============================================================================
-- PHASE 2: DOCUMENT CITATIONS (Cross-Document Linking)
-- ============================================================================

CREATE TABLE IF NOT EXISTS document_citations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v7(),

    -- Source chunk containing the citation
    source_chunk_id UUID NOT NULL REFERENCES document_chunks(id) ON DELETE CASCADE,

    -- The citation text as it appears in the document
    citation_text TEXT NOT NULL,

    -- Citation type: internal, case_law, statute, regulation, contract_clause, definition
    citation_type VARCHAR(50),

    -- Target chunk (for resolved internal references)
    target_chunk_id UUID REFERENCES document_chunks(id) ON DELETE SET NULL,

    -- External reference metadata (for case law, statutes, etc.)
    -- Example: {"court": "Supreme Court", "reporter": "U.S.", "volume": 123, "page": 456, "year": 2020}
    external_reference JSONB,

    -- Extraction confidence score (0.0 to 1.0)
    confidence FLOAT,

    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for citation graph traversal
CREATE INDEX IF NOT EXISTS idx_document_citations_source ON document_citations(source_chunk_id);
CREATE INDEX IF NOT EXISTS idx_document_citations_target ON document_citations(target_chunk_id);
CREATE INDEX IF NOT EXISTS idx_document_citations_type ON document_citations(citation_type);

-- Trigger for updated_at
DROP TRIGGER IF EXISTS update_document_citations_updated_at ON document_citations;
CREATE TRIGGER update_document_citations_updated_at
    BEFORE UPDATE ON document_citations
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- ============================================================================
-- PHASE 3: DOCUMENT STRUCTURE (Hierarchical Navigation)
-- ============================================================================

CREATE TABLE IF NOT EXISTS document_structure (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v7(),

    -- Which document this structure belongs to
    file_id UUID NOT NULL REFERENCES case_files(id) ON DELETE CASCADE,

    -- Parent node (NULL for document root)
    parent_id UUID REFERENCES document_structure(id) ON DELETE CASCADE,

    -- Hierarchy level (0=document, 1=article, 2=section, 3=subsection, etc.)
    level INTEGER NOT NULL,

    -- Section label as it appears in the document
    -- Examples: "Article III", "Section 2.1", "(a)", "WHEREAS"
    label VARCHAR(100),

    -- Section title/heading
    -- Examples: "Representations and Warranties", "Definitions"
    title TEXT,

    -- Chunk range covered by this section
    start_chunk_id UUID REFERENCES document_chunks(id) ON DELETE SET NULL,
    end_chunk_id UUID REFERENCES document_chunks(id) ON DELETE SET NULL,

    -- Order within parent (for sibling ordering)
    sort_order INTEGER DEFAULT 0,

    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for hierarchical traversal
CREATE INDEX IF NOT EXISTS idx_document_structure_file ON document_structure(file_id);
CREATE INDEX IF NOT EXISTS idx_document_structure_parent ON document_structure(parent_id);
CREATE INDEX IF NOT EXISTS idx_document_structure_level ON document_structure(file_id, level);

-- Trigger for updated_at
DROP TRIGGER IF EXISTS update_document_structure_updated_at ON document_structure;
CREATE TRIGGER update_document_structure_updated_at
    BEFORE UPDATE ON document_structure
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- ============================================================================
-- Summary
-- ============================================================================
DO $$
BEGIN
    RAISE NOTICE 'Migration 003_add_citation_and_structure completed successfully';
    RAISE NOTICE 'New tables created:';
    RAISE NOTICE '  - document_citations (Phase 2: cross-document linking)';
    RAISE NOTICE '  - document_structure (Phase 3: hierarchical navigation)';
END $$;
