-- Migration: Add legal metadata columns for improved retrieval
--
-- This migration adds:
-- 1. start_char/end_char to document_chunks for character-level matching
-- 2. document_type, jurisdiction, practice_area to case_files for filtered retrieval
--
-- Run with: psql -d lex -f migrations/002_add_legal_metadata.sql

-- ============================================================================
-- DOCUMENT_CHUNKS: Character position tracking
-- ============================================================================

-- Add start_char and end_char columns if they don't exist
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name = 'document_chunks' AND column_name = 'start_char') THEN
        ALTER TABLE document_chunks ADD COLUMN start_char INTEGER;
    END IF;

    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name = 'document_chunks' AND column_name = 'end_char') THEN
        ALTER TABLE document_chunks ADD COLUMN end_char INTEGER;
    END IF;
END $$;

-- Create composite index for character range queries
CREATE INDEX IF NOT EXISTS idx_document_chunks_char_range
ON document_chunks(file_id, start_char, end_char);

-- Migrate existing data from chunk_metadata JSON to columns
UPDATE document_chunks
SET
    start_char = (chunk_metadata->>'start_char')::INTEGER,
    end_char = (chunk_metadata->>'end_char')::INTEGER
WHERE start_char IS NULL
  AND chunk_metadata->>'start_char' IS NOT NULL;

-- ============================================================================
-- CASE_FILES: Legal classification fields
-- ============================================================================

-- Add document_type column
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name = 'case_files' AND column_name = 'document_type') THEN
        ALTER TABLE case_files ADD COLUMN document_type VARCHAR(50);
        COMMENT ON COLUMN case_files.document_type IS 'Legal document type: contract, motion, brief, order, statute, regulation, memo, letter, etc.';
    END IF;
END $$;

-- Add jurisdiction column
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name = 'case_files' AND column_name = 'jurisdiction') THEN
        ALTER TABLE case_files ADD COLUMN jurisdiction VARCHAR(100);
        COMMENT ON COLUMN case_files.jurisdiction IS 'Jurisdiction code: US-Federal, US-CA, US-NY, UK, EU, etc.';
    END IF;
END $$;

-- Add practice_area column
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name = 'case_files' AND column_name = 'practice_area') THEN
        ALTER TABLE case_files ADD COLUMN practice_area VARCHAR(100);
        COMMENT ON COLUMN case_files.practice_area IS 'Practice area: corporate, litigation, IP, employment, real_estate, tax, etc.';
    END IF;
END $$;

-- Create indexes for filtered retrieval
CREATE INDEX IF NOT EXISTS idx_case_files_document_type ON case_files(document_type);
CREATE INDEX IF NOT EXISTS idx_case_files_jurisdiction ON case_files(jurisdiction);
CREATE INDEX IF NOT EXISTS idx_case_files_practice_area ON case_files(practice_area);

-- ============================================================================
-- Summary
-- ============================================================================
DO $$
BEGIN
    RAISE NOTICE 'Migration 002_add_legal_metadata completed successfully';
    RAISE NOTICE 'New columns added:';
    RAISE NOTICE '  - document_chunks.start_char (INTEGER)';
    RAISE NOTICE '  - document_chunks.end_char (INTEGER)';
    RAISE NOTICE '  - case_files.document_type (VARCHAR(50))';
    RAISE NOTICE '  - case_files.jurisdiction (VARCHAR(100))';
    RAISE NOTICE '  - case_files.practice_area (VARCHAR(100))';
END $$;
