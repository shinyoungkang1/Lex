#!/bin/bash
# =============================================================================
# Lex Database Initialization Script
# =============================================================================
#
# Generates init.sql from template and optionally runs it.
#
# Usage:
#   ./init_db.sh              # Generate init.sql only
#   ./init_db.sh --run        # Generate and run init.sql
#
# Environment variables (from .env or shell):
#   EMBEDDING_DIMENSIONS  - Vector dimensions (default: 3072)
#   DB_HOST              - Database host (default: localhost)
#   DB_PORT              - Database port (default: 5432)
#   DB_NAME              - Database name (default: legal_system)
#   DB_USER              - Database user (default: postgres)
#   DB_PASSWORD          - Database password (default: postgres)
#
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Load .env if exists
if [ -f .env ]; then
    echo "Loading configuration from .env..."
    export $(grep -v '^#' .env | grep -v '^$' | xargs)
fi

# Set defaults
export EMBEDDING_DIMENSIONS=${EMBEDDING_DIMENSIONS:-3072}
export DB_HOST=${DB_HOST:-localhost}
export DB_PORT=${DB_PORT:-5432}
export DB_NAME=${DB_NAME:-legal_system}
export DB_USER=${DB_USER:-postgres}
export DB_PASSWORD=${DB_PASSWORD:-postgres}

echo "=============================================="
echo "Lex Database Initialization"
echo "=============================================="
echo "EMBEDDING_DIMENSIONS: ${EMBEDDING_DIMENSIONS}"
echo "Database: ${DB_USER}@${DB_HOST}:${DB_PORT}/${DB_NAME}"
echo "=============================================="

# Check if template exists
if [ ! -f init.sql.template ]; then
    echo "ERROR: init.sql.template not found!"
    exit 1
fi

# Check if envsubst is available
if ! command -v envsubst &> /dev/null; then
    echo "ERROR: envsubst command not found. Please install gettext package."
    echo "  Ubuntu/Debian: sudo apt install gettext"
    echo "  macOS: brew install gettext && brew link --force gettext"
    exit 1
fi

# Generate init.sql from template
echo "Generating init.sql from template..."
envsubst < init.sql.template > init.sql
echo "Generated init.sql with EMBEDDING_DIMENSIONS=${EMBEDDING_DIMENSIONS}"

# Run if --run flag is passed
if [ "$1" == "--run" ]; then
    echo ""
    echo "Running init.sql..."
    PGPASSWORD="${DB_PASSWORD}" psql -h "${DB_HOST}" -p "${DB_PORT}" -U "${DB_USER}" -d "${DB_NAME}" -f init.sql
    echo ""
    echo "Database initialization complete!"
else
    echo ""
    echo "To run the generated SQL:"
    echo "  PGPASSWORD=\$DB_PASSWORD psql -h ${DB_HOST} -p ${DB_PORT} -U ${DB_USER} -d ${DB_NAME} -f init.sql"
    echo ""
    echo "Or run this script with --run flag:"
    echo "  ./init_db.sh --run"
fi
