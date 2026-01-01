"""
Legal Agent Tool Definitions - Tools available to the agentic legal assistant.
"""

from typing import List, Dict, Any

# ═══════════════════════════════════════════════════════════════════════════════
# TOOL DEFINITIONS FOR CLAUDE TOOL-CALLING
# ═══════════════════════════════════════════════════════════════════════════════

LEGAL_AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "search_case_documents",
        "description": """Search through documents uploaded to a legal case/matter.
Use this to find specific clauses, terms, provisions, or any content within
the user's uploaded contracts, briefs, memos, or other legal documents.
Returns relevant text chunks and images with similarity scores.

When to use:
- User asks about specific content in their documents
- Looking for particular clauses (indemnification, termination, etc.)
- Finding references to parties, dates, or amounts
- Searching for specific language or terms""",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query describing what to find"
                },
                "filters": {
                    "type": "object",
                    "description": "Optional filters to narrow results",
                    "properties": {
                        "file_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Limit search to specific file IDs"
                        },
                        "content_types": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": ["text", "image", "table", "chart"]
                            },
                            "description": "Filter by content type"
                        },
                        "page_range": {
                            "type": "object",
                            "properties": {
                                "start": {"type": "integer"},
                                "end": {"type": "integer"}
                            },
                            "description": "Limit to specific page range"
                        }
                    }
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results to return (default: 10, max: 25)",
                    "default": 10
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "search_web_legal",
        "description": """Search external legal databases, case law, statutes, and regulations.
Use this for legal research beyond the user's uploaded documents.
Searches across jurisdictions with citation verification.

When to use:
- User needs case law or precedents
- Looking up statutes or regulations
- Researching legal standards or tests
- Finding secondary sources or commentary
- Verifying citations""",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Legal research query"
                },
                "jurisdiction": {
                    "type": "string",
                    "description": "Jurisdiction to focus on (e.g., 'US-Federal', 'US-CA', 'US-NY', 'UK')"
                },
                "source_types": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["case_law", "statute", "regulation", "secondary", "all"]
                    },
                    "description": "Types of legal sources to search",
                    "default": ["all"]
                },
                "date_filter": {
                    "type": "object",
                    "properties": {
                        "after": {"type": "string", "description": "ISO date string"},
                        "before": {"type": "string", "description": "ISO date string"}
                    },
                    "description": "Filter by date range"
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "analyze_clause",
        "description": """Perform deep analysis on a specific clause or contract provision.
Returns structured extraction including classification, obligations, rights,
risk assessment, and plain English explanation.

When to use:
- User wants to understand what a clause means
- Need to identify obligations or rights in a provision
- Assessing risk level of contract terms
- Comparing clause to market standard""",
        "input_schema": {
            "type": "object",
            "properties": {
                "clause_text": {
                    "type": "string",
                    "description": "The clause text to analyze"
                },
                "clause_context": {
                    "type": "object",
                    "properties": {
                        "contract_type": {"type": "string"},
                        "section_reference": {"type": "string"},
                        "parties": {
                            "type": "array",
                            "items": {"type": "string"}
                        },
                        "governing_law": {"type": "string"}
                    },
                    "description": "Context about the contract containing this clause"
                },
                "analysis_focus": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "classification",
                            "obligations",
                            "rights",
                            "risk_assessment",
                            "plain_english",
                            "market_comparison",
                            "all"
                        ]
                    },
                    "description": "What aspects to focus analysis on",
                    "default": ["all"]
                }
            },
            "required": ["clause_text"]
        }
    },
    {
        "name": "compare_documents",
        "description": """Compare two or more documents or clauses for differences, conflicts, or gaps.
Use this to identify discrepancies between contract versions, find conflicting
provisions, or analyze coverage gaps.

When to use:
- Comparing contract versions (redline analysis)
- Finding conflicts between clauses
- Identifying gaps in coverage
- Checking consistency across documents""",
        "input_schema": {
            "type": "object",
            "properties": {
                "items_to_compare": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {
                                "type": "string",
                                "enum": ["file_id", "text", "search_result"]
                            },
                            "value": {"type": "string"},
                            "label": {"type": "string"}
                        },
                        "required": ["type", "value"]
                    },
                    "description": "Items to compare (file IDs, raw text, or search result references)",
                    "minItems": 2
                },
                "comparison_type": {
                    "type": "string",
                    "enum": ["differences", "conflicts", "gaps", "all"],
                    "description": "Type of comparison to perform",
                    "default": "all"
                },
                "focus_areas": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Specific areas to focus comparison on (e.g., 'indemnification', 'payment terms')"
                }
            },
            "required": ["items_to_compare"]
        }
    },
    {
        "name": "extract_key_terms",
        "description": """Extract key terms, dates, amounts, and parties from documents.
Returns structured data about important elements in legal documents.

When to use:
- User asks about parties in a contract
- Finding key dates or deadlines
- Extracting monetary amounts
- Identifying defined terms""",
        "input_schema": {
            "type": "object",
            "properties": {
                "extraction_types": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "parties",
                            "dates",
                            "amounts",
                            "defined_terms",
                            "obligations",
                            "all"
                        ]
                    },
                    "description": "Types of information to extract",
                    "default": ["all"]
                },
                "source": {
                    "type": "object",
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": ["file_id", "text", "all_case_files"]
                        },
                        "value": {"type": "string"}
                    },
                    "description": "Source to extract from"
                }
            },
            "required": ["extraction_types"]
        }
    },
    {
        "name": "generate_document",
        "description": """Generate a legal document based on context and requirements.
Can create memos, briefs, letters, contract clauses, or summaries.
Uses knowledge from the case documents and legal research.

When to use:
- User asks to draft or create a document
- Need to generate a legal memo or brief
- Creating a summary of findings
- Drafting contract language""",
        "input_schema": {
            "type": "object",
            "properties": {
                "document_type": {
                    "type": "string",
                    "enum": [
                        "memo",
                        "brief",
                        "letter",
                        "contract_clause",
                        "summary",
                        "checklist",
                        "timeline"
                    ],
                    "description": "Type of document to generate"
                },
                "requirements": {
                    "type": "string",
                    "description": "Detailed requirements for the document"
                },
                "context_sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "File IDs or search queries to use as context"
                },
                "format_preferences": {
                    "type": "object",
                    "properties": {
                        "length": {
                            "type": "string",
                            "enum": ["brief", "standard", "comprehensive"]
                        },
                        "tone": {
                            "type": "string",
                            "enum": ["formal", "conversational", "technical"]
                        },
                        "include_citations": {"type": "boolean"}
                    }
                }
            },
            "required": ["document_type", "requirements"]
        }
    },
    {
        "name": "get_case_summary",
        "description": """Get a summary of the current case/matter including all uploaded documents,
key parties, important dates, and main issues.

When to use:
- User is starting a new conversation about a case
- Need to understand the overall context
- Providing an overview of the matter""",
        "input_schema": {
            "type": "object",
            "properties": {
                "include_sections": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "documents",
                            "parties",
                            "dates",
                            "issues",
                            "all"
                        ]
                    },
                    "description": "What sections to include in summary",
                    "default": ["all"]
                },
                "detail_level": {
                    "type": "string",
                    "enum": ["brief", "standard", "detailed"],
                    "description": "Level of detail for the summary",
                    "default": "standard"
                }
            },
            "required": []
        }
    },
    {
        "name": "check_deadlines",
        "description": """Check for important deadlines, dates, and time-sensitive provisions
in the case documents. Can calculate days until deadlines.

When to use:
- User asks about upcoming deadlines
- Need to identify time-sensitive obligations
- Creating a timeline of important dates""",
        "input_schema": {
            "type": "object",
            "properties": {
                "reference_date": {
                    "type": "string",
                    "description": "Reference date for calculations (ISO format, defaults to today)"
                },
                "deadline_types": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "notice_periods",
                            "payment_dates",
                            "renewal_dates",
                            "termination_dates",
                            "filing_deadlines",
                            "all"
                        ]
                    },
                    "description": "Types of deadlines to look for",
                    "default": ["all"]
                },
                "look_ahead_days": {
                    "type": "integer",
                    "description": "How many days ahead to look for deadlines",
                    "default": 90
                }
            },
            "required": []
        }
    },
    {
        "name": "get_entity_relationships",
        "description": """Query the knowledge graph to find relationships between legal entities.
Uses graph traversal to find connections between parties, contracts, clauses, and obligations.

When to use:
- Finding all contracts involving a specific party
- Understanding relationships between parties
- Finding clauses that create obligations for a party
- Discovering related contracts or similar provisions""",
        "input_schema": {
            "type": "object",
            "properties": {
                "query_type": {
                    "type": "string",
                    "enum": [
                        "party_contracts",
                        "party_obligations",
                        "related_parties",
                        "contract_graph",
                        "similar_contracts",
                        "clause_usage",
                        "citation_references"
                    ],
                    "description": "Type of relationship query to perform"
                },
                "entity_name": {
                    "type": "string",
                    "description": "Name of the entity to query (party name, contract ID, clause type, citation)"
                },
                "entity_type": {
                    "type": "string",
                    "enum": ["party", "contract", "clause", "citation"],
                    "description": "Type of entity being queried"
                },
                "max_depth": {
                    "type": "integer",
                    "description": "Maximum traversal depth for relationship queries",
                    "default": 2
                }
            },
            "required": ["query_type", "entity_name"]
        }
    },
    {
        "name": "analyze_contract_structure",
        "description": """Get structured analysis of a contract including extracted entities,
clause classifications, obligations, and risk assessments from the ontology.

When to use:
- User asks about contract structure or components
- Need to understand all parties and their roles
- Looking for specific clause types across the contract
- Assessing overall contract risk""",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "ID of the file/contract to analyze"
                },
                "include_sections": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "parties",
                            "clauses",
                            "obligations",
                            "dates",
                            "risk_assessment",
                            "legal_references",
                            "all"
                        ]
                    },
                    "description": "What sections to include in the analysis",
                    "default": ["all"]
                },
                "clause_filter": {
                    "type": "string",
                    "description": "Filter to specific clause category (e.g., 'indemnification', 'termination')"
                }
            },
            "required": ["file_id"]
        }
    },
    {
        "name": "find_high_risk_clauses",
        "description": """Find and analyze high-risk clauses across case documents.
Uses the ontology to identify clauses with elevated risk levels and explains why.

When to use:
- User asks about risky provisions
- Reviewing contract for potential issues
- Comparing risk across multiple contracts""",
        "input_schema": {
            "type": "object",
            "properties": {
                "risk_level": {
                    "type": "string",
                    "enum": ["critical", "high", "medium", "all"],
                    "description": "Minimum risk level to include",
                    "default": "high"
                },
                "clause_categories": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Filter to specific clause categories (e.g., ['indemnification', 'liability'])"
                },
                "include_recommendations": {
                    "type": "boolean",
                    "description": "Whether to include mitigation recommendations",
                    "default": True
                }
            },
            "required": []
        }
    },
    {
        "name": "extract_entities_now",
        "description": """Run entity extraction on a document that hasn't been processed yet.
Extracts parties, clauses, obligations, dates, and amounts using LLM analysis.

When to use:
- Document was just uploaded and needs processing
- User asks to re-analyze a document
- Need fresh extraction with updated prompts""",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "ID of the file to extract entities from"
                },
                "extraction_mode": {
                    "type": "string",
                    "enum": ["full", "quick"],
                    "description": "Full extraction (more thorough) or quick extraction (faster)",
                    "default": "full"
                }
            },
            "required": ["file_id"]
        }
    },
    {
        "name": "search_with_graph",
        "description": """Enhanced search that combines vector similarity with knowledge graph traversal.
First finds relevant chunks, then expands results using entity relationships.

When to use:
- Standard search isn't finding related information
- Need to understand context around search results
- Looking for connections between documents or entities""",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query"
                },
                "retrieval_mode": {
                    "type": "string",
                    "enum": ["vector_only", "graph_only", "hybrid", "graph_enhanced"],
                    "description": "How to combine vector and graph search",
                    "default": "hybrid"
                },
                "expand_entities": {
                    "type": "boolean",
                    "description": "Whether to expand results with related entities",
                    "default": True
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results to return",
                    "default": 10
                }
            },
            "required": ["query"]
        }
    }
]


# ═══════════════════════════════════════════════════════════════════════════════
# TOOL METADATA FOR UI/LOGGING
# ═══════════════════════════════════════════════════════════════════════════════

TOOL_METADATA = {
    "search_case_documents": {
        "icon": "search",
        "color": "blue",
        "category": "retrieval",
        "typical_time_ms": 500
    },
    "search_web_legal": {
        "icon": "globe",
        "color": "green",
        "category": "research",
        "typical_time_ms": 3000
    },
    "analyze_clause": {
        "icon": "microscope",
        "color": "purple",
        "category": "analysis",
        "typical_time_ms": 2000
    },
    "compare_documents": {
        "icon": "git-compare",
        "color": "orange",
        "category": "analysis",
        "typical_time_ms": 3000
    },
    "extract_key_terms": {
        "icon": "list",
        "color": "teal",
        "category": "extraction",
        "typical_time_ms": 1500
    },
    "generate_document": {
        "icon": "file-text",
        "color": "indigo",
        "category": "generation",
        "typical_time_ms": 5000
    },
    "get_case_summary": {
        "icon": "briefcase",
        "color": "gray",
        "category": "retrieval",
        "typical_time_ms": 1000
    },
    "check_deadlines": {
        "icon": "calendar",
        "color": "red",
        "category": "extraction",
        "typical_time_ms": 1000
    },
    "get_entity_relationships": {
        "icon": "git-branch",
        "color": "cyan",
        "category": "graph",
        "typical_time_ms": 800
    },
    "analyze_contract_structure": {
        "icon": "layers",
        "color": "violet",
        "category": "analysis",
        "typical_time_ms": 1500
    },
    "find_high_risk_clauses": {
        "icon": "alert-triangle",
        "color": "red",
        "category": "analysis",
        "typical_time_ms": 1200
    },
    "extract_entities_now": {
        "icon": "cpu",
        "color": "amber",
        "category": "extraction",
        "typical_time_ms": 8000
    },
    "search_with_graph": {
        "icon": "share-2",
        "color": "emerald",
        "category": "retrieval",
        "typical_time_ms": 1000
    }
}
