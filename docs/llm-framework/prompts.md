# Extraction Prompts

LLM prompts for structured entity extraction from legal documents.

## Location

`app/services/extraction/prompts.py`

---

## Overview

The extraction prompts are designed to:
- Extract structured data from contracts and legal documents
- Output JSON format matching Pydantic schemas
- Support both individual and combined extraction

---

## EXTRACTION_PROMPTS Dictionary

```python
EXTRACTION_PROMPTS = {
    "contract_overview": CONTRACT_OVERVIEW_PROMPT,
    "parties": PARTY_EXTRACTION_PROMPT,
    "clauses": CLAUSE_EXTRACTION_PROMPT,
    "obligations": OBLIGATION_EXTRACTION_PROMPT,
    "dates": DATE_EXTRACTION_PROMPT,
    "risk_assessment": RISK_ASSESSMENT_PROMPT,
    "full_extraction": FULL_EXTRACTION_PROMPT,
    "clause_analysis": CLAUSE_ANALYSIS_PROMPT,
}
```

---

## Contract Overview

Extracts basic contract information.

### Template Variable
`{document_text}` - Full document text

### Output Schema

```json
{
    "title": "Full title of the agreement",
    "contract_type": "master_service_agreement | non_disclosure_agreement | ...",
    "contract_number": "Contract number if present",
    "effective_date": "YYYY-MM-DD or null",
    "execution_date": "YYYY-MM-DD or null",
    "expiration_date": "YYYY-MM-DD or null",
    "auto_renewal": true/false,
    "renewal_term_days": number or null,
    "notice_period_days": number or null,
    "governing_law": "State/jurisdiction",
    "jurisdiction": "Jurisdiction for disputes",
    "venue": "Venue for legal proceedings",
    "total_value": number or null,
    "currency": "USD/EUR/GBP/etc",
    "summary": "2-3 sentence summary"
}
```

---

## Party Extraction

Extracts all parties from the document.

### Template Variable
`{document_text}` - Full document text

### Output Schema

```json
{
    "parties": [
        {
            "name": "Full legal name",
            "role": "buyer | seller | licensor | licensee | ...",
            "entity_type": "individual | corporation | llc | ...",
            "aliases": ["Alternative names"],
            "address": "Address if mentioned"
        }
    ]
}
```

### Role Values

| Role | Description |
|------|-------------|
| `buyer` | Purchasing party |
| `seller` | Selling party |
| `licensor` | Granting license |
| `licensee` | Receiving license |
| `employer` | Hiring party |
| `employee` | Hired party |
| `landlord` | Property owner |
| `tenant` | Property renter |
| `lender` | Providing loan |
| `borrower` | Receiving loan |
| `service_provider` | Providing services |
| `client` | Receiving services |
| `disclosing_party` | Sharing confidential info |
| `receiving_party` | Receiving confidential info |
| `guarantor` | Guaranteeing obligations |
| `other` | Other roles |

---

## Clause Extraction

Extracts and categorizes significant clauses.

### Template Variable
`{document_text}` - Full document text

### Output Schema

```json
{
    "clauses": [
        {
            "category": "indemnification | limitation_of_liability | ...",
            "section_reference": "5.2(a)",
            "title": "Section title",
            "text": "Full clause text",
            "page_number": number or null,
            "risk_level": "low | medium | high | critical",
            "plain_english": "Plain English explanation"
        }
    ]
}
```

### CUAD Categories

Based on CUAD dataset (41+ categories):

| Category | Description |
|----------|-------------|
| `document_name` | Agreement title |
| `parties` | Party identification |
| `effective_date` | When contract starts |
| `expiration_date` | When contract ends |
| `governing_law` | Applicable law |
| `non_compete` | Competition restrictions |
| `exclusivity` | Exclusive rights |
| `anti_assignment` | Assignment restrictions |
| `change_of_control` | Control change provisions |
| `uncapped_liability` | Unlimited liability |
| `cap_on_liability` | Liability limits |
| `termination_for_convenience` | Easy termination |
| `ip_ownership` | IP rights |
| `license_grant` | License terms |
| `indemnification` | Indemnity provisions |
| `confidentiality` | NDA terms |
| `force_majeure` | Force majeure |
| `arbitration` | Dispute resolution |
| `payment_terms` | Payment provisions |

---

## Obligation Extraction

Extracts contractual obligations.

### Template Variables
- `{document_text}` - Full document text
- `{parties_json}` - Previously extracted parties

### Output Schema

```json
{
    "obligations": [
        {
            "obligation_type": "payment | delivery | performance | ...",
            "description": "What must be done",
            "obligor_name": "Who must perform",
            "obligee_name": "Who benefits",
            "due_date": "YYYY-MM-DD or null",
            "is_recurring": true/false,
            "recurrence_pattern": "monthly | quarterly | annually",
            "condition": "Trigger condition",
            "amount": number or null,
            "currency": "USD/EUR/etc"
        }
    ]
}
```

### Obligation Types

| Type | Description |
|------|-------------|
| `payment` | Financial obligation |
| `delivery` | Delivery of goods/services |
| `performance` | Performance of duties |
| `notice` | Notification requirement |
| `confidentiality` | Confidentiality duty |
| `non_compete` | Competition restriction |
| `indemnification` | Indemnity duty |
| `insurance` | Insurance requirement |
| `reporting` | Reporting duty |
| `compliance` | Compliance requirement |
| `renewal` | Renewal obligation |
| `termination` | Termination duty |

---

## Date Extraction

Extracts significant dates and deadlines.

### Template Variable
`{document_text}` - Full document text

### Output Schema

```json
{
    "dates": [
        {
            "date_value": "YYYY-MM-DD",
            "date_type": "effective_date | expiration_date | ...",
            "description": "What this date represents",
            "source_text": "Original text where found",
            "is_critical": true/false
        }
    ]
}
```

### Date Types

| Type | Description |
|------|-------------|
| `effective_date` | Contract start |
| `execution_date` | Signing date |
| `expiration_date` | Contract end |
| `termination_date` | Early termination |
| `renewal_date` | Renewal deadline |
| `notice_deadline` | Notice due date |
| `payment_due` | Payment deadline |
| `delivery_date` | Delivery due |
| `filing_deadline` | Filing due date |
| `review_date` | Review deadline |

---

## Risk Assessment

Assesses contract risks from a specified perspective.

### Template Variables
- `{document_text}` - Full document text
- `{clauses_json}` - Extracted clauses
- `{perspective}` - Whose perspective (e.g., "the reviewing party")

### Output Schema

```json
{
    "overall_risk_level": "low | medium | high | critical",
    "risk_score": 1-10,
    "summary": "2-3 sentence summary",
    "risk_factors": [
        {
            "category": "Financial | Liability | IP | Termination | Compliance",
            "description": "Risk description",
            "severity": "low | medium | high | critical",
            "mitigation": "Suggested mitigation",
            "related_clause": "Section reference"
        }
    ],
    "missing_protections": ["Standard protections not present"],
    "unusual_terms": ["Non-market-standard terms"],
    "recommendations": ["Specific recommendations"]
}
```

---

## Full Extraction

Combined extraction in a single prompt (for quick extraction).

### Template Variable
`{document_text}` - Full document text

### Output Schema

```json
{
    "contract": {
        "title": "...",
        "contract_type": "...",
        "effective_date": "...",
        "expiration_date": "...",
        "governing_law": "...",
        "total_value": null,
        "currency": null,
        "summary": "..."
    },
    "parties": [...],
    "key_clauses": [...],
    "obligations": [...],
    "key_dates": [...],
    "risk_assessment": {
        "overall_level": "...",
        "key_risks": [...],
        "recommendations": [...]
    }
}
```

---

## Clause Analysis

Detailed analysis of a specific clause.

### Template Variables
- `{clause_text}` - The clause to analyze
- `{contract_type}` - Type of contract
- `{parties}` - Parties involved
- `{governing_law}` - Governing jurisdiction

### Output Schema

```json
{
    "classification": {
        "category": "Primary CUAD category",
        "subcategories": ["Additional categories"],
        "is_standard": true/false
    },
    "plain_english": "Simple explanation",
    "obligations": [
        {
            "party": "Obligated party",
            "action": "What they must do",
            "timing": "When/conditions",
            "consequences": "If not performed"
        }
    ],
    "rights": [
        {
            "party": "Party with right",
            "right": "Description",
            "conditions": "Exercise conditions"
        }
    ],
    "risk_assessment": {
        "level": "low | medium | high | critical",
        "explanation": "Why this level",
        "factors": ["Risk factors"],
        "mitigation": "How to reduce"
    },
    "market_comparison": {
        "is_standard": true/false,
        "deviation": "How it differs",
        "negotiation_leverage": "Negotiation points"
    },
    "key_terms": [
        {
            "term": "Defined term",
            "definition": "Meaning"
        }
    ],
    "dependencies": ["References to other sections"]
}
```

---

## Usage Example

```python
from app.services.extraction.prompts import EXTRACTION_PROMPTS
from app.services.llm.gemini import GeminiClient

gemini = GeminiClient()

# Format prompt with document
prompt = EXTRACTION_PROMPTS["contract_overview"].format(
    document_text=document_text
)

# Get extraction
response = await gemini.analyze(document_text, prompt)

# Parse JSON response
data = json.loads(response)
```

---

## Related

- [Clients](./clients.md) - LLM clients for extraction
- [Ontology Models](../schema/ontology-models.md) - Database models
- [Entity Extractor](../linking/chunk-traceability.md) - Extraction workflow
