"""
Extraction Prompts - LLM prompts for entity extraction from legal documents.

These prompts are designed to extract structured data from contracts and legal documents.
Output is expected in JSON format that matches our Pydantic schemas.
"""

# ═══════════════════════════════════════════════════════════════════════════════
# CONTRACT OVERVIEW EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

CONTRACT_OVERVIEW_PROMPT = """Analyze this legal document and extract the contract overview information.

DOCUMENT:
{document_text}

Extract the following information in JSON format:

{{
    "title": "Full title of the agreement",
    "contract_type": "One of: master_service_agreement, statement_of_work, non_disclosure_agreement, employment_agreement, license_agreement, purchase_agreement, lease_agreement, partnership_agreement, merger_agreement, settlement_agreement, loan_agreement, consulting_agreement, distribution_agreement, franchise_agreement, joint_venture_agreement, other",
    "contract_number": "Contract/agreement number if present",
    "effective_date": "YYYY-MM-DD format or null",
    "execution_date": "YYYY-MM-DD format or null",
    "expiration_date": "YYYY-MM-DD format or null",
    "auto_renewal": true/false,
    "renewal_term_days": number or null,
    "notice_period_days": number or null,
    "governing_law": "State/jurisdiction governing the contract",
    "jurisdiction": "Jurisdiction for disputes",
    "venue": "Venue for legal proceedings",
    "total_value": number or null,
    "currency": "USD/EUR/GBP/etc or null",
    "summary": "2-3 sentence summary of the contract's purpose and key terms"
}}

Return ONLY valid JSON, no additional text."""


# ═══════════════════════════════════════════════════════════════════════════════
# PARTY EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

PARTY_EXTRACTION_PROMPT = """Extract all parties from this legal document.

DOCUMENT:
{document_text}

For each party, extract:

{{
    "parties": [
        {{
            "name": "Full legal name of the party",
            "role": "One of: buyer, seller, licensor, licensee, employer, employee, landlord, tenant, lender, borrower, service_provider, client, franchisor, franchisee, disclosing_party, receiving_party, guarantor, indemnitor, indemnitee, other",
            "entity_type": "One of: individual, corporation, llc, partnership, sole_proprietorship, trust, government, non_profit, other",
            "aliases": ["List of alternative names, abbreviations, or defined term references"],
            "address": "Address if mentioned"
        }}
    ]
}}

Include all parties mentioned in the agreement, including guarantors, signatories, and referenced third parties.
Return ONLY valid JSON."""


# ═══════════════════════════════════════════════════════════════════════════════
# CLAUSE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

CLAUSE_EXTRACTION_PROMPT = """Extract and categorize all significant clauses from this legal document.

DOCUMENT:
{document_text}

For each significant clause, extract:

{{
    "clauses": [
        {{
            "category": "One of: document_name, parties, agreement_date, effective_date, expiration_date, renewal_term, notice_period_to_terminate, governing_law, most_favored_nation, non_compete, exclusivity, no_solicitation, competitive_restriction, anti_assignment, change_of_control, audit_rights, uncapped_liability, cap_on_liability, liquidated_damages, termination_for_convenience, rofr_rofo_rofn, insurance, price_restrictions, minimum_commitment, volume_restriction, ip_ownership, license_grant, non_transferable_license, affiliate_license, unlimited_license, joint_ip_ownership, warranty_duration, post_termination_services, indemnification, limitation_of_liability, confidentiality, data_protection, force_majeure, dispute_resolution, arbitration, severability, entire_agreement, amendment, waiver, notices, payment_terms, representations_warranties, covenants, definitions, recitals, other",
            "section_reference": "Section number (e.g., '5.2(a)')",
            "title": "Section title if present",
            "text": "Full text of the clause",
            "page_number": number or null,
            "risk_level": "One of: low, medium, high, critical",
            "plain_english": "Plain English explanation of what this clause means"
        }}
    ]
}}

Focus on clauses with legal significance. Skip boilerplate headers and signature blocks.
Return ONLY valid JSON."""


# ═══════════════════════════════════════════════════════════════════════════════
# OBLIGATION EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

OBLIGATION_EXTRACTION_PROMPT = """Extract all contractual obligations from this legal document.

DOCUMENT:
{document_text}

PARTIES IDENTIFIED:
{parties_json}

For each obligation, extract:

{{
    "obligations": [
        {{
            "obligation_type": "One of: payment, delivery, performance, notice, confidentiality, non_compete, indemnification, insurance, reporting, compliance, renewal, termination, other",
            "description": "Clear description of what must be done",
            "obligor_name": "Name of party who must perform (from parties list)",
            "obligee_name": "Name of party who benefits (from parties list)",
            "due_date": "YYYY-MM-DD format or null",
            "is_recurring": true/false,
            "recurrence_pattern": "e.g., 'monthly', 'quarterly', 'annually' or null",
            "condition": "Condition that triggers the obligation, if any",
            "amount": number or null,
            "currency": "USD/EUR/GBP/etc or null"
        }}
    ]
}}

Include both explicit obligations and implied duties from the contract terms.
Return ONLY valid JSON."""


# ═══════════════════════════════════════════════════════════════════════════════
# DATE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

DATE_EXTRACTION_PROMPT = """Extract all significant dates and deadlines from this legal document.

DOCUMENT:
{document_text}

For each date, extract:

{{
    "dates": [
        {{
            "date_value": "YYYY-MM-DD format",
            "date_type": "One of: effective_date, execution_date, expiration_date, termination_date, renewal_date, notice_deadline, payment_due, delivery_date, filing_deadline, review_date, other",
            "description": "What this date represents",
            "source_text": "The exact text where this date was found",
            "is_critical": true/false (is this a critical deadline?)
        }}
    ]
}}

Include both explicit dates and calculated dates (e.g., "30 days after effective date").
For calculated dates, provide the formula in the description.
Return ONLY valid JSON."""


# ═══════════════════════════════════════════════════════════════════════════════
# RISK ASSESSMENT
# ═══════════════════════════════════════════════════════════════════════════════

RISK_ASSESSMENT_PROMPT = """Perform a risk assessment of this legal document from the perspective of {perspective}.

DOCUMENT:
{document_text}

EXTRACTED CLAUSES:
{clauses_json}

Provide a risk assessment:

{{
    "overall_risk_level": "One of: low, medium, high, critical",
    "risk_score": 1-10,
    "summary": "2-3 sentence summary of key risks",
    "risk_factors": [
        {{
            "category": "Category of risk (e.g., 'Financial', 'Liability', 'IP', 'Termination', 'Compliance')",
            "description": "Description of the risk",
            "severity": "One of: low, medium, high, critical",
            "mitigation": "Suggested mitigation or negotiation point",
            "related_clause": "Section reference of relevant clause"
        }}
    ],
    "missing_protections": [
        "List of standard protections that are missing from this contract"
    ],
    "unusual_terms": [
        "List of terms that deviate significantly from market standard"
    ],
    "recommendations": [
        "List of specific recommendations for review or negotiation"
    ]
}}

Return ONLY valid JSON."""


# ═══════════════════════════════════════════════════════════════════════════════
# FULL EXTRACTION (COMBINED)
# ═══════════════════════════════════════════════════════════════════════════════

FULL_EXTRACTION_PROMPT = """Perform comprehensive extraction from this legal document.

DOCUMENT:
{document_text}

Extract all information in the following JSON structure:

{{
    "contract": {{
        "title": "Full title of the agreement",
        "contract_type": "One of: master_service_agreement, statement_of_work, non_disclosure_agreement, employment_agreement, license_agreement, purchase_agreement, lease_agreement, partnership_agreement, merger_agreement, settlement_agreement, loan_agreement, consulting_agreement, distribution_agreement, franchise_agreement, joint_venture_agreement, other",
        "effective_date": "YYYY-MM-DD or null",
        "expiration_date": "YYYY-MM-DD or null",
        "governing_law": "State/jurisdiction",
        "total_value": number or null,
        "currency": "USD/EUR/etc or null",
        "summary": "2-3 sentence summary"
    }},
    "parties": [
        {{
            "name": "Full legal name",
            "role": "buyer/seller/licensor/licensee/employer/employee/landlord/tenant/lender/borrower/service_provider/client/other",
            "entity_type": "individual/corporation/llc/partnership/other",
            "aliases": ["Alternative names"]
        }}
    ],
    "key_clauses": [
        {{
            "category": "indemnification/limitation_of_liability/confidentiality/termination/ip_ownership/payment_terms/other",
            "section_reference": "Section number",
            "text": "Clause text",
            "risk_level": "low/medium/high/critical",
            "plain_english": "Plain English explanation"
        }}
    ],
    "obligations": [
        {{
            "description": "What must be done",
            "obligor_name": "Who must do it",
            "obligee_name": "Who benefits",
            "due_date": "YYYY-MM-DD or null",
            "type": "payment/delivery/performance/notice/other"
        }}
    ],
    "key_dates": [
        {{
            "date": "YYYY-MM-DD",
            "type": "effective/expiration/payment/notice/other",
            "description": "What this date means"
        }}
    ],
    "risk_assessment": {{
        "overall_level": "low/medium/high/critical",
        "key_risks": ["List of main risks"],
        "recommendations": ["List of recommendations"]
    }}
}}

Return ONLY valid JSON."""


# ═══════════════════════════════════════════════════════════════════════════════
# CLAUSE ANALYSIS (DETAILED)
# ═══════════════════════════════════════════════════════════════════════════════

CLAUSE_ANALYSIS_PROMPT = """Perform detailed analysis of this contract clause.

CLAUSE TEXT:
{clause_text}

CONTRACT CONTEXT:
- Contract Type: {contract_type}
- Parties: {parties}
- Governing Law: {governing_law}

Analyze and provide:

{{
    "classification": {{
        "category": "Primary category from CUAD taxonomy",
        "subcategories": ["Additional applicable categories"],
        "is_standard": true/false
    }},
    "plain_english": "Clear explanation of what this clause means in simple terms",
    "obligations": [
        {{
            "party": "Name of obligated party",
            "action": "What they must do",
            "timing": "When or under what conditions",
            "consequences": "What happens if not performed"
        }}
    ],
    "rights": [
        {{
            "party": "Name of party with right",
            "right": "Description of the right",
            "conditions": "Conditions for exercising the right"
        }}
    ],
    "risk_assessment": {{
        "level": "low/medium/high/critical",
        "explanation": "Why this risk level",
        "factors": ["Specific risk factors"],
        "mitigation": "How to reduce risk"
    }},
    "market_comparison": {{
        "is_standard": true/false,
        "deviation": "How it differs from standard",
        "negotiation_leverage": "Potential negotiation points"
    }},
    "key_terms": [
        {{
            "term": "Defined or key term",
            "definition": "What it means in this context"
        }}
    ],
    "dependencies": ["References to other sections or conditions"]
}}

Return ONLY valid JSON."""


# ═══════════════════════════════════════════════════════════════════════════════
# DICTIONARY OF ALL PROMPTS
# ═══════════════════════════════════════════════════════════════════════════════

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
