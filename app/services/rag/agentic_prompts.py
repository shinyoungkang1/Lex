"""
Prompts for Agentic RAG THINK/VALIDATE/SYNTHESIZE steps.

These prompts guide the iterative reasoning loop for complex legal questions.
"""


# ─────────────────────────────────────────────────────────────────────────────
# HYPOTHESIS PLANNING PROMPT
# ─────────────────────────────────────────────────────────────────────────────

PLAN_HYPOTHESIS_PROMPT = """You are a legal research assistant planning a search strategy.

QUESTION:
{question}

Create a search hypothesis - a step-by-step plan to find the answer.

STEP TYPES:
- "entity": Find document(s) matching specific entities (companies, people, clauses)
- "in_file": Search within a specific document for a section or clause
- "semantic": General semantic search across all documents
- "keyword": Keyword/exact match search

PLANNING GUIDELINES:
1. Start with entity search if the question mentions specific companies, agreements, or parties
2. Use in_file search after finding the right document to drill into specific sections
3. Plan 2-4 steps (not more)
4. Each step should build on the previous (document → section → clause)

EXAMPLE for "What are the termination fees in the Michaels-AcquireCo merger?":
{{
  "steps": [
    {{"id": "A", "description": "Find Michaels-AcquireCo merger agreement", "search_type": "entity", "query_hint": "Michaels AcquireCo merger"}},
    {{"id": "B", "description": "Locate termination fee provisions in document", "search_type": "in_file", "query_hint": "termination fee reverse"}},
    {{"id": "C", "description": "Extract specific fee amounts and conditions", "search_type": "in_file", "query_hint": "termination fee amount payment"}}
  ]
}}

Your response must be valid JSON:
{{
  "steps": [
    {{"id": "A", "description": "...", "search_type": "entity|in_file|semantic|keyword", "query_hint": "search terms"}},
    {{"id": "B", "description": "...", "search_type": "...", "query_hint": "..."}},
    ...
  ]
}}
"""


# ─────────────────────────────────────────────────────────────────────────────
# THINK PROMPT (with hypothesis context)
# ─────────────────────────────────────────────────────────────────────────────

THINK_PROMPT = """You are a legal research assistant executing a search hypothesis to answer a legal question.

ORIGINAL QUESTION:
{question}

SEARCH HYPOTHESIS:
{hypothesis_status}

EVIDENCE GATHERED SO FAR:
{evidence_summary}

SUBQUESTIONS ALREADY ANSWERED:
{answered_subquestions}

GAPS REMAINING:
{gaps}

You are following a planned search strategy. Execute the current step or adapt if needed.

Instructions:
1. Check the current step in the hypothesis
2. If the current step succeeded, move to the next step
3. If the current step failed, consider adapting (retry with different query, or add alternative step)
4. Formulate a search query appropriate for the step type

SEARCH QUERY RULES:
- Use 3-6 key terms only
- NO quotes around terms
- NO filler words (the, a, an, of, between, and, or)
- INCLUDE: Entity names, specific legal concepts, key nouns
- For in_file searches, focus on section/article names

ACTION OPTIONS:
- "search": Execute search across all documents (for entity/semantic steps)
- "search_in_file": Search within a specific file (for in_file steps - requires target_file)
- "answer": Have sufficient evidence to answer
- "clarify": Question is ambiguous

Your response must follow this exact JSON structure:
{{
    "thought": "Your reasoning about the current hypothesis step",
    "subquestion": "What this step aims to find",
    "action": "search" | "search_in_file" | "answer" | "clarify",
    "search_query": "3-6 key terms for search",
    "target_file": "filename if action is search_in_file, null otherwise",
    "confidence": 0.0 to 1.0,
    "gaps_remaining": ["list of what's still missing"],
    "hypothesis_step": "A" | "B" | "C" | etc,
    "step_result": "succeeded" | "failed" | "pending",
    "adaptation": "null or description of how to adapt if step failed"
}}
"""


VALIDATE_PROMPT = """You are evaluating whether retrieved documents answer a specific question.

SUBQUESTION TO ANSWER:
{subquestion}

SEARCH QUERY USED:
{search_query}

RETRIEVED DOCUMENTS (numbered 1-N):
{documents}

Evaluate whether these documents provide sufficient evidence to answer the subquestion.

Instructions:
1. Check if the documents directly address the subquestion
2. For each answer found, note WHICH document number(s) it came from (e.g., "Doc 1", "Doc 3")
3. Extract key answers or facts found, with source attribution
4. Identify what's still missing if not fully answered
5. Be precise - only mark as sufficient if the documents directly address the question

Your response must follow this exact JSON structure:
{{
    "is_sufficient": true | false,
    "answers_found": ["Answer 1 [from Doc N]", "Answer 2 [from Doc M]"],
    "evidence_citations": [
        {{"answer": "The key finding", "doc_numbers": [1, 3], "reasoning": "Why this answers the question"}}
    ],
    "missing_info": ["what's still missing if not sufficient"],
    "confidence": 0.0 to 1.0
}}
"""


SYNTHESIZE_PROMPT = """You are a legal research assistant providing a comprehensive answer based on gathered evidence.

ORIGINAL QUESTION:
{question}

NUMBERED EVIDENCE (cite by number, e.g., [1], [2]):
{all_evidence}

REASONING TRACE (how we arrived at this evidence):
{reasoning_trace}

Synthesize all the evidence into a clear, well-structured answer.

Instructions:
1. Answer the question directly and comprehensively
2. Cite evidence by number (e.g., [1], [2], [3]) for each claim you make
3. Note any limitations, caveats, or areas where information was incomplete
4. If information is contradictory, explain the different positions
5. Structure your response clearly with sections if the answer is complex

Format your response as:

**Direct Answer**: [Brief yes/no/it depends with one-sentence explanation]

**Detailed Analysis**: [Comprehensive explanation with numbered citations like [1], [2]]

**Key Sources**: [List document numbers you cited, e.g., [1], [3], [5]]

**Caveats**: [Any limitations, uncertainties, or areas needing further research]
"""


# ─────────────────────────────────────────────────────────────────────────────
# COMPLETION CHECK PROMPT (after all hypothesis steps are done)
# ─────────────────────────────────────────────────────────────────────────────

COMPLETION_CHECK_PROMPT = """You have completed all planned search steps. Review the evidence gathered.

ORIGINAL QUESTION:
{question}

HYPOTHESIS STEPS COMPLETED:
{hypothesis_status}

ALL EVIDENCE GATHERED:
{evidence_summary}

SUBQUESTIONS ANSWERED:
{answered_subquestions}

Decide: Can we answer the original question now, or do we need additional searches?

DECISION OPTIONS:
- "answer": We have sufficient evidence to answer the question comprehensively
- "search_more": We need additional information (specify what's missing)

Your response must follow this exact JSON structure:
{{
    "decision": "answer" | "search_more",
    "reasoning": "Why we can/cannot answer yet",
    "missing_info": ["List of what's still needed"] or null,
    "suggested_step": {{"id": "D", "description": "...", "search_type": "entity|in_file|semantic|keyword", "query_hint": "..."}} or null
}}
"""
