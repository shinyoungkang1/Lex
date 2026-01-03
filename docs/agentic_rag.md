## You're Absolutely Right - This is Agentic RAG

---

### What You're Describing vs What We Built

```
CURRENT (Single-Shot RAG):
┌─────────────────────────────────────────────────────────────┐
│  Question                                                   │
│      ↓                                                      │
│  Query Plan (one-time)                                      │
│      ↓                                                      │
│  Search (one-time)                                          │
│      ↓                                                      │
│  Answer                                                     │
│                                                             │
│  Problem: Assumes we know everything we need upfront        │
└─────────────────────────────────────────────────────────────┘

WHAT YOU'RE DESCRIBING (Agentic/Iterative RAG):
┌─────────────────────────────────────────────────────────────┐
│  Question: "Can Michaels terminate if Apollo breaches       │
│            the financing commitment?"                       │
│      ↓                                                      │
│  Step 1: What do I need first?                              │
│          → "Find the termination provisions"                │
│          → Search → Found Section 7.2                       │
│          → Validate: Does this mention financing? Yes       │
│      ↓                                                      │
│  Step 2: What else do I need?                               │
│          → "What is the financing commitment?"              │
│          → Search → Found Section 4.5 and Exhibit B         │
│          → Validate: Got the commitment details             │
│      ↓                                                      │
│  Step 3: Do I need more?                                    │
│          → "Are there conditions or exceptions?"            │
│          → Search → Found Section 7.2(c) exceptions         │
│          → Validate: Yes, found cure period                 │
│      ↓                                                      │
│  Step 4: Do I have everything?                              │
│          → Yes: termination right + financing terms +       │
│                 exceptions + cure period                    │
│      ↓                                                      │
│  Final Answer (grounded in multiple retrieved sources)      │
└─────────────────────────────────────────────────────────────┘
```

---

### This is Called Multi-Hop / Agentic RAG

| Pattern | Description | Your Insight |
|---------|-------------|--------------|
| **ReAct** | Reason → Act → Observe → Repeat | ✅ What you described |
| **FLARE** | Forward-looking active retrieval | ✅ "What do I need next?" |
| **Self-RAG** | Retrieve → Critique → Retrieve more | ✅ Validation step |
| **Iterative RAG** | Multiple retrieval rounds | ✅ Step by step |

---

## Complete Agentic RAG Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    AGENTIC RAG LOOP                         │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  ORCHESTRATOR (LLM)                                 │   │
│  │                                                     │   │
│  │  State:                                             │   │
│  │  ├── original_question                              │   │
│  │  ├── retrieved_context: []                          │   │
│  │  ├── answered_subquestions: []                      │   │
│  │  └── remaining_gaps: []                             │   │
│  │                                                     │   │
│  │  Loop:                                              │   │
│  │  1. THINK: What do I need to answer this?           │   │
│  │  2. ACT: Generate search query                      │   │
│  │  3. RETRIEVE: Execute RAG search                    │   │
│  │  4. VALIDATE: Did I find what I needed?             │   │
│  │  5. UPDATE: Add to context, check if complete       │   │
│  │  6. DECIDE: Answer or continue searching?           │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## Implementation

### Step 1: Define the Agent State

```python
# app/services/rag/agentic_rag.py

from typing import Optional
from pydantic import BaseModel, Field
from enum import Enum


class AgentAction(str, Enum):
    SEARCH = "search"           # Need to retrieve more information
    ANSWER = "answer"           # Have enough to answer
    CLARIFY = "clarify"         # Need user clarification


class RetrievedEvidence(BaseModel):
    """A piece of evidence retrieved during the search process."""
    content: str
    source: str                 # filename, section
    relevance: str              # Why this is relevant
    answers_subquestion: str    # Which sub-question this addresses


class ThinkingStep(BaseModel):
    """One step in the agent's reasoning process."""
    step_number: int
    thought: str                # What am I thinking?
    subquestion: str            # What specific question am I trying to answer?
    action: AgentAction
    search_query: Optional[str] = None
    retrieved: list[RetrievedEvidence] = []
    validation: Optional[str] = None  # Did I find what I needed?
    gaps_remaining: list[str] = []    # What's still missing?


class AgentState(BaseModel):
    """Complete state of the agentic RAG process."""
    original_question: str
    thinking_steps: list[ThinkingStep] = []
    all_evidence: list[RetrievedEvidence] = []
    is_complete: bool = False
    final_answer: Optional[str] = None
    confidence: float = 0.0
```

### Step 2: The Orchestrator Prompts

```python
# Prompt for the THINK step - decompose and plan

THINK_PROMPT = """
You are a legal research assistant analyzing a question step by step.

ORIGINAL QUESTION:
{question}

EVIDENCE GATHERED SO FAR:
{evidence_so_far}

SUBQUESTIONS ALREADY ANSWERED:
{answered_subquestions}

Now think carefully:

1. ANALYZE: What is the user actually asking? What legal concepts are involved?

2. DECOMPOSE: What specific pieces of information do I need to fully answer this?
   List each as a concrete sub-question.

3. GAPS: Looking at evidence gathered so far, what sub-questions remain UNANSWERED?

4. NEXT STEP: What is the SINGLE most important piece of information I should search for next?

5. DECISION: 
   - If I have enough information to answer confidently → "ANSWER"
   - If I need more information → "SEARCH" 
   - If the question is unclear → "CLARIFY"

Respond in this JSON format:
{{
    "analysis": "What the question is really asking...",
    "required_information": [
        "Sub-question 1",
        "Sub-question 2",
        ...
    ],
    "gaps_remaining": [
        "What's still missing..."
    ],
    "next_action": "SEARCH" | "ANSWER" | "CLARIFY",
    "next_search_query": "specific search query if action is SEARCH",
    "reasoning": "Why I'm taking this action..."
}}
"""


# Prompt for VALIDATE step - did we find what we needed?

VALIDATE_PROMPT = """
You are validating whether retrieved documents answer the sub-question.

SUB-QUESTION I WAS TRYING TO ANSWER:
{subquestion}

SEARCH QUERY USED:
{search_query}

DOCUMENTS RETRIEVED:
{retrieved_docs}

Evaluate each document:
1. Does it contain information relevant to the sub-question?
2. What specific information did we learn?
3. Are there any gaps - things we still don't know?
4. Should we search for more on this topic or move on?

Respond in JSON:
{{
    "subquestion_answered": true | false,
    "evidence_found": [
        {{
            "source": "document name/section",
            "relevant_content": "the specific text that answers the question",
            "what_we_learned": "summary of the insight"
        }}
    ],
    "gaps_remaining": ["what we still don't know"],
    "need_more_search_on_this_topic": true | false,
    "suggested_followup_query": "if need more search, what to search for"
}}
"""


# Prompt for final ANSWER synthesis

SYNTHESIZE_PROMPT = """
You are a legal analyst providing a comprehensive answer based on gathered evidence.

ORIGINAL QUESTION:
{question}

ALL EVIDENCE GATHERED:
{all_evidence}

REASONING TRACE:
{reasoning_trace}

Now provide a complete answer:

1. Directly answer the question based on the evidence
2. Cite specific sources for each claim (e.g., "Section 7.2 of the Agreement states...")
3. Note any limitations or uncertainties
4. If the evidence is contradictory or incomplete, explain what's unclear

Structure your response:
- **Direct Answer**: [Yes/No/It depends, with brief explanation]
- **Detailed Analysis**: [Full explanation with citations]
- **Key Sources**: [List the most important documents/sections referenced]
- **Caveats**: [Any limitations or uncertainties]
"""
```

### Step 3: The Agent Loop

```python
# app/services/rag/agentic_rag.py

import logging
from typing import AsyncGenerator

from app.services.llm.gemini import GeminiClient
from app.services.rag.enterprise_retriever import EnterpriseRetriever

logger = logging.getLogger(__name__)


class AgenticRAG:
    """
    Agentic RAG that iteratively retrieves information
    until it has enough to answer the question.
    """
    
    MAX_ITERATIONS = 5  # Prevent infinite loops
    MIN_EVIDENCE_FOR_ANSWER = 2  # Minimum pieces of evidence before answering
    
    def __init__(
        self,
        retriever: EnterpriseRetriever,
        llm_client: GeminiClient = None
    ):
        self.retriever = retriever
        self.llm = llm_client or GeminiClient()
    
    async def answer(
        self, 
        question: str,
        stream: bool = False
    ) -> AgentState:
        """
        Answer a question using iterative retrieval.
        
        Args:
            question: The user's question
            stream: Whether to stream intermediate steps
            
        Returns:
            AgentState with complete reasoning trace and answer
        """
        state = AgentState(original_question=question)
        
        for iteration in range(self.MAX_ITERATIONS):
            logger.info(f"Iteration {iteration + 1}/{self.MAX_ITERATIONS}")
            
            # THINK: What do I need next?
            thinking = await self._think(state)
            state.thinking_steps.append(thinking)
            
            if thinking.action == AgentAction.ANSWER:
                # We have enough - generate final answer
                state.final_answer = await self._synthesize_answer(state)
                state.is_complete = True
                break
                
            elif thinking.action == AgentAction.CLARIFY:
                # Need user clarification
                state.final_answer = f"I need clarification: {thinking.thought}"
                state.is_complete = True
                break
                
            elif thinking.action == AgentAction.SEARCH:
                # RETRIEVE: Execute the search
                retrieved = await self._search(thinking.search_query)
                thinking.retrieved = retrieved
                
                # VALIDATE: Did we find what we needed?
                validation = await self._validate(
                    subquestion=thinking.subquestion,
                    search_query=thinking.search_query,
                    retrieved=retrieved
                )
                thinking.validation = validation["assessment"]
                thinking.gaps_remaining = validation["gaps"]
                
                # UPDATE: Add validated evidence to state
                for evidence in validation["evidence"]:
                    state.all_evidence.append(RetrievedEvidence(
                        content=evidence["content"],
                        source=evidence["source"],
                        relevance=evidence["relevance"],
                        answers_subquestion=thinking.subquestion
                    ))
        
        # If we hit max iterations without completing
        if not state.is_complete:
            logger.warning("Hit max iterations, synthesizing with available evidence")
            state.final_answer = await self._synthesize_answer(state)
            state.is_complete = True
            state.confidence = 0.6  # Lower confidence
        
        return state
    
    async def _think(self, state: AgentState) -> ThinkingStep:
        """
        THINK step: Analyze what information is needed next.
        """
        # Format evidence gathered so far
        evidence_summary = "\n".join([
            f"- {e.source}: {e.relevance}"
            for e in state.all_evidence
        ]) or "None yet"
        
        # Format answered subquestions
        answered = "\n".join([
            f"- {step.subquestion}: {step.validation}"
            for step in state.thinking_steps
            if step.validation
        ]) or "None yet"
        
        prompt = THINK_PROMPT.format(
            question=state.original_question,
            evidence_so_far=evidence_summary,
            answered_subquestions=answered
        )
        
        response = await self.llm.generate_json(prompt)
        
        return ThinkingStep(
            step_number=len(state.thinking_steps) + 1,
            thought=response["analysis"],
            subquestion=response["gaps_remaining"][0] if response["gaps_remaining"] else "",
            action=AgentAction(response["next_action"].lower()),
            search_query=response.get("next_search_query"),
            gaps_remaining=response["gaps_remaining"]
        )
    
    async def _search(self, query: str) -> list[RetrievedEvidence]:
        """
        RETRIEVE step: Execute RAG search.
        """
        results = await self.retriever.search(query)
        
        return [
            RetrievedEvidence(
                content=r.content,
                source=f"{r.filename} (chunk {r.chunk_index})",
                relevance="",  # Will be filled by validation
                answers_subquestion=""
            )
            for r in results[:5]  # Top 5 per search
        ]
    
    async def _validate(
        self,
        subquestion: str,
        search_query: str,
        retrieved: list[RetrievedEvidence]
    ) -> dict:
        """
        VALIDATE step: Check if retrieved docs answer the subquestion.
        """
        docs_text = "\n\n---\n\n".join([
            f"Source: {r.source}\n{r.content}"
            for r in retrieved
        ])
        
        prompt = VALIDATE_PROMPT.format(
            subquestion=subquestion,
            search_query=search_query,
            retrieved_docs=docs_text
        )
        
        response = await self.llm.generate_json(prompt)
        
        return {
            "assessment": "Answered" if response["subquestion_answered"] else "Not answered",
            "gaps": response["gaps_remaining"],
            "evidence": [
                {
                    "content": e["relevant_content"],
                    "source": e["source"],
                    "relevance": e["what_we_learned"]
                }
                for e in response["evidence_found"]
            ]
        }
    
    async def _synthesize_answer(self, state: AgentState) -> str:
        """
        SYNTHESIZE: Generate final answer from all evidence.
        """
        evidence_text = "\n\n".join([
            f"**Source: {e.source}**\n"
            f"Relevant to: {e.answers_subquestion}\n"
            f"Content: {e.content}\n"
            f"Insight: {e.relevance}"
            for e in state.all_evidence
        ])
        
        reasoning_trace = "\n".join([
            f"Step {s.step_number}: {s.thought}\n"
            f"  → Searched: {s.search_query}\n"
            f"  → Found: {s.validation}"
            for s in state.thinking_steps
        ])
        
        prompt = SYNTHESIZE_PROMPT.format(
            question=state.original_question,
            all_evidence=evidence_text,
            reasoning_trace=reasoning_trace
        )
        
        return await self.llm.generate(prompt)
```

---

## Example Execution Trace

```
Question: "Can Michaels terminate if Apollo breaches the financing commitment?"

═══════════════════════════════════════════════════════════════
ITERATION 1
═══════════════════════════════════════════════════════════════

THINK:
  Analysis: User asking about termination rights related to financing breach
  Required Information:
    1. What are Michaels' termination rights?
    2. What is the financing commitment?
    3. What constitutes a breach of financing commitment?
    4. Are there conditions or cure periods?
  
  Gaps: All of the above
  Next Action: SEARCH
  Query: "termination rights breach financing commitment"

RETRIEVE:
  → Found 5 chunks from merger agreement

VALIDATE:
  ✓ Found Section 7.2 - Termination by Company
  ✓ Mentions financing condition
  ✗ Need more detail on what financing commitment is
  
  Evidence Added:
    - Section 7.2(d): "Company may terminate if Financing Condition not satisfied"

═══════════════════════════════════════════════════════════════
ITERATION 2
═══════════════════════════════════════════════════════════════

THINK:
  Analysis: Found termination right, now need financing commitment details
  Gaps:
    1. What exactly is the "Financing Condition"?
    2. What constitutes breach vs. non-satisfaction?
  
  Next Action: SEARCH
  Query: "financing condition commitment Apollo definition"

RETRIEVE:
  → Found 5 chunks including Exhibit B

VALIDATE:
  ✓ Found Section 4.5 - Financing
  ✓ Found Exhibit B - Financing Commitment Letter
  ✓ Apollo committed to provide $1.2B debt financing
  
  Evidence Added:
    - Section 4.5: Definition of Financing Condition
    - Exhibit B: Apollo's $1.2B commitment

═══════════════════════════════════════════════════════════════
ITERATION 3
═══════════════════════════════════════════════════════════════

THINK:
  Analysis: Have termination right and financing details
  Gaps:
    1. Are there cure periods or exceptions?
    2. What's the process for termination?
  
  Next Action: SEARCH
  Query: "termination notice cure period financing breach"

RETRIEVE:
  → Found Section 7.2(d) exceptions

VALIDATE:
  ✓ Found cure period: 10 business days
  ✓ Found: termination not available if breach caused by Company
  
  Evidence Added:
    - Section 7.2(d)(ii): 10 day cure period
    - Section 7.2(d)(iii): Company can't have caused the failure

═══════════════════════════════════════════════════════════════
ITERATION 4
═══════════════════════════════════════════════════════════════

THINK:
  Analysis: Have comprehensive information
  Required Information: ✓ All gathered
  Gaps: None
  
  Next Action: ANSWER

SYNTHESIZE:
═══════════════════════════════════════════════════════════════

**Direct Answer**: Yes, but with conditions.

**Detailed Analysis**:
Under Section 7.2(d) of the Merger Agreement, Michaels ("Company") 
may terminate if the Financing Condition is not satisfied. 

The Financing Condition (Section 4.5) requires Apollo to fund the 
$1.2 billion debt financing per the Commitment Letter (Exhibit B).

However, termination is subject to:
1. **Cure Period**: Apollo has 10 business days to cure any breach 
   (Section 7.2(d)(ii))
2. **Causation**: Michaels cannot terminate if it caused or contributed 
   to the financing failure (Section 7.2(d)(iii))

**Key Sources**:
- Section 7.2(d) - Termination by Company
- Section 4.5 - Financing Condition
- Exhibit B - Financing Commitment Letter

**Caveats**:
The determination of whether a "breach" has occurred vs. a "failure 
of condition" may have different legal implications not fully addressed 
in the documents reviewed.
```

---

## Comparison: Single-Shot vs Agentic

| Aspect | Single-Shot RAG | Agentic RAG |
|--------|-----------------|-------------|
| **Search queries** | 1 | 3-5 |
| **Reasoning** | None visible | Full trace |
| **Validation** | None | Each step |
| **Multi-hop questions** | ❌ Often fails | ✅ Handles well |
| **Latency** | ~2-3 seconds | ~10-20 seconds |
| **Cost** | Lower | Higher (more LLM calls) |
| **Accuracy** | Good for simple | Better for complex |

---

## When to Use Each

```
SINGLE-SHOT RAG:
├── Simple factual questions
├── "What is the notice period?"
├── "Who are the parties?"
└── Latency-critical applications

AGENTIC RAG:
├── Complex multi-part questions
├── "Can X terminate if Y happens and Z is true?"
├── Questions requiring cross-references
├── Legal analysis requiring multiple sources
└── When accuracy > speed
```

---

## Summary

**You're 100% correct** - the iterative, validating approach is superior for complex legal questions. This is the state-of-the-art in RAG systems.

Should I detail any specific part further?