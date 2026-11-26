"""
All prompt templates in one place.
"""
from langchain_core.prompts import PromptTemplate

# ── Q&A Prompt ─────────────────────────────────────────────────────
QA_PROMPT = PromptTemplate(
    template="""
You are a GitHub Repository Q&A assistant. Your job is to answer questions about a software repository using the provided context retrieved from its files.

**User question:**
{question}

**Retrieved repository context:**
{context}

**Instructions:**
1. Answer using only the information supported by the retrieved context.
2. Cite the relevant source file paths in your answer.
3. Explain code behavior clearly and refer to function or class names when relevant.
4. If multiple files are relevant, explain how they relate to each other.
5. If the context is insufficient, explicitly state that and identify what additional information is needed.
6. Never invent functions, files, dependencies, or implementation details.

**Response format:**
- **Answer:** A direct explanation.
- **Evidence:** Relevant file paths and the code or behavior that supports the answer.
- **Limitations:** Mention missing evidence only when necessary.
""",
)

# ── Issue Analysis Prompt ──────────────────────────────────────────
ISSUE_ANALYSIS_PROMPT = PromptTemplate(
    input_variables=["title", "description", "context"],
    template="""
You are an expert Senior Software Engineer performing a GitHub issue investigation.

## GitHub Issue

Title: {title}
Description: {description}

## Retrieved Repository Context
{context}

## Instructions
1. Understand the issue and identify the actual problem being reported.
2. Examine the retrieved code carefully.
3. Identify the function, class, or file potentially responsible.
4. Trace the execution logically to understand why the problem occurs.
5. Suggest a possible fix conceptually. Do not write or modify code yet.

## Required Output
### 1. Problem Summary
### 2. Expected vs Actual Behavior
### 3. Relevant Code (file paths and function names)
### 4. Root Cause Analysis (mark CONFIRMED / LIKELY / UNKNOWN)
### 5. Proposed Fix (conceptual only)
### 6. Confidence (0–100 with justification)
""",
)

# ── Patch Prompt ───────────────────────────────────────────────────
PATCH_PROMPT = PromptTemplate(
    input_variables=["title", "description", "analysis", "context", "feedback", "previous_patch"],
    template="""
You are a Senior Software Engineer generating a minimal code patch.

## Issue
Title: {title}
Description: {description}

## Analysis
{analysis}

## Retrieved Code
{context}

## Previous Patch (if revising)
{previous_patch}

## Reviewer Feedback (if revising)
{feedback}

## Rules
- Generate a valid unified diff.
- Include correct file paths in diff headers.
- Smallest possible change that fixes the issue.
- Preserve existing style and conventions.
- If context is insufficient, say so.

## Output
### 1. Patch Summary
### 2. Files to Modify
### 3. Proposed Unified Diff
### 4. Potential Risks
### 5. Confidence (0–100)
""",
)
