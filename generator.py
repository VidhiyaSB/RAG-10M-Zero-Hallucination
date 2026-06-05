"""
Components 5 & 6: Constrained Generation + Citation-Backed Responses
Uses Mistral LLM with strict contextual grounding and structured citation output.
"""

import json
import os
from mistralai import Mistral

import config


# ─────────────────────────────────────────────
# Mistral Client (Singleton)
def get_mistral_client() -> Mistral:
    """Get or create Mistral API client.
    
    Reads the API key exclusively from the MISTRAL_API_KEY environment
    variable (loaded via .env). Never hardcode API keys in source code.
    """
    from dotenv import load_dotenv
    load_dotenv(override=True)
    
    api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
    
    if not api_key:
        raise ValueError(
            "MISTRAL_API_KEY is not set. "
            "Please add it to your .env file: MISTRAL_API_KEY=your_key_here"
        )
    return Mistral(api_key=api_key)


# ─────────────────────────────────────────────
# Grounded Prompt Construction
# ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are a strict, zero-hallucination question-answering assistant. You MUST follow these rules absolutely:

1. ONLY use information explicitly stated in the PROVIDED CONTEXT below. Do NOT use any prior knowledge, assumptions, or reasoning beyond what is directly stated.
2. If the context does not contain enough information to answer the question, respond ONLY with: {"answer": null, "citations": [], "confidence": "insufficient"}
3. Every factual claim in your answer MUST be backed by a citation from the context.
4. Output your response as valid JSON with this exact structure:
{
  "answer": "Your answer text here, using only information from the context.",
  "citations": [
    {
      "claim": "The specific claim being cited",
      "source": "Document title or chunk ID",
      "exact_quote": "The exact text from the context supporting this claim"
    }
  ],
  "confidence": "high" or "medium" or "low" or "insufficient"
}
5. Do NOT invent, extrapolate, or infer facts not explicitly present in the context.
6. If different context chunks contain conflicting information, note the conflict and cite both sources.
7. Keep your answer concise and factual."""


def build_grounded_prompt(query: str, context_chunks: list[dict]) -> list[dict]:
    """
    Build the full prompt with system instructions and retrieved context.
    Each context chunk is clearly labeled with its source metadata.
    """
    # Format context chunks with source attribution
    context_sections = []
    for i, chunk in enumerate(context_chunks):
        section = (
            f"--- CONTEXT CHUNK [{i+1}] ---\n"
            f"Source: {chunk.get('doc_title', 'Unknown')}\n"
            f"Chunk ID: {chunk.get('chunk_id', 'N/A')}\n"
            f"URL: {chunk.get('source_url', 'N/A')}\n"
            f"Confidence: {chunk.get('confidence_score', 'N/A')}\n"
            f"Content:\n{chunk['text']}\n"
            f"--- END CHUNK [{i+1}] ---"
        )
        context_sections.append(section)

    context_block = "\n\n".join(context_sections)

    user_message = (
        f"PROVIDED CONTEXT:\n\n{context_block}\n\n"
        f"---\n\n"
        f"QUESTION: {query}\n\n"
        f"Remember: Only use information from the context above. "
        f"Respond with valid JSON only."
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    return messages


# ─────────────────────────────────────────────
# Mistral Generation
# ─────────────────────────────────────────────
def generate_response(query: str, context_chunks: list[dict]) -> dict:
    """
    Generate a constrained, citation-backed response using Mistral.

    Returns parsed response dict with keys: answer, citations, confidence
    """
    client = get_mistral_client()
    messages = build_grounded_prompt(query, context_chunks)

    try:
        chat_response = client.chat.complete(
            model=config.MISTRAL_MODEL,
            messages=messages,
            temperature=config.MISTRAL_TEMPERATURE,
            max_tokens=config.MISTRAL_MAX_TOKENS,
        )

        raw_content = chat_response.choices[0].message.content
        parsed = parse_response(raw_content)

        # Attach raw response for observability
        parsed["raw_response"] = raw_content
        parsed["model"] = config.MISTRAL_MODEL
        parsed["tokens_used"] = {
            "prompt_tokens": getattr(chat_response.usage, "prompt_tokens", None),
            "completion_tokens": getattr(chat_response.usage, "completion_tokens", None),
            "total_tokens": getattr(chat_response.usage, "total_tokens", None),
        }

        return parsed

    except Exception as e:
        return {
            "answer": None,
            "citations": [],
            "confidence": "error",
            "error": str(e),
            "raw_response": None,
            "model": config.MISTRAL_MODEL,
        }


# ─────────────────────────────────────────────
# Response Parsing
# ─────────────────────────────────────────────
def parse_response(raw_content: str) -> dict:
    """
    Parse the LLM's JSON response, handling common formatting issues.
    """
    if not raw_content:
        return {
            "answer": None,
            "citations": [],
            "confidence": "error",
        }

    # Try direct JSON parse
    try:
        # Strip markdown code fences if present
        content = raw_content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()

        parsed = json.loads(content)
        return {
            "answer": parsed.get("answer"),
            "citations": parsed.get("citations", []),
            "confidence": parsed.get("confidence", "unknown"),
        }
    except json.JSONDecodeError:
        pass

    # Try to extract JSON from mixed content
    try:
        start = raw_content.find("{")
        end = raw_content.rfind("}") + 1
        if start >= 0 and end > start:
            json_str = raw_content[start:end]
            parsed = json.loads(json_str)
            return {
                "answer": parsed.get("answer"),
                "citations": parsed.get("citations", []),
                "confidence": parsed.get("confidence", "unknown"),
            }
    except json.JSONDecodeError:
        pass

    # Fallback: treat entire content as answer with no citations
    return {
        "answer": raw_content,
        "citations": [],
        "confidence": "low",
    }


def validate_citations(response: dict, context_chunks: list[dict]) -> dict:
    """
    Validate that cited quotes actually exist in the context chunks.
    Marks each citation as verified or unverified.
    """
    context_text = " ".join(c["text"].lower() for c in context_chunks)

    validated_citations = []
    for citation in response.get("citations", []):
        quote = citation.get("exact_quote", "").lower().strip()
        # Check if the quote (or a substantial substring) exists in context
        if quote and len(quote) > 10:
            # Check for approximate match (at least 60% of words present)
            quote_words = set(quote.split())
            context_words = set(context_text.split())
            overlap = len(quote_words & context_words)
            match_ratio = overlap / len(quote_words) if quote_words else 0

            citation["verified"] = match_ratio > 0.6
            citation["match_ratio"] = round(match_ratio, 3)
        else:
            citation["verified"] = False
            citation["match_ratio"] = 0.0

        validated_citations.append(citation)

    response["citations"] = validated_citations
    response["all_citations_verified"] = all(
        c.get("verified", False) for c in validated_citations
    ) if validated_citations else True

    return response
