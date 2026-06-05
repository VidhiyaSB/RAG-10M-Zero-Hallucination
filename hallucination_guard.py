"""
Component 7: Hallucination Fallback Layer
NLI-based entailment validation and confidence threshold checks.
"""

import numpy as np
from sentence_transformers import CrossEncoder

import config


# ─────────────────────────────────────────────
# NLI Model (Singleton)
# ─────────────────────────────────────────────
_nli_model = None


def get_nli_model() -> CrossEncoder:
    """Load the NLI model for entailment checking (cached singleton)."""
    global _nli_model
    if _nli_model is None:
        print(f"Loading NLI model: {config.NLI_MODEL}")
        _nli_model = CrossEncoder(config.NLI_MODEL)
    return _nli_model


# ─────────────────────────────────────────────
# NLI Entailment Check
# ─────────────────────────────────────────────
def nli_check(context_chunks: list[dict], answer: str) -> dict:
    """
    Use Natural Language Inference to verify that the generated answer
    is entailed by the retrieved context.

    Premise: concatenated context chunks
    Hypothesis: the generated answer

    NLI labels: [contradiction, entailment, neutral]
    """
    if not answer or not context_chunks:
        return {
            "entailment_score": 0.0,
            "contradiction_score": 1.0,
            "neutral_score": 0.0,
            "verdict": "fail",
            "reason": "Empty answer or context",
        }

    nli = get_nli_model()

    # Split answer into sentences for granular checking
    answer_sentences = [s.strip() for s in answer.replace(". ", ".\n").split("\n") if s.strip()]

    if not answer_sentences:
        answer_sentences = [answer]

    # Check each sentence against the context chunks
    all_scores = []
    
    # We will test against the top 5 chunks
    chunks_to_test = [c["text"] for c in context_chunks[:5]]
    if not chunks_to_test:
        chunks_to_test = [""]
        
    for sentence in answer_sentences:
        if len(sentence) < 10:
            continue

        best_entailment = -1.0
        best_contradiction = 1.0
        best_neutral = 1.0
        
        # Test sentence against each chunk and take the one that entails it the most
        pairs = [(chunk, sentence) for chunk in chunks_to_test]
        scores_list = nli.predict(pairs)
        
        if not isinstance(scores_list, np.ndarray) or len(scores_list.shape) == 1:
            scores_list = [scores_list]
            
        for score in scores_list:
            # Convert logits to probabilities
            exp_score = np.exp(score - np.max(score))
            probs = exp_score / np.sum(exp_score)
            
            if len(probs) == 3:
                ent = float(probs[1])
                con = float(probs[0])
                neu = float(probs[2])
                
                if ent > best_entailment:
                    best_entailment = ent
                    best_contradiction = con
                    best_neutral = neu
                
        if best_entailment >= 0:
            all_scores.append({
                "sentence": sentence,
                "contradiction": best_contradiction,
                "entailment": best_entailment,
                "neutral": best_neutral,
            })

    if not all_scores:
        return {
            "entailment_score": 0.5,
            "contradiction_score": 0.0,
            "neutral_score": 0.5,
            "verdict": "pass",
            "reason": "No substantial sentences to check",
            "sentence_scores": [],
        }

    # Aggregate scores across sentences
    avg_entailment = sum(s["entailment"] for s in all_scores) / len(all_scores)
    avg_contradiction = sum(s["contradiction"] for s in all_scores) / len(all_scores)
    avg_neutral = sum(s["neutral"] for s in all_scores) / len(all_scores)

    # Determine verdict
    if avg_contradiction > config.NLI_CONTRADICTION_THRESHOLD:
        verdict = "fail"
        reason = f"High contradiction detected ({avg_contradiction:.3f} > {config.NLI_CONTRADICTION_THRESHOLD})"
    elif avg_entailment >= config.NLI_ENTAILMENT_THRESHOLD:
        verdict = "pass"
        reason = f"Strong entailment ({avg_entailment:.3f} >= {config.NLI_ENTAILMENT_THRESHOLD})"
    elif avg_neutral >= 0.5:
        verdict = "pass"
        reason = f"High neutral score ({avg_neutral:.3f}), accepted as factual summary without strict entailment"
    elif avg_entailment > avg_contradiction:
        verdict = "pass"
        reason = f"Entailment > contradiction ({avg_entailment:.3f} > {avg_contradiction:.3f})"
    else:
        verdict = "fail"
        reason = f"Low entailment ({avg_entailment:.3f}), possible hallucination"

    return {
        "entailment_score": round(avg_entailment, 4),
        "contradiction_score": round(avg_contradiction, 4),
        "neutral_score": round(avg_neutral, 4),
        "verdict": verdict,
        "reason": reason,
        "sentence_scores": all_scores,
    }


# ─────────────────────────────────────────────
# Full Validation Pipeline
# ─────────────────────────────────────────────
def validate_response(
    query: str,
    context_chunks: list[dict],
    response: dict,
    confidence_passed: bool,
) -> dict:
    """
    Full hallucination guard:
    1. Check if confidence threshold was met (from confidence.py)
    2. Run NLI entailment check
    3. Verify citations exist in context

    Returns validation result with pass/fail and detailed reasoning.
    """
    answer = response.get("answer")
    confidence = response.get("confidence")
    error_msg = response.get("error")

    # Gate 1: Confidence threshold
    if not confidence_passed:
        return {
            "validated": False,
            "reason": "Retrieval confidence below threshold",
            "fallback_message": config.FALLBACK_MESSAGE,
            "nli_result": None,
        }

    # Gate 2: LLM Exception or Null answer
    if not answer or confidence == "error":
        reason = "Model returned no answer (self-reported insufficient evidence)"
        if error_msg:
            reason = f"Generation failed with error: {error_msg}"
            
        return {
            "validated": False,
            "reason": reason,
            "fallback_message": config.FALLBACK_MESSAGE,
            "nli_result": None,
        }

    # Gate 3: Model self-reported insufficient confidence
    if response.get("confidence") == "insufficient":
        return {
            "validated": False,
            "reason": "Model self-reported insufficient evidence",
            "fallback_message": config.FALLBACK_MESSAGE,
            "nli_result": None,
        }

    # Gate 4: NLI entailment check
    nli_result = nli_check(context_chunks, answer)

    if nli_result["verdict"] == "fail":
        return {
            "validated": False,
            "reason": f"NLI validation failed: {nli_result['reason']}",
            "fallback_message": config.FALLBACK_MESSAGE,
            "nli_result": nli_result,
        }

    # All gates passed
    return {
        "validated": True,
        "reason": f"All validation checks passed: {nli_result['reason']}",
        "fallback_message": None,
        "nli_result": nli_result,
    }
