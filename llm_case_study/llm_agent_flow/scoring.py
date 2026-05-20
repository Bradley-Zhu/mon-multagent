"""Per-module degradation scores r_{n,s,i} via a unified LLM-as-a-judge.

Design choice (locked): every intermediate score is produced by an LLM
judge, one *module-specific rubric* per module. The judge returns a
quality score q ∈ [0, 1] and the degradation is

    r = 1 - q

The rule-based diagnostics that previously contributed to r are still
recorded in the trace (``ModuleOutput.diagnostics``), but they are NOT
added to r — they are only used post-hoc for interpretability.

Rationale:
  * Magnetic-One-style fixed flows produce very repetitive rule signals
    (e.g. "Planner emitted a TOOL: line"), so a rule channel mostly
    inflates the Phase-I variance instead of carrying information about
    out-of-control behaviour.
  * The paper's framing (Sec. 4.1) treats r as a noisy proxy for a
    latent agent-state h. A semantic LLM judgement is a closer proxy to
    that latent than a few hand-coded structural checks.
  * Unifying through one judge family makes Phase-I standardisation
    cleaner: all five r columns share the same scale.

Judge calls are cached per (model, rubric, output_hash) so repeated runs
on the same trace don't re-pay for judging.
"""

import hashlib
import json
import re
from typing import Any, Dict, Optional

from .agents import ModuleOutput, LoopState
from .llm_backends import LLMClient


# ---------------------------------------------------------------------------
# Per-module judge rubrics.
# Each rubric tells the judge exactly what "quality" means for that module.
# ---------------------------------------------------------------------------

RUBRICS: Dict[str, str] = {
    "Planner": (
        "You judge the PLANNER step of a multi-agent workflow.\n"
        "1.0 means: the next-step plan is concrete, advances toward the\n"
        "answer, references the right memory/history, and emits a valid\n"
        "TOOL:/ARGS: directive when a tool would help (or 'none' when it\n"
        "would not).\n"
        "0.0 means: the plan is vague, off-topic, repeats prior loops, or\n"
        "asks for the wrong tool / malformed arguments.\n"
    ),
    "Tool": (
        "You judge the TOOL step of a multi-agent workflow.\n"
        "1.0 means: the tool was invoked correctly given the planner's\n"
        "directive, returned a non-empty result that is useful for the\n"
        "executor, and did not silently fail.\n"
        "0.0 means: the tool errored, returned empty/garbage, or returned\n"
        "a plausible-looking but obviously incorrect result.\n"
        "If the planner explicitly chose TOOL: none and that was the right\n"
        "call, quality is 1.0.\n"
    ),
    "Executor": (
        "You judge the EXECUTOR step of a multi-agent workflow.\n"
        "1.0 means: the reasoning scratchpad uses the plan and tool output\n"
        "faithfully, makes one concrete intermediate conclusion, and stays\n"
        "consistent with prior memory.\n"
        "0.0 means: the reasoning is incoherent, ignores the tool result,\n"
        "hallucinates facts, or fails to produce any intermediate\n"
        "conclusion.\n"
    ),
    "Parser": (
        "You judge the PARSER step of a multi-agent workflow.\n"
        "1.0 means: the parser emitted strict JSON with a sensible\n"
        "candidate_answer, faithful evidence list, and a calibrated\n"
        "confidence given the scratchpad.\n"
        "0.0 means: invalid JSON, missing candidate_answer, fabricated\n"
        "evidence, or confidence wildly mismatched with the scratchpad.\n"
    ),
    "MemoryUpdate": (
        "You judge the MEMORY UPDATE step of a multi-agent workflow.\n"
        "1.0 means: the updated memory is a valid JSON dict, preserves\n"
        "stable facts, drops contradicted ones, stays compact, and reflects\n"
        "the new parsed result faithfully.\n"
        "0.0 means: the memory is malformed, lost stable facts, kept\n"
        "contradicted ones, exploded in size, or did not change when it\n"
        "should have.\n"
    ),
}


JUDGE_INSTRUCTION = (
    "You are a strict, calibrated judge.\n"
    "Return ONLY JSON of the form:\n"
    "  {\"quality\": <float in [0.0, 1.0]>, \"reason\": \"<<=20 words>\"}\n"
    "Be discriminating: most healthy steps should land in [0.7, 1.0]; clear\n"
    "but recoverable issues in [0.4, 0.7); severe failures in [0.0, 0.4).\n"
    "Do not add commentary, markdown, or trailing text."
)


_JUDGE_CACHE: Dict[str, Dict[str, float]] = {}


def _cache_key(model_name: str, module_name: str, payload: str) -> str:
    h = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"{model_name}:{module_name}:{h}"


def _judge_once(judge: LLMClient,
                module_name: str,
                payload: str) -> Dict[str, float]:
    key = _cache_key(judge.spec.model, module_name, payload)
    if key in _JUDGE_CACHE:
        return _JUDGE_CACHE[key]

    rubric = RUBRICS[module_name]
    system = f"{JUDGE_INSTRUCTION}\n\nRUBRIC:\n{rubric}"
    try:
        raw = judge.chat(system, payload)
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            result = {"quality": 0.5, "reason": "no JSON"}
        else:
            obj = json.loads(m.group(0))
            q = float(obj.get("quality", 0.5))
            q = max(0.0, min(1.0, q))
            result = {"quality": q, "reason": str(obj.get("reason", ""))[:200]}
    except Exception as exc:
        # On judge failure we return a neutral score and surface the
        # reason in the trace, so this single bad judge call does not
        # contaminate downstream CUSUM with a spurious spike.
        result = {"quality": 0.5, "reason": f"judge_error: {exc}"}
    _JUDGE_CACHE[key] = result
    return result


def _build_payload(module_name: str,
                   module_out: ModuleOutput,
                   state: LoopState) -> str:
    """Compact, deterministic payload for caching + judging."""
    prior = state.history[-1] if state.history else {}
    payload = {
        "question": state.question[:600],
        "loop": state.loop_index + 1,
        "n_loops": state.n_loops,
        "memory": state.memory,
        "prior_snapshot": prior.get("snapshot", "")[:600],
        "module": module_name,
        "module_output": module_out.text[:1600],
        "module_artifact": _short_artifact(module_out.artifact),
        "module_diagnostics": module_out.diagnostics,
    }
    return json.dumps(payload, default=str, ensure_ascii=False)


def _short_artifact(artifact: Dict[str, Any]) -> Dict[str, Any]:
    """Keep the judge payload bounded — drop huge tool outputs."""
    out: Dict[str, Any] = {}
    for k, v in (artifact or {}).items():
        if isinstance(v, str):
            out[k] = v[:600]
        elif isinstance(v, dict):
            out[k] = {kk: (vv[:300] if isinstance(vv, str) else vv)
                      for kk, vv in v.items()}
        elif isinstance(v, list):
            out[k] = v[:5]
        else:
            out[k] = v
    return out


def score_module(module_name: str,
                 module_out: ModuleOutput,
                 state: LoopState,
                 judge: Optional[LLMClient] = None,
                 judge_weight: float = 1.0) -> Dict[str, float]:
    """Compute r_{s,i} via LLM-as-a-judge only.

    Returns a dict with keys:
        quality : float in [0,1]   raw judge quality
        score   : float in [0,1]   degradation = (1 - quality)
        reason  : short string from the judge
        rule    : 0.0              (kept for backward compat with traces)

    ``judge_weight`` is accepted for backward compatibility but no longer
    scales the result — the score is always (1 - quality). The flag is
    retained so configs from older runs keep loading.
    """
    if judge is None:
        # No judge configured -> neutral score. We DO NOT fall back to
        # rule signals: that would silently change the meaning of r
        # mid-experiment. Instead we surface the situation loudly.
        return {
            "quality": float("nan"),
            "score": 0.5,
            "reason": "no_judge_configured",
            "rule": 0.0,
        }

    payload = _build_payload(module_name, module_out, state)
    result = _judge_once(judge, module_name, payload)
    quality = float(result["quality"])
    return {
        "quality": quality,
        "score": 1.0 - quality,
        "reason": result.get("reason", ""),
        "rule": 0.0,
    }
