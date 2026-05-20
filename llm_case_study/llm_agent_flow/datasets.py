"""Dataset loaders for the LLM case study.

Each loader returns a list of dicts:
    {"qid": str, "question": str, "gold": Any, "type": str, "meta": dict}

``type`` is one of: math, qa, agent_task, multi_hop_qa.
The grading helpers in this module map ``(prediction, gold, type)`` to a
scalar y in [0, 1] (or a continuous negative-cost when configured).
"""

import hashlib
import os
import random
import re
import string
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _from_hf(dataset_name: str, split: str, take: int,
             question_field: str, gold_field: str,
             qid_field: Optional[str] = None,
             type_label: str = "qa",
             extra_fields: Optional[List[str]] = None,
             config: Optional[str] = None,
             seed: int = 0) -> List[Dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset(dataset_name, name=config, split=split) if config else \
        load_dataset(dataset_name, split=split)
    n = len(ds)
    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)
    indices = indices[:take]
    out: List[Dict[str, Any]] = []
    for k, i in enumerate(indices):
        row = ds[int(i)]
        qid = str(row.get(qid_field) if qid_field else f"{dataset_name}-{i}")
        out.append({
            "qid": qid,
            "question": str(row[question_field]),
            "gold": row[gold_field],
            "type": type_label,
            "meta": {f: row.get(f) for f in (extra_fields or [])},
        })
    return out


def load_math500(n: int = 100, seed: int = 0) -> List[Dict[str, Any]]:
    return _from_hf(
        "HuggingFaceH4/MATH-500",
        split="test",
        take=n,
        question_field="problem",
        gold_field="answer",
        type_label="math",
        extra_fields=["subject", "level"],
        seed=seed,
    )


def load_aime25(n: int = 30, seed: int = 0) -> List[Dict[str, Any]]:
    return _from_hf(
        "Maxwell-Jia/AIME_2025",
        split="train",
        take=n,
        question_field="problem",
        gold_field="answer",
        type_label="math",
        seed=seed,
    )


def load_gaia(n: int = 50, seed: int = 0, level: Optional[int] = None) -> List[Dict[str, Any]]:
    rows = _from_hf(
        "gaia-benchmark/GAIA",
        split="validation",
        take=n if level is None else n * 4,   # over-sample then filter
        question_field="Question",
        gold_field="Final answer",
        qid_field="task_id",
        type_label="agent_task",
        extra_fields=["Level", "Annotator Metadata"],
        config="2023_all",
        seed=seed,
    )
    if level is not None:
        rows = [r for r in rows if int(r["meta"].get("Level", -1)) == int(level)][:n]
    return rows


def load_assistant_bench(n: int = 50, seed: int = 0) -> List[Dict[str, Any]]:
    return _from_hf(
        "AssistantBench/AssistantBench",
        split="validation",
        take=n,
        question_field="task",
        gold_field="answer",
        qid_field="id",
        type_label="agent_task",
        extra_fields=["difficulty", "explanation"],
        seed=seed,
    )


def load_wikimqa(n: int = 100, seed: int = 0) -> List[Dict[str, Any]]:
    # 2WikiMultihopQA on HuggingFace
    rows = _from_hf(
        "voidful/2WikiMultihopQA",
        split="validation",
        take=n,
        question_field="question",
        gold_field="answer",
        qid_field="_id",
        type_label="multi_hop_qa",
        extra_fields=["context", "supporting_facts"],
        seed=seed,
    )
    return rows


def load_livecodebench_v6(n: int = 60, seed: int = 0,
                          release: str = "release_v6") -> List[Dict[str, Any]]:
    """LiveCodeBench v6 (LCB-v6) — Python code generation under contamination control.

    HF dataset: ``livecodebench/code_generation_lite``, config ``release_v6``.
    The dataset is gated; run ``huggingface-cli login`` once.

    The ``gold`` field is a JSON-encoded list of test cases (input/output
    pairs). At grading time we execute the candidate code against those
    test cases via ``python_exec`` with a per-case timeout. See
    ``grade_livecodebench`` below.
    """
    from datasets import load_dataset
    import json as _json
    import random as _random

    ds = load_dataset("livecodebench/code_generation_lite",
                      name=release, split="test")
    rng = _random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    indices = indices[:n]
    out: List[Dict[str, Any]] = []
    for i in indices:
        row = ds[int(i)]
        # public + private test cases are JSON-encoded strings on disk
        try:
            public = _json.loads(row.get("public_test_cases") or "[]")
        except Exception:
            public = []
        try:
            private = _json.loads(row.get("private_test_cases") or "[]")
        except Exception:
            private = []
        out.append({
            "qid": str(row.get("question_id") or f"lcb-{i}"),
            "question": (
                f"{row.get('question_title','')}\n\n{row.get('question_content','')}"
                f"\n\nStarter code:\n{row.get('starter_code','') or '(none)'}"
            ),
            "gold": {"public": public, "private": private,
                     "starter_code": row.get("starter_code", "")},
            "type": "code",
            "meta": {
                "platform":     row.get("platform"),
                "difficulty":   row.get("difficulty"),
                "contest_date": str(row.get("contest_date", "")),
                "contest_id":   row.get("contest_id"),
            },
        })
    return out


REGISTRY = {
    "math500":             load_math500,
    "aime25":              load_aime25,
    "gaia":                load_gaia,
    "assistant_bench":     load_assistant_bench,
    "wikimqa":             load_wikimqa,
    "livecodebench_v6":    load_livecodebench_v6,
}


def load(name: str, **kwargs) -> List[Dict[str, Any]]:
    if name not in REGISTRY:
        raise ValueError(f"unknown dataset: {name}")
    return REGISTRY[name](**kwargs)


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------

_PUNCT = set(string.punctuation)


def _norm(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = "".join(ch for ch in s if ch not in _PUNCT)
    return s


def _math_correct(pred: str, gold: Any) -> float:
    p = _norm(str(pred))
    g = _norm(str(gold))
    if not p:
        return 0.0
    if p == g:
        return 1.0
    # Try numeric equality
    try:
        return float(abs(float(p) - float(g)) < 1e-6)
    except Exception:
        pass
    # Try sympy equivalence (boxed answers, fractions, sqrt, etc.)
    try:
        import sympy
        from sympy.parsing.latex import parse_latex
        for parser in (parse_latex, sympy.sympify):
            try:
                lhs = parser(str(pred).replace("$", "").strip())
                rhs = parser(str(gold).replace("$", "").strip())
                if sympy.simplify(lhs - rhs) == 0:
                    return 1.0
            except Exception:
                continue
    except Exception:
        pass
    return 0.0


def _string_match(pred: str, gold: Any) -> float:
    if isinstance(gold, list):
        return max(_string_match(pred, g) for g in gold) if gold else 0.0
    return float(_norm(str(pred)) == _norm(str(gold)))


_CODE_FENCE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.S)


def _extract_code(text: str) -> str:
    """Pull a Python code block out of a free-form Parser candidate_answer."""
    m = _CODE_FENCE.search(text or "")
    if m:
        return m.group(1).strip()
    # No fences — assume the whole answer is code.
    return (text or "").strip()


def _run_one_case(code: str, stdin: str, expected: str,
                  timeout: float = 6.0) -> bool:
    import subprocess
    import sys as _sys
    try:
        proc = subprocess.run(
            [_sys.executable, "-I", "-c", code],
            input=stdin, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False
    if proc.returncode != 0:
        return False
    return _norm(proc.stdout) == _norm(expected)


def _code_correct(prediction: str, gold: Dict[str, Any],
                  max_cases: int = 10, timeout: float = 6.0) -> float:
    """Run extracted code against (at most ``max_cases``) test cases.

    Returns fraction of cases passed in [0,1]. Uses private cases when
    available, otherwise public.
    """
    cases = list(gold.get("private") or []) or list(gold.get("public") or [])
    if not cases:
        return 0.0
    cases = cases[:max_cases]
    code = _extract_code(prediction)
    if not code:
        return 0.0
    n_pass = 0
    for case in cases:
        stdin = str(case.get("input", ""))
        expected = str(case.get("output", ""))
        if _run_one_case(code, stdin, expected, timeout=timeout):
            n_pass += 1
    return float(n_pass) / float(len(cases))


def grade(prediction: str, item: Dict[str, Any]) -> float:
    t = item.get("type", "qa")
    if t == "math":
        return _math_correct(prediction, item["gold"])
    if t == "code":
        return _code_correct(prediction, item["gold"])
    if t in ("qa", "multi_hop_qa", "agent_task"):
        return _string_match(prediction, item["gold"])
    return 0.0
