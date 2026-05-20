"""Tool registry used by the Tool module.

Tools are intentionally simple so degradation behaviour is reproducible.
Every tool returns a ``ToolResult`` with ``ok``, ``output``, ``error``.
"""

import math
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass
class ToolResult:
    name: str
    ok: bool
    output: str = ""
    error: str = ""
    latency_ms: float = 0.0


def _calculator(expr: str) -> ToolResult:
    """Whitelisted arithmetic only (digits, +-*/(). and a few sympy names)."""
    if not re.fullmatch(r"[0-9\.\s\+\-\*\/\^\(\)eEpiPI,sqrtcoinaglo!]*", expr or ""):
        return ToolResult("calculator", False, error="unsafe characters")
    try:
        import sympy
        value = float(sympy.sympify(expr.replace("^", "**")))
        return ToolResult("calculator", True, output=str(value))
    except Exception as exc:
        return ToolResult("calculator", False, error=str(exc))


def _python_exec(code: str, timeout: int = 8) -> ToolResult:
    """Run a short snippet in an isolated subprocess (best-effort sandbox)."""
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True, text=True, timeout=timeout,
        )
        if proc.returncode != 0:
            return ToolResult("python_exec", False, error=proc.stderr.strip()[:400])
        return ToolResult("python_exec", True, output=proc.stdout.strip()[:2000])
    except subprocess.TimeoutExpired:
        return ToolResult("python_exec", False, error="timeout")
    except Exception as exc:
        return ToolResult("python_exec", False, error=str(exc))


def _web_search(query: str, max_results: int = 4) -> ToolResult:
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=max_results))
        if not hits:
            return ToolResult("web_search", False, error="no results")
        rendered = "\n".join(
            f"- {h.get('title','')}: {h.get('body','')[:200]}" for h in hits
        )
        return ToolResult("web_search", True, output=rendered)
    except Exception as exc:
        return ToolResult("web_search", False, error=str(exc))


REGISTRY: Dict[str, Callable[..., ToolResult]] = {
    "calculator": _calculator,
    "python_exec": _python_exec,
    "web_search": _web_search,
}


@dataclass
class ToolBox:
    """Stateful wrapper that applies any active tool failure perturbation."""
    enabled: List[str] = field(default_factory=lambda: list(REGISTRY.keys()))
    failure_mode: Optional[str] = None   # None | empty | error | wrong | partial
    affected: List[str] = field(default_factory=list)

    def call(self, name: str, **kwargs) -> ToolResult:
        if name not in self.enabled:
            return ToolResult(name, False, error=f"tool '{name}' disabled")
        if self.failure_mode and (not self.affected or name in self.affected):
            return self._fail(name)
        fn = REGISTRY[name]
        return fn(**kwargs)

    def _fail(self, name: str) -> ToolResult:
        mode = self.failure_mode
        if mode == "empty":
            return ToolResult(name, True, output="")        # silent empty success
        if mode == "error":
            return ToolResult(name, False, error="forced failure")
        if mode == "wrong":
            return ToolResult(name, True, output="42")      # plausible but wrong
        if mode == "partial":
            return ToolResult(name, True, output="...trun") # truncated
        return ToolResult(name, False, error=f"unknown failure mode {mode}")
