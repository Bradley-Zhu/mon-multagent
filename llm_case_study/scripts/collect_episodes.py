#!/usr/bin/env python
"""Run the fixed 5-loop workflow over N items and write r.npy / y.npy / meta.json.

Usage:
    python scripts/collect_episodes.py --config configs/math500_inctrl.yaml \
        --output-dir outputs/math500/in_control --n 60
"""

import argparse
import os
import sys

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from llm_agent_flow import datasets as ds_module
from llm_agent_flow.config import (
    FlowConfig,
    MODULE_NAMES,
    ModelSpec,
    ModuleConfig,
    PerturbationConfig,
    ModelSwap,
    ToolFail,
    PromptChange,
)
from llm_agent_flow.runner import collect_episodes


def _model_spec(d):
    if d is None:
        return ModelSpec()
    return ModelSpec(**d)


def _flow_cfg(d):
    prompt_dir = d.get("prompt_dir", "prompts")
    default_model = _model_spec(d.get("default_model"))
    modules = {}
    overrides = d.get("modules", {})
    for name in MODULE_NAMES:
        m_over = overrides.get(name, {})
        prompt_path = m_over.get(
            "system_prompt_path",
            os.path.join(prompt_dir, f"{name.lower()}.txt"),
        )
        model = _model_spec(m_over.get("model")) if m_over.get("model") else default_model
        modules[name] = ModuleConfig(model=model,
                                     system_prompt_path=prompt_path,
                                     score_weight=float(m_over.get("score_weight", 1.0)))
    return FlowConfig(
        n_loops=int(d.get("n_loops", 5)),
        modules=modules,
        tools_enabled=list(d.get("tools_enabled", ["calculator", "python_exec", "web_search"])),
        max_tool_calls_per_loop=int(d.get("max_tool_calls_per_loop", 1)),
        seed=int(d.get("seed", 0)),
    )


def _perturb_cfg(d):
    if not d:
        return None
    swaps = [ModelSwap(module=s["module"], new_model=_model_spec(s.get("new_model")))
             for s in d.get("model_swaps", [])]
    tool_fails = [ToolFail(failure_mode=t.get("failure_mode", "error"),
                           affected_tools=list(t.get("affected_tools", ["python_exec"])),
                           affected_loops=t.get("affected_loops"))
                  for t in d.get("tool_fails", [])]
    prompts = [PromptChange(module=p["module"], new_prompt_path=p["new_prompt_path"])
               for p in d.get("prompt_changes", [])]
    return PerturbationConfig(
        tau=int(d.get("tau", 0)),
        shift_magnitude=float(d.get("shift_magnitude", 1.0)),
        model_swaps=swaps,
        tool_fails=tool_fails,
        prompt_changes=prompts,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args()

    with open(args.config, "r") as h:
        cfg = yaml.safe_load(h)

    dataset_name = cfg["dataset"]["name"]
    dataset_kwargs = dict(cfg["dataset"].get("kwargs", {}))
    if args.n is not None:
        dataset_kwargs["n"] = args.n
    items = ds_module.load(dataset_name, **dataset_kwargs)

    flow_cfg = _flow_cfg(cfg.get("flow", {}))
    perturb = _perturb_cfg(cfg.get("perturbation"))
    judge_spec = _model_spec(cfg.get("judge")) if cfg.get("judge") else None

    out = collect_episodes(
        items=items,
        base_cfg=flow_cfg,
        perturb=perturb,
        output_dir=args.output_dir,
        scenario=cfg.get("scenario", "in_control"),
        judge_spec=judge_spec,
        judge_weight=float(cfg.get("judge_weight", 1.0)),
    )
    print(f"wrote arrays to {args.output_dir}")
    print(f"  r.shape = {out['r'].shape}")
    print(f"  y mean  = {float(out['y'].mean()):.3f}")


if __name__ == "__main__":
    main()
