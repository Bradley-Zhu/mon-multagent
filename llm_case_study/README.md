# Agent Monitor — LLM Multi-Agent Case Study for GLTR Phase-Profile CUSUM

A controlled LLM multi-agent workflow that produces the
`(r[n, s, i], y[n])` data the **Graph-Local Top-R Phase-Profile CUSUM
(GLTR-CUSUM)** monitor expects.

The monitor side lives in
[`Bradley-Zhu/mon-multagent`](https://github.com/Bradley-Zhu/mon-multagent).
This repo is the **LLM-agent side**: a fixed-graph 5-loop Magentic-One-style
agentic flow, controlled degradations, and the glue scripts that feed the
collected episodes into the GLTR monitor.

Full method description (in-control phase-profile model, agent-phase
surprise scores, graph-local Top-R aggregation, final-reward
incorporation, CUSUM accumulation) is in `MultiAgent_Monitor.pdf`
(Sections 3–5).

---

## 0. Decision points for Rongbo

Before any large run, please commit to a value for each of these — they
change cost and the resulting paper claims much more than they change
the implementation. Defaults are what is wired in `configs/*.yaml`
today; alternatives are listed so the choice is explicit.

> ### 📌 0.0 ACTION REQUIRED — supply real error patterns for the degraded prompts
>
> The `prompt_change` perturbation needs **two** degraded system
> prompts to be realistic:
>
> - `prompts/planner_degraded.txt`
> - `prompts/parser_degraded.txt`
>
> Both files currently contain a deliberately under-specified
> placeholder so the pipeline runs end-to-end, but for the paper they
> need to reflect **a real production failure mode**. Each file has a
> top comment listing four candidate patterns we have anecdotally
> heard about (vendor safety preamble bloat, dropped TOOL: contract,
> vague localisation rewrite, JSON-mode regression, etc.).
>
> **Please pick one pattern per module (or describe a new one you've
> actually seen) and replace the file contents with the corresponding
> degraded system prompt.** Keep the same role/structure as the healthy
> prompt — only the *content* should drift. This is the single change
> that most affects whether the `prompt_change` results in the paper
> are convincing or just toy.
>
> If you can supply additional pairs (e.g. an Executor degraded
> variant, a MemoryUpdate degraded variant), please drop them in
> `prompts/<module>_degraded_v2.txt`, etc., and we'll add them to the
> sweep.

### 0.1 Which **worker model**? (the LLM each module calls)
| Default | `openai / gpt-4o-mini` |
|---------|------------------------|
| Strong closed (OpenAI) | `gpt-4o`, `gpt-4.1` |
| Strong closed (Anthropic) | `claude-3.5-sonnet`, `claude-sonnet-4-6`, `claude-opus-4-7` |
| Strong closed (Google) | `gemini-2.0-flash`, `gemini-2.5-pro` |
| Strong open-weight, **hosted** (Together) | `meta-llama/Llama-3.3-70B-Instruct-Turbo`, `Qwen/Qwen2.5-72B-Instruct-Turbo` |
| Strong open-weight, **self-hosted** (vLLM / Ollama / SGLang) | anything you load locally — set `provider: vllm` and a `base_url` |
| For the `backend_swap` perturbation (the "worse" model) | `gpt-3.5-turbo`, `gpt-4o-mini` (when worker is gpt-4o), `Llama-3.1-8B-Instruct`, `gemini-1.5-flash` |

Self-hosted snippet for the yaml:

```yaml
default_model:
  provider: vllm           # or: ollama, openai_compat
  model: meta-llama/Llama-3.1-70B-Instruct
  base_url: http://my-gpu-box:8000/v1
  api_key_env: VLLM_API_KEY   # often unset on a private box; "EMPTY" auto-fills
```

Trade-off: weaker workers give noisier `r` but stronger contrast under
perturbation; stronger workers give cleaner Phase-I model but smaller
detection signal. Suggestion: pick **one** worker for both Phase I and
Phase II, and let perturbation be the only change.

### 0.2 Which **judge model**? (the unified LLM-as-a-judge for all r entries)
| Default | `openai / gpt-4o-mini` |
|---------|------------------------|
| Recommended for the paper | A **different family** from the worker, e.g. `claude-sonnet-4-6`, `claude-3.5-sonnet`, or `gemini-2.5-pro` |
| Cheap alternative | `gpt-4o-mini` while developing, swap to a stronger judge only for the final figures |
| Reproducibility-first | A pinned self-hosted open-weight judge (e.g. `Llama-3.3-70B-Instruct` via vLLM) — judge weights are versionable |

**Why a different family**: when worker and judge share a backbone the
judge gives systematically inflated quality to its own dialect, which
both shrinks Phase-I variance (false-alarm rate goes up) and shrinks
post-change surprise (detection delay goes up). The two effects do not
cancel.

### 0.3 How many **loops `S`** per episode?
| Default | `5` |
|---------|-----|
| Cheaper, weaker phase signal | `3` |
| Richer phase shape, ~+40% cost | `7` |

The paper framework needs `S` *stable* across episodes (no early
exit) and `S >= 2` (the in-control phase-profile model regresses
`r[:, s, :]` on `r[:, s-1, :]`, so a one-phase setup leaves nothing to
fit). Per-episode LLM cost scales linearly in `S`. Larger `S` makes
phase-specific anomalies more detectable but inflates the total token
budget.

### 0.4 Which **perturbations** to actually run in the paper?
We currently support **3 perturbation types** (`model_swap`,
`tool_fail`, `prompt_change`), and `tool_fail` has 4 sub-modes — see
§5 below. The three types **compose freely** in a single config, which
is how we reproduce the "platform update" / connected-subgraph
scenario (multiple `prompt_changes` listed in one config). Recommended
starter set, covering the four canonical scenarios in
`MultiAgent_Monitor.pdf` §6.2:

| Paper scenario                          | Recipe in this repo                                                                 |
|-----------------------------------------|-------------------------------------------------------------------------------------|
| Local single-agent degradation          | `model_swap` on Planner OR Executor                                                 |
| Sparse phase-specific anomaly           | `tool_fail` (mode = `empty`) on `python_exec`, late loops only                      |
| Propagation / connected-subgraph change | **`prompt_changes` on Planner + Parser** (two entries in the same yaml — see `configs/aime25_combo.yaml`) |
| Performance-mapping shift               | Continuous-reward variant + judge-weight change at τ                                |

If we have time for only **one** perturbation, my recommendation is
`model_swap` on Planner — clean, cheap, and easy to argue
mechanistically.

### 0.4b Which **`tool_fail` mode(s)** to run?

`tool_fail` has four sub-modes — they hit `r` in qualitatively different
ways, and which one Rongbo wants determines what story we can tell.

| `failure_mode`  | What the tool returns                              | Detected by Tool column? | Propagates to Executor/Parser? | Story it tells                                            |
|-----------------|----------------------------------------------------|--------------------------|--------------------------------|-----------------------------------------------------------|
| `error`         | `ok=False`, explicit error message                 | Strongly (obvious failure) | Weakly (downstream sees no data) | Loud failure — almost any monitor catches it. Use as a positive control to confirm pipeline works. |
| `empty`         | `ok=True`, empty output                            | Moderately               | Strongly (downstream silently misled) | **The interesting case** — final reward drops but Tool channel looks fine; needs the joint state+performance monitor to catch. |
| `wrong`         | `ok=True`, plausible but incorrect (`"42"`)        | Weakly                   | Strongly                       | Hardest case — Tool column looks clean, Executor/Parser get poisoned. Tests graph-local propagation detection. |
| `partial`       | `ok=True`, truncated output                        | Weakly                   | Moderately                     | Middle-ground case. Optional unless you want a fourth ablation row. |

Recommended set:
- **Required**: `error` (positive control) + `empty` (the canonical
  case for the paper's motivation).
- **Strongly suggested**: add `wrong` — this is the perturbation that
  most clearly demonstrates the value of the graph-local Top-R scan
  versus a global profile baseline.
- **Optional**: `partial` — drop it unless space permits.

Rongbo: please confirm which subset you want before we start the
multi-seed sweeps. They are all the same cost per episode.

### 0.5 Which **dataset(s)**?
| Dataset             | Type             | Size used (suggest)     | Notes                                                                                  |
|---------------------|------------------|-------------------------|----------------------------------------------------------------------------------------|
| `math500`           | math             | 60 + 120 (Phase I + II) | Cheapest, cleanest binary y, my recommendation as primary                              |
| `aime25`            | math (hard)      | 30 + 30                 | Very small; combine with math500 for length                                            |
| `wikimqa`           | multi-hop QA     | 100 + 120               | Tests retrieval / planner more than executor                                           |
| `gaia`              | agent task       | 30 + 60 (level=1)       | Gated on HF; high cost; level-1 is tractable                                           |
| `assistant_bench`   | agent task       | 40 + 60                 | Gated on HF; web-tooling heavy                                                         |
| `livecodebench_v6`  | code generation  | 40 + 80                 | Gated on HF; grading runs extracted code against private test cases (subprocess+timeout); good stress test for Executor and Tool channels |

Suggestion: **lock to `math500` for the headline result**, add `wikimqa`
as a robustness check, leave GAIA / AssistantBench for the appendix.
**`livecodebench_v6` is a strong second headline** for the paper — it
isolates Executor/Tool degradation more cleanly than QA datasets because
the y signal is test-case pass rate, not string match.

**Code grading details** (`livecodebench_v6` only):
- Parser's `candidate_answer` is treated as code (extracted from a
  ```python fence if present, otherwise the whole string).
- Up to `max_cases = 10` test cases per problem are run via
  `python -I -c <code>` with `timeout = 6s` per case.
- `y[n] = (# cases passed) / (# cases tried)` — already in `[0, 1]`,
  fits the Gaussian residual setup with `λ_y > 0`.
- Private test cases are used when available, else public.

### 0.6 **Change-point `τ`** and **multi-seed**
- Default `τ = 40` for Phase II runs of length 120 (≈ 1:2 in-control vs
  out-of-control).
- Run each (dataset, perturbation) tuple under **≥ 3 seeds** for the
  paper. Seeds shuffle dataset order — they do *not* change which
  questions appear, so cost stays bounded.

### 0.7 **`top_R`** and **`λ_y`** (monitor-side knobs)
| Knob       | Default | Suggested sweep                                |
|------------|---------|------------------------------------------------|
| `top_R`    | 2       | `{1, 2, 3, 4}` — small grid is enough         |
| `λ_y`      | 1.0     | `{0.0, 0.5, 1.0, 2.0}` — 0 is the state-only ablation |
| `k_ref`    | 0.5     | Leave fixed unless ARL drifts                 |
| `bootstrap_runs` | 200 | Bump to 500 only for the final threshold      |

---

## 1. How `r[n, s, i]` is computed — unified LLM-as-a-judge

Every intermediate score `r[n, s, i]` is produced by a single judge
LLM, called once per (episode, loop, module). The score is

```
r[n, s, i] = 1 - quality
```

where `quality ∈ [0, 1]` is what the judge returns.

The judge uses a single instruction frame, plus a **module-specific
rubric** that defines what "good" means for that module. The five
rubrics are in `llm_agent_flow/scoring.py::RUBRICS`:

| Module        | What the rubric scores                                              |
|---------------|---------------------------------------------------------------------|
| Planner       | concrete next step; correct TOOL/ARGS directive; uses memory       |
| Tool          | tool was invoked correctly; result is non-empty and useful         |
| Executor      | scratchpad uses tool result faithfully; ends in one conclusion     |
| Parser        | strict JSON; sensible candidate_answer; calibrated confidence      |
| MemoryUpdate  | valid JSON memory; keeps stable facts; drops contradicted ones     |

Judge calls are cached by `(judge_model, module, sha1(payload))`, so
re-running the workflow without changing prompts will only hit the
judge for new payloads.

Rule-based diagnostics (e.g. "did `json.loads` succeed?") are still
recorded in `trace.jsonl` for interpretability, but they are **not**
added into `r` — `r` is judge-only by design (see "Decision 0.2" for
why this matters).

`y[n]` is computed separately by `datasets.grade(prediction, item)` —
exact-match / sympy-equivalence for math, string match for QA.

---

## 2. Workflow (the directed graph the monitor sees)

A single fixed Magentic-One-inspired loop with **5 modules**:

```
Planner -> Tool -> Executor -> Parser -> MemoryUpdate
                                              |
                                              +-----> back to Planner
```

That gives the monitor a static directed graph over `K = 5` agents:

```python
DEFAULT_AGENT_GRAPH = [
    ("Planner",      "Tool"),
    ("Tool",         "Executor"),
    ("Executor",     "Parser"),
    ("Parser",       "MemoryUpdate"),
    ("MemoryUpdate", "Planner"),   # feedback edge across loops
]
```

Every episode runs **exactly `S` loops** (`S = 5` by default). **No
early exit.** After the last loop the Parser's most recent
`candidate_answer` is taken as the final answer, so the monitor always
sees a stable `(S, K)` phase profile shape per episode.

---

## 3. Repository layout

```
agent_monitor/
├── README.md                          this file
├── MultiAgent_Monitor.pdf             paper draft
├── requirements.txt
├── llm_agent_flow/                    LLM case-study library
│   ├── __init__.py
│   ├── config.py                      FlowConfig, PerturbationConfig, DEFAULT_AGENT_GRAPH
│   ├── llm_backends.py                OpenAI / Anthropic / Together client wrappers
│   ├── tools.py                       calculator, python_exec, web_search + failure injection
│   ├── agents.py                      Planner / Tool / Executor / Parser / MemoryUpdate
│   ├── scoring.py                     unified LLM-as-a-judge (5 rubrics)
│   ├── perturbations.py               change-point + 4 perturbation engines
│   ├── workflow.py                    fixed S-loop runner (no early exit)
│   ├── runner.py                      collect_episodes -> r.npy, y.npy, meta.json
│   └── datasets.py                    math500, AIME25, GAIA, AssistantBench, WikiMQA
├── prompts/                           system prompts (one file per module + degraded variants)
├── configs/                           experiment configs (one yaml per scenario)
├── scripts/
│   ├── collect_episodes.py            run the workflow, dump per-setting episode arrays
│   └── run_monitor.py                 feed arrays into GLTR-CUSUM, write metrics/plots
└── outputs/                           generated, git-ignored
```

---

## 4. Setup

This code ships as the `llm_case_study/` subdirectory of
`Bradley-Zhu/mon-multagent`. Clone the repo, then operate inside this
subdir:

```bash
git clone https://github.com/Bradley-Zhu/mon-multagent.git
cd mon-multagent/llm_case_study

# 1. Python env
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt          # LLM-side deps
pip install -r ../requirements.txt       # monitor-side deps

# 2. The monitor lives in the parent repo at ../src/.
#    scripts/run_monitor.py picks this up automatically;
#    set MON_MULTAGENT_ROOT only if you have it cloned elsewhere.

# 3. LLM provider keys (whatever you use)
export OPENAI_API_KEY=...        # for gpt-4o-mini / gpt-3.5-turbo
export ANTHROPIC_API_KEY=...     # optional, recommended for judge
export TOGETHER_API_KEY=...      # optional (hosted open-weight models)
export GOOGLE_API_KEY=...        # optional, for Gemini

# 3b. Self-hosted open-weight models (vLLM example)
#     start a server on the GPU box:
#       python -m vllm.entrypoints.openai.api_server \
#           --model meta-llama/Llama-3.3-70B-Instruct \
#           --port 8000
#     then in the yaml: provider: vllm  base_url: http://that-box:8000/v1
#     (Ollama and SGLang work the same way; see Decision 0.1.)

# 4. HuggingFace login (only needed for GAIA / AssistantBench)
huggingface-cli login
```

---

## 5. Supported perturbations (**3 types**, composable)

All gated by a single `tau` in the config: episodes with index `< tau`
are in-control, episodes with index `>= tau` are out-of-control.

| # | Type             | Knobs                                                                                              | Modules / phases hit                              | Example config                            |
|---|------------------|----------------------------------------------------------------------------------------------------|----------------------------------------------------|-------------------------------------------|
| 1 | `model_swap`     | `module` (any of P/T/E/Pa/M), `new_model` (provider+model)                                         | Module-specific in `r[:, :, i]`                    | `configs/math500_backend_swap.yaml`       |
| 2 | `tool_fail`      | `failure_mode` ∈ {`empty`, `error`, `wrong`, `partial`} **← Rongbo to pick subset, §0.4b**; `affected_tools`; `affected_loops` (None = every loop) | Sparse phase-specific on Tool column              | `configs/gaia_tool_fail.yaml`             |
| 3 | `prompt_change`  | `module`, `new_prompt_path`                                                                        | Module-specific in `r[:, :, i]` (semantic drift)   | `configs/wikimqa_prompt_change.yaml`      |

### 5a. Composition is first-class

Every perturbation entry is a list — list two `prompt_changes` in one
config and you get a connected-subgraph anomaly; add a `tool_fail` on
top and you get a connected-subgraph anomaly **with** a Tool-column
spike. The change-point `tau` is shared. The previous "system_update"
type was just syntactic sugar for "multiple prompt_changes in one
config" and has been removed in favour of writing the list directly.

Example `configs/aime25_combo.yaml`:

```yaml
perturbation:
  tau: 30
  prompt_changes:
    - module: Planner
      new_prompt_path: prompts/planner_degraded.txt
    - module: Parser
      new_prompt_path: prompts/parser_degraded.txt
  tool_fails:
    - failure_mode: empty
      affected_tools: [python_exec]
      affected_loops: [3, 4, 5]
```

### 5b. Concrete recipes count

- `model_swap`: 1 type × 5 modules × N target models. Practical set:
  ≈ 5 recipes (one per module).
- `tool_fail`: 1 type × 4 modes × 3 tool choices × {all loops, late only} ≈
  24 recipes. Practical set: 3 (`empty`, `error`, `wrong` on `python_exec`).
- `prompt_change`: 1 type × 5 modules × M degraded prompts. Practical set:
  2 single-module + N composition recipes.

Plus all pairwise compositions across the three types. **≥ 10
paper-defensible recipes** without adding new perturbation types.

---

## 6. Quick launch — full Math500 sanity run

```bash
# (a) Phase I: in-control episodes (no perturbation).
python scripts/collect_episodes.py \
    --config configs/math500_inctrl.yaml \
    --output-dir outputs/math500/in_control

# (b) Phase II: backend-swap on the Planner at episode 40.
python scripts/collect_episodes.py \
    --config configs/math500_backend_swap.yaml \
    --output-dir outputs/math500/backend_swap

# (c) Merge them so the monitor sees one long episode stream.
python -c "
import numpy as np, json, os
p1 = 'outputs/math500/in_control'
p2 = 'outputs/math500/backend_swap'
out = 'outputs/math500/merged'
os.makedirs(out, exist_ok=True)
r = np.concatenate([np.load(f'{p1}/r.npy'), np.load(f'{p2}/r.npy')], axis=0)
y = np.concatenate([np.load(f'{p1}/y.npy'), np.load(f'{p2}/y.npy')], axis=0)
np.save(f'{out}/r.npy', r); np.save(f'{out}/y.npy', y)
m1 = json.load(open(f'{p1}/meta.json')); m2 = json.load(open(f'{p2}/meta.json'))
m1['tau'] = len(np.load(f'{p1}/r.npy'))
m1['n_episodes'] = int(len(r)); m1['scenario'] = m2['scenario']
m1['affected_modules'] = m2['affected_modules']
m1['affected_loops'] = m2.get('affected_loops', [])
m1['qids'] = m1['qids'] + m2['qids']
json.dump(m1, open(f'{out}/meta.json','w'), indent=2)
print('merged', r.shape)
"

# (d) Run GLTR-CUSUM and write metrics/plots.
python scripts/run_monitor.py \
    --episodes-dir outputs/math500/merged \
    --output-dir outputs/math500/monitor \
    --upstream-root /tmp/mon-multagent \
    --top-r 2 --lambda-y 1.0 --k-ref 0.5
```

**Episode-collection outputs** in each `outputs/<dataset>/<scenario>/`:
- `r.npy`, `y.npy`, `meta.json` — the arrays the monitor consumes.
- `trace.jsonl` — one JSON record per (episode, loop, module): score,
  diagnostics, judge reason, output snippet. Single source of truth
  when an alarm looks suspicious.
- `perturb.jsonl` — one record per (episode, loop) where any
  perturbation actually fired. Used to verify `tau` and per-loop
  scoping behaved as intended.

**Monitor outputs** in `outputs/math500/monitor/`:
- `metrics.csv` — one row per method (`GLTR_joint_max`, `GLTR_state_only`,
  `outcome_only`, `global_profile`, `topR_no_graph`,
  `graph_local_full_sum`, `GLTR_sum`, `GLTR_weighted`). See §7b for
  every column.
- `summary.json` — phase split, regions, affected modules + loops.
- `cusum_curves.png` — CUSUM paths with the change-point marker.

**Cost estimate** for `gpt-4o-mini` as both worker and judge, 60+120
episodes, `S=5` loops, one tool call per loop, judge called once per
(loop, module). Per episode: 4 worker calls × 5 loops + 5 judge calls
× 5 loops = 45 LLM calls. Total: 180 × 45 ≈ **8.1k LLM calls ≈ \$3–\$5**.
Swapping the judge to `claude-sonnet-4-6` ≈ **\$15–\$25**. The judge
cache (`scoring.py::_JUDGE_CACHE`) is in-process — re-runs within the
same Python session are free for unchanged payloads, but it does not
persist across processes today.

### 6b. Multi-seed sweep

For paper-quality numbers run each (dataset, scenario) at ≥ 3 seeds.
There is no driver script yet (see §9); the canonical bash loop is:

```bash
for s in 0 1 2; do
  python scripts/collect_episodes.py \
      --config configs/math500_backend_swap.yaml \
      --output-dir outputs/math500/backend_swap/seed_$s \
      --n 120 &
done
wait
```

Then aggregate by running `scripts/run_monitor.py` per seed directory
and averaging `metrics.csv` rows yourself (or wire up the
`summarize_metrics.py` skeleton from `mon-multagent`).

---

## 7. Mapping back to the paper

| Paper symbol                    | What this repo produces                                                      |
|---------------------------------|------------------------------------------------------------------------------|
| Graph `G = (V, E)`, `K = |V|`   | `DEFAULT_AGENT_GRAPH` in `llm_agent_flow/config.py`; `K = 5`                  |
| Number of phases `S`            | `FlowConfig.n_loops`; default `5`                                            |
| `r_{n,s} ∈ R^K`                 | `r.npy` rows from `collect_episodes` (shape `(N, S, K)`), each entry = `1 − judge_quality` |
| `y_n`                           | `y.npy` from `datasets.grade(...)`                                           |
| In-control window               | Episodes with index `< tau`                                                  |
| Agent-phase surprise `q^{(i)}_{n,s}` | `mon-multagent/src/model_fit.py::score_intermediate_surprise`           |
| Graph-local Top-R `G^{GLTR}_n`  | `mon-multagent/src/gltr_monitor.py::compute_method_scores` → `GLTR_state_only` |
| Final-reward surprise `Z^Y_n`   | `compute_method_scores` → `outcome_only`                                     |
| Combined `G_n = G^{GLTR} + λ Z^Y` | `compute_method_scores` → `GLTR_weighted` / `GLTR_joint_max`               |
| CUSUM, alarm time `T`           | `gltr_monitor.cusum_path` + `first_alarm`                                    |
| Suspicious region `Ĉ_n`         | `localization["best_region_idx"]` mapped to module names                     |
| Suspicious agent-phase pairs    | Top-`R` entries of `q_eval[alarm]` (computed by `run_monitor.py`)            |

---

## 7b. Statistics produced by the monitor

`scripts/run_monitor.py` writes one row of `metrics.csv` per scoring
method. The columns cover four levels of evaluation:

### Detection
| Column            | Meaning                                                                    |
|-------------------|----------------------------------------------------------------------------|
| `alarm_index`     | First Phase-II episode at which CUSUM crosses threshold (None if no alarm) |
| `detected`        | `alarm_index >= tau_in_phase2` (true positive)                             |
| `false_alarm`     | `alarm_index < tau_in_phase2`                                              |
| `detection_delay` | `alarm_index − tau_in_phase2` when detected                                |
| `threshold`       | CUSUM threshold from Phase-I bootstrap calibration                         |

### Region-level localization (paper §3, output 2)
| Column                  | Meaning                                                                  |
|-------------------------|--------------------------------------------------------------------------|
| `alarm_region`          | Suspicious connected subgraph at alarm episode                           |
| `localization_hit`      | `region ∩ affected_modules ≠ ∅` — paper's headline localization metric  |
| `localization_jaccard`  | `|region ∩ affected| / |region ∪ affected|` — **capped < 1** whenever the true affected set is not itself one of the candidate regions returned by `default_candidate_regions` (single nodes, edges, ego networks, ≤3-edge directed paths, full graph). E.g. for affected `{Planner, Parser}` in the 5-cycle, the smallest candidate containing both is `ego(MemoryUpdate) = {M, P, Pa}`, so Jaccard tops out at 2/3. Use `localization_hit` as the primary metric and report Jaccard alongside. |

### Agent-phase pair localization (paper §3, output 3)  *— added in this repo*
| Column              | Meaning                                                                      |
|---------------------|------------------------------------------------------------------------------|
| `pair_episode`      | Episode used for the Top-R pair extraction (alarm episode, or `argmax` path) |
| `pair_precision`    | Fraction of Top-R pairs whose (module, loop) is in the true affected set     |
| `pair_recall`       | Fraction of true affected (module, loop) pairs recovered in Top-R            |
| `pair_f1`           | Harmonic mean of the two                                                     |
| `module_precision`  | Same, collapsed to module level (ignores loop)                               |
| `module_recall`     | "                                                                            |
| `module_f1`         | "                                                                            |

Ground-truth pairs are constructed from `meta.affected_modules ×
meta.affected_loops`, both written by `runner.py` at episode-collection
time. `affected_loops` defaults to "all 5 loops" except for `tool_fail`
configs that explicitly list `affected_loops`.

### In-control behaviour (false-alarm side)
| Column                | Meaning                                                                 |
|-----------------------|-------------------------------------------------------------------------|
| `arl0_mean`           | Mean run length until first alarm in bootstrapped Phase-I sequences     |
| `arl0_median`         | Median run length (more robust to censoring)                            |
| `arl0_censor_frac`    | Fraction of bootstrap runs that **never** alarmed within `arl0_run_length` |
| `arl0_run_length`     | Bootstrap sequence length used (CLI: `--arl0-length`, default 500)      |

Interpretation: a higher `arl0_mean` with low censoring is a stricter
threshold; a high `arl0_censor_frac` means the threshold is so high that
in-control sequences essentially never alarm — sweep `target_quantile`
or `k_ref` to land on the desired operating point.

CLI knobs for ARL₀:
```
--arl0-runs 1000      # bootstrap replicates (default)
--arl0-length 500     # length of each in-control sequence
```

### Evidence decomposition (when applicable)
| Column              | Meaning                                                            |
|---------------------|--------------------------------------------------------------------|
| `alarm_G_X`         | Graph-local Top-R state evidence at alarm                          |
| `alarm_G_Y`         | Final-reward surprise evidence at alarm                            |
| `dominant_evidence` | Which channel drove the alarm: `state` / `performance` / `both`    |

Together these give every method one row containing detection,
region-level localization, pair- and module-level localization, ARL₀,
and the state-vs-performance decomposition.

### 7c. Robustness behaviour worth knowing about

- **Episode crash → max-degradation row.** If `run_episode` throws
  (network blip, judge timeout, JSON parse blowup at the LLM layer),
  `runner.py` catches the exception and writes `r[n,:,:] = 3.0`,
  `y[n] = 0`, plus a `{"error": ...}` entry in `trace.jsonl`. This
  keeps the episode stream the right length so the monitor doesn't
  silently re-align Phase I vs Phase II.
- **Judge no-JSON fallback.** When the judge returns a non-JSON blob,
  `scoring.py::_judge_once` records `quality = 0.5, reason = "no JSON"`
  rather than crashing. Watch the `reason` column in `trace.jsonl` if
  Phase I variance looks weirdly compressed.
- **Judge cache.** Keyed by `(judge_model, module, sha1(payload))`.
  Changing the worker model invalidates the cache (payload includes
  module output); changing only the judge model also invalidates. So
  re-runs of the *same* trace with the *same* judge are free.
- **`judge_weight`** in old yaml configs is a **no-op** (scoring is
  pure judge-only). The field has been removed from the shipped
  configs; if you keep it in your own yaml, nothing breaks but it has
  no effect.

---

## 8. Extending this

- **Different graph**: edit `DEFAULT_AGENT_GRAPH` (e.g. drop the
  feedback edge, add Planner→Memory shortcut). The monitor will
  recompute candidate regions automatically via
  `default_candidate_regions`.
- **Different `S`**: change `flow.n_loops` in the config — the monitor
  is shape-agnostic.
- **Different judge rubric**: edit `llm_agent_flow/scoring.py::RUBRICS`.
- **Partial observation**: if you ever let a module skip a loop, set
  its `r[s, i]` row to NaN and adapt
  `score_intermediate_surprise` to mask; the paper (Section 7) flags
  this as future work.
- **Continuous final reward**: replace the binary grader in
  `datasets.grade` with a judge score or correctness − normalized
  cost. `λ_y > 0` already supports the resulting Gaussian residual.

---

## 9. Status

- [x] Library scaffolding, configs, prompts
- [x] LLM backends (**7 providers**: OpenAI / Anthropic / Together / Google / vLLM / Ollama / generic OpenAI-compatible)
- [x] Five modules, fixed 5-loop runner
- [x] **Unified LLM-as-a-judge scoring** (5 per-module rubrics, judge cache)
- [x] **3 perturbation types** (model swap, tool fail, prompt change) — freely composable
- [x] Dataset loaders + graders for math500, aime25, gaia, assistant_bench, wikimqa, **livecodebench_v6**
- [x] Monitor glue against `mon-multagent`
- [x] **Pair- and module-level P/R/F1** at alarm (paper §3, output 3)
- [x] **ARL₀ estimation** via Phase-I bootstrap (`arl0_mean`, `arl0_censor_frac`)
- [ ] **Real degraded system prompts (Rongbo, see §0.0)** — currently placeholders
- [ ] Multi-seed sweep driver (parallel `collect_episodes` over seeds → `summarize_metrics.py`)
- [ ] Paper figures (CUSUM curves overlaid across scenarios; ROC of detection delay vs false-alarm rate)
