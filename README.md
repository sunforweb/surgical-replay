# Lost in Conversation, or Poisoned by Itself? A Causal Anatomy of Multi-Turn Degradation in LLMs

[![Conference](https://img.shields.io/badge/AAAI--27-Main%20Technical%20Track-0A4D8C)](https://aaai.org/conference/aaai/aaai-27/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2E7D32.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB)](https://www.python.org/)

Official auditing toolkit and experimental codebase for **Lost in Conversation, or Poisoned by Itself? A Causal Anatomy of Multi-Turn Degradation in LLMs** (*AAAI-27 Main Technical Track*).

<p align="center">
  <img src="assets/fig0_protocol.png" width="96%" alt="Surgical Replay Protocol">
</p>

---

## Overview

When task specifications arrive piecewise across turns, LLMs lose 25–50% of single-turn performance. This repository provides an inference-time, component-level causal auditing toolkit that holds every user turn verbatim while selectively rewriting assistant-side history:

1. **Surgical Replay (`surgery_replay.py`)** — Five-arm counterfactual replay (`keep`, `remove-all`, `neutral`, `keep-clarify`, `keep-answers`) that isolates premature answer attempts as the removable source of multi-turn degradation (**19–73%** removable gap across tasks; **60–73%** on math).
2. **Carrier & Attribution Probes (`s34_injection.py`, `s4_organic.py`)** — Separates bare numeric assertions (inert; wrong values echoed in 0–1.5% of runs) from organic premature drafts (within-stratum damage rising monotonically from `+2.1` to `+24.9*` points across 0–3 attempts) and verifies attribution invariance within a `±6`-point TOST equivalence bound.
3. **Selective Amnesia (`simulator_amnesia.py`, `run_s5.py`)** — A training-free online folding policy that replaces prior premature answer attempts with a one-line placeholder while preserving all user turns and clarifications, recovering **31–62%** of the sharded gap on math and database (matching or surpassing oracle RECAP, up to **2.8×** its gap recovery).

<p align="center">
  <img src="assets/fig2_ladder.png" width="96%" alt="Five-Arm Recovery Ladder">
</p>

---

## Repository Structure

```text
surgical-replay/
├── lost_in_conversation/        # Experimental harness & auditing protocols
│   ├── surgery_replay.py        # Five-arm surgical replay protocol
│   ├── s34_injection.py         # Bare numeric assertion injection (correctness × dose)
│   ├── s4_organic.py            # Verbatim draft attribution-swap probe
│   ├── simulator_amnesia.py     # Selective Amnesia live online folding policy
│   ├── simulator_recap.py       # Oracle RECAP baseline
│   ├── simulator_sharded.py     # Sharded conversation simulator (+ full / snowball)
│   ├── run_simulations.py       # Baseline runner (FULL / CONCAT / SHARDED)
│   ├── run_s5.py                # Online Selective Amnesia & RECAP runner
│   ├── judge_agreement.py       # Blinded second-judge turn-label audit (92.3%)
│   ├── analysis_s1.py           # Degradation replication analysis
│   ├── analysis_s2.py           # Recovery ladder & failed-dialogue rescue
│   ├── analysis_enhance.py      # Timing, attempt rate, and perseveration metrics
│   ├── tasks/                   # Programmatic graders (GSM8K, HumanEval/LCB, Spider)
│   ├── prompts/                 # Simulator, extraction, and turn-labeling prompts
│   └── requirements.txt
├── stats/
│   └── run_stats.py             # Paired cluster-bootstrap CIs (10,000 resamples) & TOST
├── figures/
│   ├── gen_protocol.py          # Generates Figure 1 (protocol schematic)
│   └── gen_figs.py              # Generates Figures 2–6 (vector PDFs)
└── assets/                      # Rendered README diagrams
```

---

## Setup

```bash
git clone https://github.com/sunforweb/surgical-replay.git
cd surgical-replay
pip install -r lost_in_conversation/requirements.txt
```

Set API credentials via environment variables (never hardcode keys):

```bash
export OPENAI_API_KEY="your-key"
# Optional: local vLLM OpenAI-compatible server for open-weight models
export LOCAL_LLM_BASE_URL="http://localhost:8000/v1"
```

### Benchmark Shards & Provenance

This toolkit builds directly on the sharded-simulation framework and 600-instruction benchmark suite of Laban et al. (*LLMs Get Lost in Multi-Turn Conversation*, ICLR 2026; [`microsoft/lost_in_conversation`](https://github.com/microsoft/lost_in_conversation)). Place `sharded_instructions_600.json` and Spider database files from the upstream benchmark under `lost_in_conversation/data/` before running new simulations. All grading on math (GSM8K), code (HumanEval / LiveCodeBench), and database (Spider SQL execution) is strictly programmatic.

---

## Quickstart

### 1. Baseline Sharded Simulations (`FULL`, `CONCAT`, `SHARDED`)
```bash
cd lost_in_conversation
python3 run_simulations.py --tasks math code database --models gpt-4o-mini --N_sharded_runs 3
```

### 2. Five-Arm Surgical Replay
```bash
python3 surgery_replay.py \
  --log_file logs/math/sharded_math_gpt-4o-mini.jsonl \
  --arms keep remove-all neutral keep-clarify keep-answers \
  --out_folder logs_surgery \
  --N_workers 8
```

### 3. Carrier & Attribution Probes
```bash
# Bare numeric assertion injection (3 correctness levels × 3 doses)
python3 s34_injection.py \
  --log_file logs/math/sharded_math_gpt-4o-mini.jsonl \
  --experiments s3 \
  --out_folder logs_injection

# Organic draft attribution swap (own history / another AI / user)
python3 s4_organic.py \
  --log_file logs/math/sharded_math_gpt-4o-mini.jsonl \
  --out_folder logs_s4_organic
```

### 4. Online Defense: Selective Amnesia vs. Oracle RECAP
```bash
python3 run_s5.py \
  --experiments amnesia recap \
  --tasks math database \
  --models qwen2.5-7b-instruct gpt-4o-mini gpt-4o \
  --N_amnesia 3 \
  --N_workers 8
```

### 5. Statistical Suite & Paper Figures
```bash
# Recompute all tables, paired cluster-bootstrap 95% CIs, and TOST bounds from logs
python3 stats/run_stats.py /path/to/conversation_logs

# Regenerate publication-grade vector figures (Figures 1–6)
cd figures && python3 gen_protocol.py && python3 gen_figs.py
```

---

## Key Results Summary

### Matched-Denominator Removable Share `(best - keep) / (FULL - keep)`

| Model | Math | Database | Code |
| :--- | :---: | :---: | :---: |
| **Qwen2.5-7B** | 60.0% | 42.3% | 31.0% |
| **GPT-4o-mini** | 73.2% | 45.9% | 19.2% |
| **GPT-4o** | 65.9% | 36.8% | 32.3% |

### Attribution Swap on Organic Premature Attempts (`n = 318` paired math replays)

| Stated Author of Identical Draft | Accuracy | Failed-Dialogue Recovery |
| :--- | :---: | :---: |
| The model's own history | 0.535 | 12.0% |
| Another AI's draft | 0.544 | 13.3% |
| The user's own work | 0.557 | 17.3% |

All three pairwise contrasts span zero and fall within a `±6`-point TOST equivalence bound (90% CI), confirming contamination is a pure context effect.

---

## Citation

```bibtex
@inproceedings{sun2027poisoned,
  title     = {Lost in Conversation, or Poisoned by Itself? A Causal Anatomy of Multi-Turn Degradation in {LLMs}},
  author    = {Sun, Jingbo and Rong, Peng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License

Released under the [MIT License](LICENSE). Upstream simulation components retain their original MIT license under [`lost_in_conversation/LICENSE`](lost_in_conversation/LICENSE).
