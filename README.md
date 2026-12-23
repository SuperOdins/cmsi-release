# CMSI: Monitor-State Injection for Multi-Constraint Compliance

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25557315.svg)](https://doi.org/10.5281/zenodo.25557315)

Source code for the paper "Monitor-State Injection into Every Block of a Small Language Model for Multi-Constraint Compliance".

Code monitors read the response prefix after each generated token and compute a state for every constraint, such as the current word count and whether the constraint is already met. A state encoder combines these states, and zero-initialized modulators scale and shift the hidden states at both RMSNorm layers of every transformer block. The model is Qwen3-0.6B with a LoRA adapter, trained by supervised fine-tuning and then GRPO. The comparison model has the same adapter without monitor states.

## Installation

```bash
git clone https://github.com/SuperOdins/cmsi-release.git
cd cmsi-release
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/fetch_mathif.py   # downloads the MathIF checker at a pinned commit and verifies sha256
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

The experiments used Python 3.13, PyTorch 2.13.0, Transformers 5.23.0, and PEFT 0.21.3.

## Quick check

```bash
python -m cmsi.inject
```

This runs on a CPU with a small random model and the Qwen3-0.6B tokenizer. It checks that zero-initialized modulators leave the output unchanged, and that monitor states computed during generation equal those recomputed from the finished response.

Monitor states can also be read directly:

```python
from cmsi.monitors import Monitors

m = Monitors(["length_constraint_checkers:number_words"], [{"num_words": 5, "relation": "at least"}])
counters, states = m("one two three")   # five generic counters, ten entries per constraint
```

## Code map

| Part of the paper | File |
|---|---|
| Response scoring: validity, correctness, constraint checks (Section 3.2) | `cmsi/score.py`, `cmsi/mif.py`, `cmsi/degen.py`, `cmsi/lastbox.py` |
| Constraint monitors (Section 3.3) | `cmsi/monitors.py` |
| State encoder, modulators, generation (Section 3.4) | `cmsi/inject.py`, `cmsi/statesrc.py` |
| Supervised fine-tuning and GRPO (Section 3.5) | `cmsi/sft.py`, `cmsi/grpo.py` |
| Constraint sampling and loading of the question splits (Section 4.1) | `cmsi/specgen.py`, `cmsi/manifest.py` |
| Donor model (Section 4.2) | `cmsi/donor.py`, `cmsi/bank.py` |
| Checkpoint selection (Section 4.3) | `cmsi/devsel.py`, `cmsi/rules.py` |
| Evaluation and cluster bootstrap (Sections 4.4 and 4.5) | `cmsi/evalrun.py`, `cmsi/confirmrun.py`, `cmsi/final.py` |
| Learning-rate search and inference-time ablations (Section 4.6) | `tools/lr_sweep.py`, `tools/mlr_sweep.py`, `tools/posthoc_eval.py` |
| Audit (Section 4.6) | `cmsi/audit.py` |
| Training seeds 1 and 2 | `tools/slr_sweep.py`, `tools/seed_confirm.py`, `tools/seed_summary.py` |
| MathIF problems (Section 5.8) | `cmsi/mathif_eval.py` |

Training and evaluation run one model at a time from a run directory, where `--arm` is `monitor`, `lora`, or `donor`:

```bash
python -m cmsi.sft     --run-dir /abs/run --arm monitor
python -m cmsi.grpo    --run-dir /abs/run --arm monitor
python -m cmsi.evalrun --run-dir /abs/run --phase confirm --arm monitor
```

The scripts in `tools/` run as modules from the repository root, for example `python -m tools.seed_summary --help`. The learning-rate scripts read the run directories under the path in the environment variable `CMSI_DRIVE`.

## Scope

This repository contains source code only. The run directory holds the configuration, question split file, and teacher responses of our experiments. These files, the trained weights, and the generated responses are not included. The scripts that aggregate the secondary analyses and build the near-duplicate clusters are not included either. The commands above therefore do not reproduce the paper's tables from a fresh clone. The run scripts also check the GPU platform and file signatures recorded for our runs. Some messages, help texts, and report tables are in Korean.

## License

MIT, see [LICENSE](LICENSE). A few counting expressions adapted from the IFEval checker are under Apache-2.0, and third-party components keep their own licenses, see [THIRD_PARTY.md](THIRD_PARTY.md).
