# Third-party material

This repository does not redistribute the MathIF checker, models, or datasets. Each item below has its own terms.

- **MathIF** (https://github.com/TingchenFu/MathIF, commit `0f92ee5`). `scripts/fetch_mathif.py` downloads six checker files from the original repository. Their headers name The Google Research Authors, the PRIME team, NVIDIA, Microsoft, OpenAI, and Dan Hendrycks, under Apache-2.0 and MIT terms. The MathIF problems are read from the original dataset.
- **IFEval counting expressions.** The `_c_*` functions in `cmsi/monitors.py` and the highlight and bullet patterns in `cmsi/audit.py` are adapted from `constraint_checker.py`, Copyright 2023 The Google Research Authors, licensed under the Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)). We modified them to return counts for a response prefix and match positions for the audit.
- **CPython.** `_ldconfig_snapshot` in `cmsi/localguard.py` uses the lookup pattern of `ctypes/util.py` (Python Software Foundation License).
- **GSM8K** (https://github.com/openai/grade-school-math) and **Qwen3** models (https://huggingface.co/Qwen) are downloaded from their sources.
