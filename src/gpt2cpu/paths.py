"""Where downloaded files live. Both folders are git-ignored."""

import os
from pathlib import Path

# Override with GPT2CPU_HOME if the repo sits on a small disk.
ROOT = Path(os.environ.get("GPT2CPU_HOME", Path.cwd()))
WEIGHTS_DIR = ROOT / "weights" / "gpt2"
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
