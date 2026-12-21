"""Run MAS-PromptBench's protocol with MapCoder registered as a team and `promptsmith` as a method.

    MPB_DIR=third_party/MAS-PromptBench python -m mpb.run --method identity --dataset apps --topology mapcoder \\
        --model qwen --seed 0 --allow-any-cell --out runs/mpb/identity
Their repository stays unmodified: the two registrations happen here, at run time. Fetch it with `bash mpb/fetch_mpb.sh`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def register() -> None:
    mpb = Path(os.environ.get("MPB_DIR", ROOT / "third_party" / "MAS-PromptBench")).resolve()
    assert (mpb / "optimizers").is_dir(), f"MAS-PromptBench not found at {mpb}; run `bash mpb/fetch_mpb.sh`"
    sys.path.insert(0, str(mpb))
    from optimizers.bridge import registry
    from optimizers.protocol import methods

    registry.DATASET_ADAPTERS["apps"]["mapcoder"] = "mpb.mapcoder_adapter:MapCoderAPPSAdapter"
    methods.METHODS["promptsmith"] = "mpb.promptsmith:PromptSmithOptimizer"
    methods.BUNDLE_PARAMETERS["promptsmith"] = "seed_bundle"


if __name__ == "__main__":
    register()
    from optimizers.protocol.run import main

    raise SystemExit(main(sys.argv[1:]))
