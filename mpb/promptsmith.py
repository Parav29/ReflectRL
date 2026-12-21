"""The `promptsmith` method for MAS-PromptBench's run protocol (P4 stub).

For now it returns the seed bundle unchanged, which gate P4 needs ("the stub returns the base prompts, and the harness then
scores exactly R0"). The trained editor replaces the body later, through editor/optimize.py, under the same 600-rollout budget.
"""

from __future__ import annotations

from typing import Any


class PromptSmithOptimizer:
    method = "promptsmith"

    def __init__(self, seed_bundle) -> None:
        self.seed_bundle = seed_bundle

    def optimize(self, cell, runner: Any, budget: Any, training: list, validation: list):
        from optimizers.protocol.methods.identity import IdentityOptimizer

        result = IdentityOptimizer(self.seed_bundle).optimize(cell, runner, budget, training, validation)
        return result  # identical to identity until the editor is wired in (P9+)
