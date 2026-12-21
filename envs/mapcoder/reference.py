"""Run the vendored, unmodified original MapCoder (`original/MapCoder.py`, `original/APPSDataset.py`) on one problem.

Used only to check our port (gate P2). The original imports its repo's model, dataset and ExecEval modules; those are
replaced by small stand-ins: the model is our cached client, and sample tests go through the same sandbox function our
env uses. So the two sides differ only in where the prompts live and in the port of the control flow.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from envs.mapcoder.env import MAX_TOKENS, chat_capped, run_sample_tests, to_item

ORIGINAL = Path(__file__).resolve().parent / "original"
PKG = "_mapcoder_original"


def _module(name: str, **attrs) -> types.ModuleType:
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


@contextmanager
def _stubbed(modules: dict[str, types.ModuleType]):
    saved = {k: sys.modules.get(k) for k in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _load(name: str, file: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(f"{PKG}.{name}", file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _BaseStrategy:  # the parts of the original promptings/Base.py that MapCoder uses
    def __init__(self, model, data, language, pass_at_k, results, verbose=True):
        self.model, self.data, self.language, self.pass_at_k, self.results, self.verbose = model, data, language, pass_at_k, results, verbose

    def gpt_chat(self, processed_input):
        return self.model.prompt(processed_input=processed_input)


class _Dataset:
    def __init__(self, path=None):
        self.path, self.data, self.id_key = path, [], ""


def load_original(sample_tester: Callable[[str, list[dict]], tuple[bool, str]]):
    """Return (MapCoder class, APPSDataset class) from the vendored files, with sample tests routed to sample_tester."""
    tester = lambda generated_code, lang, id, tests: sample_tester(generated_code, tests)  # noqa: E731, A006
    leaf = lambda n: _module(n, **{c: type(c, (), {}) for c in ("MBPPDataset", "XCodeDataset", "HumanDataset", "CodeContestDataset")})  # noqa: E731
    stubs = {
        PKG: _module(PKG, __path__=[]),
        f"{PKG}.Base": _module(f"{PKG}.Base", BaseStrategy=_BaseStrategy),
        f"{PKG}.Dataset": _module(f"{PKG}.Dataset", Dataset=_Dataset),
        "tiktoken": _module("tiktoken"),
        "models": _module("models", __path__=[]),
        "models.Base": _module("models.Base", BaseModel=object),
        "datasets": _module("datasets", __path__=[]),
        "datasets.Dataset": _module("datasets.Dataset", Dataset=_Dataset),
        "datasets.MBPPDataset": leaf("datasets.MBPPDataset"),
        "datasets.XCodeDataset": leaf("datasets.XCodeDataset"),
        "datasets.HumanEvalDataset": leaf("datasets.HumanEvalDataset"),
        "datasets.CodeContestDataset": leaf("datasets.CodeContestDataset"),
        "results": _module("results", __path__=[]),
        "results.Results": _module("results.Results", Results=object),
        "evaluations": _module("evaluations", __path__=[]),
        "evaluations.func_evaluate": _module("evaluations.func_evaluate", evaluate_io=None),
        "evaluations.evalute": _module("evaluations.evalute", contest_evaluate=None, contest_evaluate_public_tests=tester),
        "constants": _module("constants", __path__=[]),
        "constants.paths": _module("constants.paths", APPS_DATA_PATH=None),
    }
    with _stubbed(stubs):
        apps = _load("APPSDataset", ORIGINAL / "APPSDataset.py")
        sys.modules["datasets.APPSDataset"] = apps
        mc = _load("MapCoder", ORIGINAL / "MapCoder.py")
    mc.print = lambda *a, **kw: None  # the original prints every prompt and response; module-level, so thread-safe
    return mc.MapCoder, apps.APPSDataset


class _Model:
    """The original's model interface (prompt -> (text, prompt_tokens, completion_tokens)) over our client; records every call."""

    def __init__(self, client, max_tokens, use_cache):
        self.client, self.max_tokens, self.use_cache, self.calls = client, max_tokens, use_cache, []

    def prompt(self, processed_input):
        c, _ = chat_capped(self.client, processed_input, self.max_tokens, self.use_cache)  # same requests as our env
        self.calls.append({"input": processed_input[0]["content"], "output": c.text})
        return c.text, c.prompt_tokens, c.completion_tokens


def run_original(client, problem: dict, *, k: int = 2, t: int = 3, max_tokens: int | None = MAX_TOKENS, use_cache: bool = True,
                 sample_tester: Callable[[str, list[dict]], tuple[bool, str]] | None = None) -> dict:  # fmt: skip
    """Final code and every call of the original MapCoder on one problem. A crash is recorded, as our env does."""
    MapCoder, APPSDataset = load_original(sample_tester or run_sample_tests)
    data = APPSDataset.__new__(APPSDataset)
    _Dataset.__init__(data)
    model = _Model(client, max_tokens, use_cache)
    strategy = MapCoder(k=k, t=t, model=model, data=data, language="Python3", pass_at_k=1, results=None, verbose=False)
    code, error = "", None
    try:
        response, _, _ = strategy.run_single_pass(to_item(problem))
        code = strategy.parse_code(response)  # as the original BaseStrategy.run does
    except Exception as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"
    return {"code": code, "error": error, "calls": model.calls}
