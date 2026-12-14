"""Config loader.

A run id is the hash of the *parsed* config, so comments, key order and whitespace never
change it, and any change to a value always does. Every number in the report traces to a
config file and its run id.

    python -m common.config configs/*.yaml     # print run ids
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml


class _Loader(yaml.SafeLoader):  # a SafeLoader subclass, so yaml.load below is safe
    pass


# PyYAML follows YAML 1.1, where "1e-5" loads as a *string*. ML configs write learning rates
# that way, so teach the loader the YAML 1.2 float forms.
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
        |\.[0-9_]+(?:[eE][-+][0-9]+)?
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)


def _construct_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False):
    # PyYAML keeps the last of two equal keys without a word, so the file and the run id
    # would disagree about what actually ran.
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise ValueError(f"duplicate key {key!r} at line {key_node.start_mark.line + 1}")
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


@dataclass(frozen=True)
class Config:
    data: dict
    run_id: str


def canonical_json(data) -> str:
    try:
        return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as e:
        raise ValueError(
            f"config holds a value that has no stable JSON form (quote dates; nan/inf are not allowed): {e}"
        ) from e


def config_from_text(text: str) -> Config:
    data = yaml.load(text, Loader=_Loader)
    if not isinstance(data, dict):
        raise ValueError("a config must be a YAML mapping at the top level")
    run_id = hashlib.sha256(canonical_json(data).encode()).hexdigest()[:12]
    return Config(data, run_id)


def load_config(path: str | Path) -> Config:
    return config_from_text(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(load_config(p).run_id, p)
