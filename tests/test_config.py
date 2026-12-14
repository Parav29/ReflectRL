import pytest

from common.config import config_from_text, load_config
from pathlib import Path

BASE = "a: 1\nb:\n  c: 0.5\n  d: text\n"


def rid(text):
    return config_from_text(text).run_id


def test_same_text_same_id():
    assert rid(BASE) == rid(BASE)


def test_hashing_scheme_is_pinned():
    # If this changes, every run id ever written down changes with it. Change it on purpose or not at all.
    # sha256 of the canonical JSON '{"a":1}', first 12 hex chars (checked with sha256sum, not with this code).
    assert rid("a: 1\n") == "015abd7f5cc5"


def test_formatting_does_not_change_id():
    shuffled = "# a comment\nb:\n    d:   text   # trailing\n    c: 0.5\n\na: 1\n"
    assert rid(shuffled) == rid(BASE)


@pytest.mark.parametrize(
    "changed",
    ["a: 2\nb:\n  c: 0.5\n  d: text\n", "a: 1\nb:\n  c: 0.6\n  d: text\n", "a: 1\nb:\n  c: 0.5\n  d: texu\n"],
)
def test_one_value_change_changes_id(changed):
    assert rid(changed) != rid(BASE)


def test_types_are_distinguished():
    assert len({rid("a: 1\n"), rid("a: 1.0\n"), rid("a: true\n"), rid("a: '1'\n")}) == 4


def test_scientific_notation_is_a_float_not_a_string():
    cfg = config_from_text("lr: 1e-5\nwd: 5e-4\nbig: 2E3\n")
    assert cfg.data == {"lr": 1e-5, "wd": 5e-4, "big": 2000.0}
    assert all(isinstance(v, float) for v in cfg.data.values())


def test_names_that_look_numeric_stay_strings():
    assert config_from_text("model: qwen3.5-9b\nrev: v1e5\n").data == {"model": "qwen3.5-9b", "rev": "v1e5"}


def test_duplicate_key_is_an_error():
    with pytest.raises(ValueError, match="duplicate key 'a'"):
        config_from_text("a: 1\nb: 2\na: 3\n")


@pytest.mark.parametrize("text", ["- 1\n- 2\n", "just a string\n", ""])
def test_top_level_must_be_a_mapping(text):
    with pytest.raises(ValueError, match="mapping"):
        config_from_text(text)


@pytest.mark.parametrize("text", ["when: 2026-12-14\n", "x: .nan\n", "x: .inf\n"])
def test_values_without_a_stable_json_form_are_rejected(text):
    with pytest.raises(ValueError, match="stable JSON form"):
        config_from_text(text)


def test_every_checked_in_config_loads_with_a_unique_id():
    paths = sorted(Path("configs").glob("*.yaml"))
    assert paths, "configs/ should hold at least the example"
    ids = [load_config(p).run_id for p in paths]
    assert len(set(ids)) == len(ids)
