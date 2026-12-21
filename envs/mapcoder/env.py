"""MapCoder as an environment: evaluate(prompts, problems) -> one record per problem (score + full trajectory).

The control flow, parsing and post-processing are a line-by-line port of the vendored original
(`envs/mapcoder/original/MapCoder.py`, commit c87e6d9); only the five prompt strings moved to
`prompts/mapcoder/*.md`, and sample tests run in our sandbox instead of the ExecEval server the original calls.
Nothing else may change between runs, so any score change comes from the prompts.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from envs.sandbox.judge import judge, outputs_match
from envs.sandbox.runner import run_python
from serving.client import LLMClient, LLMError

ROOT = Path(__file__).resolve().parents[2]
PROMPT_DIR = ROOT / "prompts" / "mapcoder"
AGENTS = ("retrieval", "planning", "verification", "coding", "debugging")  # verification = the planning agent's self-check
MAPPING = {1: "one (01)", 2: "two (02)", 3: "three (03)", 4: "four (04)", 5: "five (05)",
           6: "six (06)", 7: "seven (07)", 8: "eight (08)", 9: "nine (09)"}  # fmt: skip
RETRIEVAL_ECHOES = (  # instruction lines the model tends to echo back; the original strips them before parsing
    "# Identify the algorithm (Brute-force, Dynamic Programming, Divide-and-conquer, Greedy, Backtracking, Recursive, Binary search, and so on) that needs to be used to solve the original problem.",
    "# Write a useful tutorial about the above mentioned algorithms. Provide a high level generic tutorial for solving this types of problem. Do not generate code.",
    "# Planning to solve this problem:",
)
CODE_TAGS = ("Python", "Python3", "python", "python3", "C", "c", "C\\+\\+", "c\\+\\+", "Java", "java", "Node", "node",
             "Rust", "rust", "PHP", "php", "Go", "go", "Ruby", "ruby", "C#", "c#", "csharp")  # fmt: skip


def load_prompts(directory: Path = PROMPT_DIR) -> dict[str, str]:
    return {a: (directory / f"{a}.md").read_text() for a in AGENTS}


def prompts_sha(prompts: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()[:16]


def render(template: str, **values: str) -> str:
    """Fill {name} placeholders in one pass, so text inside a value (a problem that says "{k}") is never re-filled.
    Unknown {names} are left as they are, which lets an edited prompt contain braces."""
    return re.sub(r"\{(\w+)\}", lambda m: str(values[m[1]]) if m[1] in values else m[0], template)


# ---------------------------------------------------------------- problems, in the original's APPS item format

def to_item(problem: dict) -> dict:
    """A problem from data.apps_raw -> the original's APPS item (convert-apps-xcode.py: the first 2 tests are the samples)."""
    tests = [{"input": i, "output": [o]} for i, o in zip(problem["inputs"], problem["outputs"])]
    return {"id": problem["id"], "description": problem["question"], "sample_io": tests[:2], "test_list": tests}


def get_prompt(item: dict) -> str:  # = original APPSDataset.get_prompt
    sample_io_format = ""
    if len(item["sample_io"]) > 0:
        sample_io_format = f"Sample Input Format:\n{item['sample_io'][0]['input']}\nSample Output Format:\n{item['sample_io'][0]['output'][0]}\n\n-------\n"
    return f"{item['description']}\n\n{sample_io_format}Important: You must follow the input output format. Input should be taken from standard input and output should be given to standard output.\nNote: If you are writing a function then after the function definition take input from using `input()` function, call the function with specified parameters and finally print the output of the function."


def sample_io_str(sample_io: list) -> str:  # = original get_sample_io_str
    if len(sample_io) > 0:
        if type(sample_io[0]) == str:
            return "\n".join(sample_io)
        if type(sample_io[0]) == dict:
            return "\n".join([f"Input:\n{io['input']}\nExpected output:\n{io['output'][0]}" for io in sample_io])
    return sample_io


def run_sample_tests(code: str, tests: list[dict], time_limit: float = 4.0) -> tuple[bool, str]:
    """The original's contest_evaluate_public_tests, with our sandbox in place of the ExecEval server. Same report format."""
    passed, ok_cases, bad_cases = True, [], []
    for t in tests:
        r = run_python(code, t["input"], time_limit=time_limit)
        output = r.stdout if r.status == "ok" else (r.stderr.strip()[-500:] or r.status)
        if len(output) > 500:
            output = output[:500] + "..."
        case = f"Input:\n{t['input']}\nExpected Output:\n{t['output'][0]}\nYour Output:\n{output}\n"
        if r.status == "ok" and outputs_match(r.stdout, t["output"][0]):
            ok_cases.append(case)
        else:
            bad_cases.append(case)
            passed = False
    ok = "\n".join(ok_cases) if ok_cases else "No test cases passed."
    return passed, f"## Tested passed:\n{ok}\n\n## Tests failed:\n" + "\n".join(bad_cases)


# ---------------------------------------------------------------- the original's parsing helpers, unchanged in behaviour

def xml_to_dict(element) -> dict:
    result = {}
    for child in element:
        if len(child):  # the original's `if child:` (Element truth = has children), spelled out
            child_data = xml_to_dict(child)
            if child.tag in result:
                if isinstance(result[child.tag], list):
                    result[child.tag].append(child_data)
                else:
                    result[child.tag] = [result[child.tag], child_data]
            else:
                result[child.tag] = child_data
        else:
            result[child.tag] = child.text
    return result


def parse_xml(response: str) -> dict:
    response = response.replace("```xml", "").replace("```", "")
    try:
        root = ET.fromstring(response)
    except Exception:  # bare except in the original
        try:
            root = ET.fromstring("<root>\n" + response + "\n</root>")
        except Exception:
            root = ET.fromstring("<root>\n" + response)
    return xml_to_dict(root)


def parse_code(response: str) -> str:
    if "```" not in response:
        return response
    pattern = r"```((.|\n)*?)```"
    for tag in CODE_TAGS:  # the original's if-chain: the last tag present wins
        if "```" + tag.replace("\\", "") in response:
            pattern = rf"```{tag}((.|\n)*?)```"
    blocks = re.findall(pattern, response, re.DOTALL)
    last = blocks[-1]
    return "\n".join(last) if isinstance(last, (tuple, list)) else last


def trim_text(text: str, trimmed: str) -> str:
    return text.replace(trimmed, "").strip()


def replace_tag(text: str, tag: str) -> str:
    if f"<{tag}><![CDATA[" in text and f"]]></{tag}>" in text:
        return text
    return text.replace(f"<{tag}>", f"<{tag}><![CDATA[").replace(f"</{tag}>", f"]]></{tag}>").strip()


# ---------------------------------------------------------------- lenient fallback (ours, not the original's)
# Qwen3.5 often writes slightly broken XML ("</confidence>95", a missing "</explanation>"). The original crashes on it and
# fails the whole problem. These run only where the original would crash (decisions.md, 2026-12-14); elsewhere nothing changes.

SECTION = r"(?=</?(?:root|problem|description|code|planning|algorithm|explanation|confidence)>|$)"


def grab(tag: str, text: str) -> str | None:
    m = re.search(rf"<{tag}>(.*?){SECTION}", text, re.S)
    return m and m.group(1).replace("<![CDATA[", "").replace("]]>", "").strip()


def lenient_retrieval(text: str) -> tuple[str | None, list[dict]]:
    blocks = re.findall(r"<problem>(.*?)(?=<problem>|<algorithm>|</root>|$)", text, re.S)
    examples = [{"description": grab("description", b), "planning": grab("planning", b)} for b in blocks]
    examples = [e for e in examples if e["description"] is not None and e["planning"] is not None]
    if not examples:
        raise ValueError("retrieval reply has no usable <problem> blocks, even read leniently")
    return grab("algorithm", text), examples


def lenient_confidence(text: str) -> int:
    found = re.findall(r"confidence>\s*(\d{1,3})", text)
    return min(int(found[-1]), 100) if found else 0


# ---------------------------------------------------------------- the environment

MAX_TOKENS = 2048  # per call (decisions.md, 2026-12-14); the original had no cap, and Qwen's verifications ran to 5k tokens


def chat_capped(client: LLMClient, messages: list[dict], max_tokens: int | None, use_cache: bool):
    """One executor call with an output cap. If prompt + cap overflow the server's context, retry uncapped so the
    server uses whatever context is left. Returns (completion, the max_tokens actually sent)."""
    try:
        return client.chat(messages, max_tokens=max_tokens, use_cache=use_cache), max_tokens
    except LLMError as e:
        if max_tokens is None or "maximum context length" not in str(e):
            raise
        return client.chat(messages, max_tokens=None, use_cache=use_cache), None


class MapCoderEnv:
    def __init__(
        self,
        client: LLMClient,
        *,
        k: int = 2,  # exemplars recalled (plan: "cap the cost"; the original's default is 3)
        t: int = 3,  # debug rounds per plan (plan; the original's default is 5)
        language: str = "Python3",
        max_tokens: int | None = MAX_TOKENS,
        time_limit: float = 4.0,
        workers: int = 16,
        use_cache: bool = True,
        lenient: bool = True,  # recover from malformed XML instead of crashing (False = exactly the original)
        override: Callable[[str, str, dict], str | None] | None = None,  # (agent, input, item) -> output used instead of the model's
        sample_tester: Callable[[str, list[dict]], tuple[bool, str]] | None = None,
    ):
        self.client, self.k, self.t, self.language = client, k, t, language
        self.max_tokens, self.time_limit, self.workers, self.use_cache = max_tokens, time_limit, workers, use_cache
        self.lenient, self.override = lenient, override
        self._item = threading.local()  # the problem each worker thread is on, for override
        self.sample_tester = sample_tester or (lambda code, tests: run_sample_tests(code, tests, time_limit))

    def evaluate(self, prompts: dict[str, str], problems: list[dict], log_path: Path | None = None) -> list[dict]:
        """Run MapCoder with `prompts` on each problem. Returns one record per problem, in order; with log_path,
        also appends them there as JSONL. A crash inside one problem (the original crashes on bad XML) scores 0."""
        assert set(prompts) == set(AGENTS), f"need exactly the prompts {AGENTS}"
        lock = threading.Lock()

        def one(problem: dict) -> dict:
            rec = self.run_problem(prompts, problem)
            if log_path:
                with lock, open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            return rec

        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(one, problems))

    def run_problem(self, prompts: dict[str, str], problem: dict) -> dict:
        item = to_item(problem)
        self._item.item = {**item, "solutions": problem.get("solutions", [])}
        rec = {"problem_id": item["id"], "prompts_sha": prompts_sha(prompts), "calls": [], "sample_tests": [],
               "code": "", "error": None, "parse_fallbacks": 0}  # fmt: skip
        try:
            rec["code"] = parse_code(self._solve(prompts, item, rec))  # BaseStrategy.run parses the returned code once more
        except Exception as e:  # noqa: BLE001 - recorded, scored as a failure, like the original's crash
            rec["error"] = f"{type(e).__name__}: {e}"
        v = judge(rec["code"], [x["input"] for x in item["test_list"]], [x["output"][0] for x in item["test_list"]],
                  time_limit=self.time_limit) if rec["code"].strip() else None  # fmt: skip
        rec["verdict"] = {"status": v.status, "passed": v.passed, "total": v.total, "tests": list(v.tests)} if v else None
        rec["pass_rate"] = v.pass_rate if v else 0.0
        rec["solved"] = bool(v and v.solved)
        return rec

    def _chat(self, rec: dict, agent: str, content: str, max_tokens: int | None | str = "default") -> str:
        forced = self.override(agent, content, self._item.item) if self.override else None
        if forced is not None:  # blame's oracle swap: this agent's output comes from elsewhere; no executor call
            rec["calls"].append({"agent": agent, "input": content, "output": forced, "finish_reason": "override",
                                 "prompt_tokens": 0, "completion_tokens": 0, "cached": False, "max_tokens": None})  # fmt: skip
            return forced
        cap = self.max_tokens if max_tokens == "default" else max_tokens
        c, max_tokens = chat_capped(self.client, [{"role": "user", "content": content}], cap, self.use_cache)
        rec["calls"].append({"agent": agent, "input": content, "output": c.text, "finish_reason": c.finish_reason,
                             "prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens, "cached": c.cached, "max_tokens": max_tokens})  # fmt: skip
        return c.text

    def _parse_retrieval(self, rec: dict, response: str):
        for echo in (*RETRIEVAL_ECHOES, f"# Let's think step by step to solve this problem in {self.language} programming language."):
            response = trim_text(response, echo)
        for tag in ("algorithm", "description", "code", "planning"):
            response = replace_tag(response, tag)
        try:
            parsed = parse_xml(response)
            algorithm, examples = parsed["algorithm"], parsed["problem"]
            if self.lenient and isinstance(examples, dict):  # one exemplar parses as a dict; the original then crashes
                examples = [examples]
            if self.lenient and not all(isinstance(e, dict) and "description" in e and "planning" in e for e in examples):
                raise ValueError("exemplars without description or planning")
        except Exception:
            if not self.lenient:
                raise
            rec["parse_fallbacks"] += 1
            algorithm, examples = lenient_retrieval(response)
        return algorithm, examples

    def _solve(self, P: dict[str, str], item: dict, rec: dict) -> str:
        problem, lang = get_prompt(item), self.language
        content = render(P["retrieval"], problem=problem, k=MAPPING[self.k], language=lang)
        try:
            algorithm, examples = self._parse_retrieval(rec, self._chat(rec, "retrieval", content))
        except Exception:
            # decisions.md 2026-12-15: a reply cut by the cap with no usable exemplar is asked again once, uncapped
            if not (self.lenient and rec["calls"][-1]["finish_reason"] == "length" and rec["calls"][-1]["max_tokens"]):
                raise
            algorithm, examples = self._parse_retrieval(rec, self._chat(rec, "retrieval", content, max_tokens=None))
        sample_io = sample_io_str(item["sample_io"])

        plannings = []
        for example in examples:
            planning = self._chat(rec, "planning", render(
                P["planning"], example_problem=example["description"], example_planning=example["planning"],
                algorithm=algorithm, problem=problem, sample_io=sample_io))  # fmt: skip
            verification = self._chat(rec, "verification", render(P["verification"], language=lang, problem=problem, planning=planning))
            try:
                confidence = int(str(parse_xml(replace_tag(replace_tag(verification, "explanation"), "confidence"))["confidence"]).strip())
            except Exception:
                if not self.lenient:
                    raise
                rec["parse_fallbacks"] += 1
                confidence = lenient_confidence(verification)
            plannings.append((planning, confidence, example))
        plannings.sort(key=lambda x: x[1], reverse=True)

        code = ""
        for n, (planning, _confidence, _example) in enumerate(plannings):
            code = parse_code(self._chat(rec, "coding", render(
                P["coding"], language=lang, algorithm=algorithm, problem=problem, planning=planning, sample_io=sample_io)))  # fmt: skip
            previous, passed = f"## Planning: {planning}\n## Code:\n```\n{code}\n```", False
            for i in range(1, self.t + 1):
                passed, test_log = self.sample_tester(code, item["sample_io"])
                rec["sample_tests"].append({"plan": n, "round": i, "passed": passed, "log": test_log})
                if passed:
                    break
                previous = self._chat(rec, "debugging", render(
                    P["debugging"], language=lang, algorithm=algorithm, problem=problem, previous=previous, test_log=test_log))  # fmt: skip
                code = parse_code(previous)
            if passed:
                break
        return code


# ---------------------------------------------------------------- trajectory schema

RECORD_FIELDS = {"problem_id": int, "prompts_sha": str, "calls": list, "sample_tests": list, "code": str,
                 "error": (str, type(None)), "parse_fallbacks": int, "verdict": (dict, type(None)), "pass_rate": float, "solved": bool}  # fmt: skip
CALL_FIELDS = {"agent": str, "input": str, "output": str, "finish_reason": str, "prompt_tokens": int,
               "completion_tokens": int, "cached": bool, "max_tokens": (int, type(None))}  # fmt: skip


def validate_record(rec: dict) -> None:
    """Raise ValueError unless rec is a complete trajectory: every agent's input and output, test logs, verdict."""
    def need(d: dict, fields: dict, where: str) -> None:
        for k, typ in fields.items():
            if k not in d or not isinstance(d[k], typ):
                raise ValueError(f"{where}: field {k!r} missing or not {typ}")
    need(rec, RECORD_FIELDS, "record")
    for i, c in enumerate(rec["calls"]):
        need(c, CALL_FIELDS, f"call {i}")
        if c["agent"] not in AGENTS:
            raise ValueError(f"call {i}: unknown agent {c['agent']!r}")
    for i, s in enumerate(rec["sample_tests"]):
        need(s, {"plan": int, "round": int, "passed": bool, "log": str}, f"sample test {i}")
    if rec["error"] is None and not rec["calls"]:
        raise ValueError("record has no calls and no error")
    if rec["verdict"] is None and rec["code"].strip():
        raise ValueError("code but no verdict")
