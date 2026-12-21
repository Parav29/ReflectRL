"""What the editor sees, and the parser that pulls its new prompt out (plan, "Method" step 3).

The editor gets the target agent's current prompt, up to 4 failed trajectories trimmed to that agent's input and output plus the
verdict, and the agent's blame score. It writes a short diagnosis, then the full new prompt between <prompt> tags.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_FAILURES = 4
TRIM = 1500  # characters kept from each agent input/output shown to the editor

# Placeholders an edited prompt must keep, or the env would send the agent no problem / no plan / no test report.
REQUIRED = {
    "retrieval": ("{problem}",),
    "planning": ("{problem}",),
    "verification": ("{problem}", "{planning}"),
    "coding": ("{problem}", "{planning}"),
    "debugging": ("{problem}", "{previous}", "{test_log}"),
}
ROLE = {
    "retrieval": "recalls similar problems with solutions and names the algorithm to use",
    "planning": "writes a step-by-step plan for the problem from one recalled example",
    "verification": "checks a plan and gives it a confidence score from 0 to 100",
    "coding": "writes the Python program from the chosen plan, reading stdin and writing stdout",
    "debugging": "fixes the program after it fails the sample tests",
}



@dataclass(frozen=True)
class Team:
    """What the editor is told about the system it edits. Each env carries one (`env.team`); MapCoder's is the default."""
    description: str
    roles: dict[str, str]
    required: dict[str, tuple[str, ...]]  # placeholders an edited prompt must keep

    @property
    def agents(self) -> tuple[str, ...]:
        return tuple(self.roles)


MAPCODER = Team("MapCoder, a multi-agent system that solves competitive programming problems", ROLE, REQUIRED)
TEMPLATE = """You improve one agent's prompt inside {team}.
The agent to improve is the {agent} agent: it {role}.
Blame score: {blame:.2f} (the share of failures fixed when this agent's output alone was corrected).

Its current prompt{placeholders}:
<current_prompt>
{prompt}
</current_prompt>

Failed runs, showing this agent's input and output and the final verdict:
{failures}

First write a short diagnosis of what this prompt gets wrong. Then write the complete improved prompt between <prompt> and </prompt>.
Keep it general: it must help on unseen problems, not just these."""


def _trim(text: str) -> str:
    return text if len(text) <= TRIM else text[: TRIM // 2] + "\n[...]\n" + text[-TRIM // 2 :]


def render_editor_input(agent: str, prompt: str, failed_records: list[dict], blame: float, team: Team = MAPCODER) -> str:
    parts = []
    for n, rec in enumerate(failed_records[:MAX_FAILURES], 1):
        calls = [c for c in rec["calls"] if c["agent"] == agent][:1]
        v = rec.get("verdict")
        if isinstance(v, str):
            verdict = v
        else:
            verdict = f"{v['passed']}/{v['total']} hidden tests passed ({v['status']})" if v else f"no program ({rec.get('error') or 'empty'})"
        body = (f"Input:\n{_trim(calls[0]['input'])}\nOutput:\n{_trim(calls[0]['output'])}" if calls
                else "(this agent was not reached)")  # fmt: skip
        parts.append(f"<failure {n}>\n{body}\nVerdict: {verdict}\n</failure {n}>")
    req = team.required.get(agent, ())
    placeholders = f" (placeholders in braces are filled in at run time and must stay, in particular {', '.join(req)})" if req else ""
    return TEMPLATE.format(team=team.description, agent=agent, role=team.roles[agent], blame=blame, prompt=prompt,
                           placeholders=placeholders, failures="\n".join(parts) or "(none)")  # fmt: skip


def parse_edit(agent: str, output: str, team: Team = MAPCODER) -> str | None:
    """The new prompt, or None when the output is badly formatted: no <prompt>...</prompt>, empty, or a required
    placeholder dropped. The last <prompt> block wins (the diagnosis may quote the tag)."""
    found = re.findall(r"<prompt>(.*?)</prompt>", output, re.S)
    if not found:
        return None
    new = found[-1].strip("\n")
    if not new.strip() or any(p not in new for p in team.required.get(agent, ())):
        return None
    return new
