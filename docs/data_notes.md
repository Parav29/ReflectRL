# Data notes (found during P1; they bear on P3)

Source: `codeparrot/apps` raw JSONL, fetched by `data/fetch_apps.sh` (sha256 recorded next to each file, gitignored).

## 1. The train split has almost no hidden tests

| | train | test |
| --- | --- | --- |
| problems | 5,000 | 5,000 |
| stdin/stdout style | 1,736 (call-based: 3,062; no tests: 195 across both kinds) | not counted in full |
| tests per stdin problem | introductory 1.0, interview median 1.0, competition median 9 | median 81 in the 341 problems read from the start of the file |

In the train split, the stdin introductory and interview problems number 1,376, and 1,371 of them carry **exactly one test**. For 85% of those
(1,166 of 1,371) the test's input and output both appear verbatim in the problem statement, so the "test" is the statement's own example. The other 15%
were not examined; they may differ only in formatting. The test split carries real hidden tests. (The test-split figure comes from the first 60 MB of the file, all
interview problems, so treat it as indicative, not as the split's distribution.)

**Why it matters for the plan:**

- The reward is "fraction of hidden tests passed (partial credit)". On the train split that is almost always 0 or 1. The plan's argument for
  partial credit (denser signal, fewer zero-variance groups) would not hold.
- The plan's "Train" row (APPS train, introductory + interview, about 2,000 sampled) yields at most 1,376 stdin problems, each with one test.
- For about 85% of these problems the "hidden" test is the example in the statement, which MapCoder's debugger also runs. Special-casing the sample would
  score as success, so the plan's reward-hacking risk becomes undetectable there.

**Proposed for P3 (a decision for you):** draw training problems from the **test** split, disjoint from MAS-PromptBench's dev and evaluation ids, and apply the
planned n-gram overlap filter. Before choosing, check which split MAS-PromptBench itself uses for its APPS ids; I have not.

## 2. About one in five reference solutions is unusable

Of 100 stdin test-split problems sampled at random (seed 0, 5-150 tests each), **19 had a reference solution that fails even in a plain Python
subprocess with no sandbox**. Causes seen: Python 3.6-era code that relied on the original APPS harness wrapping it in a function
(`'return' outside function`, `no binding for nonlocal`), `from fractions import gcd` (removed from Python), and "print any valid answer" problems that a
diff-based judge cannot grade (a different valid permutation counts as wrong).

**Why it matters:** a correct model solution to such a problem scores 0, which is pure reward noise, and it would hit baselines and editors alike.
P3 needs a **reference-verified filter** (keep a problem only if a reference solution passes under our judge), or a checker for the "any valid answer" ones.
`likaixin/APPS-verified` is a pre-filtered variant worth comparing against.

Also decide how model-written code is run: as a plain script (what the sandbox does) or wrapped in a function like the original APPS harness.
They differ on top-level `return`, and the choice affects comparability with published numbers.
