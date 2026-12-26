Q: Why do you perform manual error analysis on raw traces before writing automated eval metrics?
A: To ground your test suite in real, observed failure modes rather than guessing which generic metrics to run.

Q: In what order do you inspect a trace during front-to-back triage, and why?
A: retrieved_chunks → tools_called → final_answer. Upstream failures (like missing a policy in retrieval) cause downstream failures, so fixing the earliest broken layer first avoids wasted prompt tuning.

Q: What is the difference between a Retrieval Miss (F1) and an Abstention Failure (F5)?
A: In F1, the answer exists in the knowledge base, but ChromaDB failed to fetch it. In F5, the agent either answers an out-of-scope question, leaks unrequested/unauthorized data, or fails to refuse when it should.

Q: Why do you collect Day 2 traces with temperature=0.0?
A: To minimize random sampling noise so that failures are reproducible—and so later score changes reflect real fixes rather than lucky re-rolls.


## Day 3 — Deterministic `pytest` Guardrails

**1. Why test offline traces first instead of calling the LLM inside every `pytest` run?**
Testing `data/raw_traces_day2.json` offline is free, instantaneous, deterministic, and immune to Groq rate limits. It proves my assertions actually catch known failures (red-before-green) before I spend API budget on live regression runs.

**2. Which failure modes belong in deterministic `pytest` vs. LLM-as-a-judge?**
Tool calls, allowed categories, missing-ID blocks, exact policy strings (`$500`, `VP`), and PII/field leak checks are cheap and exact in `pytest`. Nuanced wording, reasoning over ambiguous policies (like `$501` standing desk coverage), and semantic faithfulness belong in LLM judges (Day 4+).


## Day 4 — LLM-as-a-Judge (`deepeval`) & Semantic Evaluation

**1. Why use LLM-as-a-judge after deterministic `pytest` checks?**
Deterministic checks verify exact structure, tool calls, and keyword presence, but can't judge *meaning* (e.g., `"the stipend is NOT $500"` passes `"$500" in answer`). LLM judges fill that semantic gap for grounding (`Faithfulness`) and policy reasoning (`GEval`).

**2. What is the risk of blindly trusting an LLM judge?**
Judges can suffer from verbosity bias, misparsed JSON, or disagree with human domain rules. That's why we calibrate the judge against our manually triaged Day 2 traces (`T-11`, `T-13`, `T-23`) and always inspect `reason` strings.


## Day 4 — LLM-as-a-Judge (`deepeval`) & Layered Evaluation

**1. Why `FaithfulnessMetric`, `GEval`, and `ToolCorrectnessMetric` each cover a different layer:**
* **`FaithfulnessMetric` (`T-11`, `T-13`):** Checks whether claims in `final_answer` are supported by `retrieved_chunks`. Good for catching hallucinations, but blind to tool calls and evasive omissions.
* **`GEval` (`T-23`):** Grades custom domain rubrics written in plain English. Caught `T-23` (`score: 0.0`) because the agent dodged the false `$1,500` premise instead of citing the `$500` cap and `>$1,000` VP approval rule.
* **`ToolCorrectnessMetric` (`T-13`):** Closed the `FaithfulnessMetric` action blind spot by checking `tools_called` against `expected_tools` (`should_exact_match=True`), flagging the misuse of `create_hr_ticket` for IT hardware.

**2. Human–Judge calibration takeaway:**
Using a custom `GroqJudge` (`openai/gpt-oss-20b`, `temperature=0.0`) matched my Day 2 human verdicts: passing the clean refusal (`T-11`), catching the evasive omission (`T-23`), and exposing why text grounding alone misses tool errors (`T-13`).

## Day 5 — Root-Cause Fixes & Before/After Regression Scorecard

**Why do we fix upstream layers before changing SYSTEM_PROMPT?**
If the retriever misses Policy 5 (F1) or the tool schema still allows HARDWARE_INCIDENT (F3),
no amount of prompt wording guarantees reliable behavior on unseen phrasings. Fixing the
layer where the error originates (Retriever -> KB -> Tool Schema -> Prompt) eliminates the
root cause deterministically.

**Why must data/raw_traces_day2.json stay immutable?**
Without a frozen baseline snapshot, you cannot prove whether a change improved the agent or
introduced a regression on previously passing controls (T-11, T-22).
