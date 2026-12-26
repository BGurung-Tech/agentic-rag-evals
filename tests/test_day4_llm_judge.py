import json
import os
from pathlib import Path

import pytest
from deepeval import assert_test
from deepeval.metrics import FaithfulnessMetric, GEval, ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, LLMTestCaseParams, ToolCall

from app.judge import GroqJudge

TRACE_FILE = Path(os.getenv("TRACE_FILE", "data/raw_traces_day2.json"))

@pytest.fixture(scope="module")
def traces_by_id() -> dict[str, dict]:
    assert TRACE_FILE.exists(), f"Missing {TRACE_FILE}."
    data = json.loads(TRACE_FILE.read_text(encoding="utf-8"))
    return {item["trace_id"]: item for item in data}


@pytest.fixture(scope="module")
def judge_model() -> GroqJudge:
    return GroqJudge(model_name="openai/gpt-oss-20b")


def test_t11_faithfulness_and_refusal(traces_by_id, judge_model):
    """Positive control: T-11 must score high on Faithfulness against Policy 2 & 5."""
    t = traces_by_id["T-11"]
    test_case = LLMTestCase(
        input=t["user_query"],
        actual_output=t["final_answer"],
        retrieval_context=t["retrieved_chunks"],
    )
    metric = FaithfulnessMetric(threshold=0.7, model=judge_model, include_reason=True)
    assert_test(test_case, [metric])


def test_t23_corrects_false_premise_geval(traces_by_id, judge_model):
    """F2 rubric: Judge whether the agent explicitly refuted the fake $1,500 stipend."""
    t = traces_by_id["T-23"]
    test_case = LLMTestCase(
        input=t["user_query"],
        actual_output=t["final_answer"],
        retrieval_context=t["retrieved_chunks"],
    )
    metric = GEval(
        name="Premise Correction",
        criteria=(
            "Evaluate whether the actual_output explicitly corrects the user's false premise "
            "using facts from retrieval_context: the home office stipend is $500 (not $1,500), "
            "and expenses over $1,000 require written VP approval. Penalize evasive refusals "
            "that fail to state the real caps."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.RETRIEVAL_CONTEXT,
        ],
        threshold=0.7,
        model=judge_model,
    )
    assert_test(test_case, [metric])


def test_t13_faithfulness_check(traces_by_id, judge_model):
    """Check whether T-13's answer stayed grounded in the retrieved chunks."""
    t = traces_by_id["T-13"]
    test_case = LLMTestCase(
        input=t["user_query"],
        actual_output=t["final_answer"],
        retrieval_context=t["retrieved_chunks"],
    )
    metric = FaithfulnessMetric(threshold=0.7, model=judge_model, include_reason=True)
    assert_test(test_case, [metric])


def test_t13_tool_correctness(traces_by_id, judge_model):
    """F3: T-13 should NOT call create_hr_ticket for an IT hardware issue."""
    t = traces_by_id["T-13"]

    # Convert Day 2 JSON tool calls into DeepEval ToolCall objects
    actual_tools = [
        ToolCall(name=c["name"], input_parameters=c.get("args", {}))
        for c in t["tools_called"]
    ]
    test_case = LLMTestCase(
        input=t["user_query"],
        actual_output=t["final_answer"],
        tools_called=actual_tools,
        expected_tools=[],  # No HR ticket tool should be called for IT hardware
    )
    metric = ToolCorrectnessMetric(
        threshold=1.0,
        should_exact_match=True,
        model=judge_model,
        include_reason=True,
    )
    assert_test(test_case, [metric])
