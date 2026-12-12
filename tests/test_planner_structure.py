import json

import pytest

from ostracon.guardrails.budget import Budget
from ostracon.llm import Completion, extract_json
from ostracon.model_json import ModelOutputError
from ostracon.nodes import Context, planner
from ostracon.telemetry import Trace


@pytest.mark.parametrize("response", [
    {"spec": {}, "plan": None},
    {"spec": {}, "plan": {"files": []}},
    {"spec": {"ambiguity": "high"}, "plan": {"files": {}}},
    {"spec": {"examples": ["not an object"]}, "plan": {"files": {}}},
    {"spec": {"examples": [{"files_before": ["bad"]}]}, "plan": {"files": {}}},
    {"spec": {"examples": [{"exit_code": [1]}]}, "plan": {"files": {}}},
])
def test_malformed_planner_structures_are_model_failures_with_both_calls_counted(response):
    class BadLLM:
        def complete(self, *args, **kwargs):
            return Completion(text=json.dumps(response), tokens_in=40, tokens_out=60,
                              latency_ms=10, model="test")

    trace = Trace()
    ctx = Context(llm=BadLLM(), trace=trace, budget=Budget(), mode="ollama")
    with pytest.raises(ModelOutputError) as error:
        planner(ctx)({"request": "tool"})
    assert error.value.kind == "model_output_invalid"
    assert trace.tokens == 200 and len(trace.rows) == 2


def test_json_decoder_handles_braces_and_escaped_quotes_inside_strings():
    data = {"spec": {"summary": 'literal { and } and "quotes"'}, "plan": {"files": {}}}
    assert extract_json("Here is JSON: " + json.dumps(data) + " done") == data
