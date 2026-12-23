import os
from typing import Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph
from vsl_core.exceptions import InvariantViolation
from vsl_core.ledger import Enforcement, VerbaLedger

from vsl_langgraph import LangGraphAdapter, gated_node, route_on_denial

spec_module = pytest.importorskip("vsl_core.spec")
build_spec = getattr(spec_module, "build_spec", None)
if build_spec is None:
    pytest.skip("This vsl-core version does not expose BuiltSpec compilation.", allow_module_level=True)


class SpecState(TypedDict, total=False):
    allowed: Any
    decision_id: str
    instance_id: str
    ran_side_effect: bool
    route: str
    vsl_denial: Any


def _build_spec(rule):
    data = {
        "spec_format": "vsl-governance/1",
        "specification": {
            "name": "adapter-integration",
            "version": "0.1.0",
            "summary": "Exercise a compiled adapter gate and its ledger records.",
            "owner": "Test suite",
            "approved_by": "test-authority",
        },
        "agent": {
            "identity_key": "test-agent",
            "purpose": "Exercise LangGraph integration.",
            "out_of_scope": ["Run an action whose invariant is false."],
        },
        "authorities": [
            {
                "id": "test-authority",
                "name": "Test authority",
                "escalation_contact": "test@example.com",
            }
        ],
        "decision_points": [
            {
                "id": "perform",
                "description": "Perform a guarded action.",
                "kind": "irreversible",
                "gated_by": ["allow-action"],
            }
        ],
        "invariants": [
            {
                "name": "allow-action",
                "description": "Only perform explicitly allowed actions.",
                "rule_in_plain_language": "The action is allowed.",
                "rule": "rules:allow",
                "on_violation": "blocked",
                "examples": [
                    {"given": {"allowed": True}, "expect": "allow"},
                    {"given": {"allowed": False}, "expect": "deny"},
                ],
            }
        ],
        "terminal_states": [
            {
                "name": "blocked",
                "description": "The guarded action is blocked.",
                "entry_conditions": ["invariant violated"],
                "authority": "test-authority",
            }
        ],
        "re_enablement": {
            "authority": "test-authority",
            "evidence_required": ["root_cause_analysis", "specification_update_proposal"],
        },
    }
    return build_spec(data, resolve={"rules:allow": rule})


def _build_graph(rule, allowed):
    spec = _build_spec(rule)
    ledger = VerbaLedger()
    decision_id = "decision-1"
    instance_id = "instance-1"
    gate = spec.compile_gate(
        LangGraphAdapter(),
        "allow-action",
        ledger=ledger,
        decision_id=lambda candidate: candidate["decision_id"],
        instance_id=lambda candidate: candidate["instance_id"],
    )
    side_effect_calls = []

    def guarded(state: SpecState) -> dict[str, Any]:
        side_effect_calls.append(state)
        spec.record_action(
            "perform",
            ledger=ledger,
            decision_id=state["decision_id"],
            instance_id=state["instance_id"],
        )
        return {"ran_side_effect": True}

    graph = StateGraph(SpecState)
    graph.add_node("guarded", gated_node(gate, guarded))
    graph.add_node("blocked", lambda _state: {"route": "blocked"})
    graph.add_node("allowed", lambda _state: {"route": "allowed"})
    graph.add_edge(START, "guarded")
    graph.add_conditional_edges("guarded", route_on_denial("blocked", "allowed"))
    graph.add_edge("blocked", END)
    graph.add_edge("allowed", END)
    app = graph.compile()
    state = {
        "allowed": allowed,
        "decision_id": decision_id,
        "instance_id": instance_id,
    }
    return app, state, ledger, side_effect_calls, decision_id, instance_id


@pytest.mark.parametrize("allowed", [True, False])
async def test_built_spec_compilation_records_matching_gate_and_action_scope(allowed):
    async def rule(candidate):
        return candidate["allowed"]

    app, state, ledger, side_effect_calls, decision_id, instance_id = _build_graph(rule, allowed)
    result = await app.ainvoke(state)

    entries = list(ledger.store.all_entries())
    assert entries
    assert all(entry.identity_key == "test-agent" for entry in entries)
    assert all(entry.instance_id == instance_id and entry.decision_id == decision_id for entry in entries)
    assert ledger.enforcement(decision_id) == Enforcement.BEFORE_ACTION

    if allowed:
        assert result.get("ran_side_effect") is True
        assert result["route"] == "allowed"
        assert len(side_effect_calls) == 1
        assert len(entries) == 2
    else:
        assert result.get("ran_side_effect") is None
        assert result["route"] == "blocked"
        assert side_effect_calls == []
        assert len(entries) == 1
        denial = result["vsl_denial"]
        assert isinstance(denial, InvariantViolation)
        assert denial.terminal_state_name == "blocked"


@pytest.mark.skipif(
    os.environ.get("VSL_CORE_PR18") != "true",
    reason="This invalid-result behavior is added by the PR #18 candidate, not the published core.",
)
async def test_built_spec_invalid_rule_result_does_not_record_or_run_action():
    async def invalid_rule(_candidate):
        return 1

    app, state, ledger, side_effect_calls, _decision_id, _instance_id = _build_graph(invalid_rule, True)
    with pytest.raises(TypeError, match="rule must return a bool"):
        await app.ainvoke(state)

    assert list(ledger.store.all_entries()) == []
    assert side_effect_calls == []
