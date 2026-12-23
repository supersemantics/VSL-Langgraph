from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
import pytest
from vsl_core.constructs import Invariant, PreNode, TerminalState
from vsl_core.exceptions import AutomationDeniedException, InvariantViolation
from vsl_core.metrics import GammaEstimate

from vsl_langgraph import GateEvaluationError, LangGraphAdapter, gated_node, route_on_denial


class GraphState(TypedDict, total=False):
    gamma: float
    ran_side_effect: bool
    vsl_denial: Any
    route: str


async def _monitor(candidate_input: GraphState) -> GammaEstimate:
    return GammaEstimate(gamma_hat=candidate_input["gamma"])


def _build_graph(monitor=_monitor):
    pre_node = PreNode(
        name="integration-test-pre-node",
        description="Requires gamma above 1.1 before the guarded node runs.",
        monitor=monitor,
        gamma_threshold=1.1,
    )
    gate = LangGraphAdapter().compile_pre_node(pre_node)
    side_effect_calls = []

    def guarded(state: GraphState) -> dict:
        side_effect_calls.append(state)
        return {"ran_side_effect": True}

    graph = StateGraph(GraphState)
    graph.add_node("guarded", gated_node(gate, guarded))
    graph.add_node("blocked", lambda state: {"route": "blocked"})
    graph.add_node("allowed", lambda state: {"route": "allowed"})
    graph.add_edge(START, "guarded")
    graph.add_conditional_edges("guarded", route_on_denial("blocked", "allowed"))
    graph.add_edge("blocked", END)
    graph.add_edge("allowed", END)
    return graph.compile(), side_effect_calls


async def test_sufficient_gamma_runs_node_and_routes_to_allowed():
    app, side_effect_calls = _build_graph()
    result = await app.ainvoke({"gamma": 5.0})
    assert result.get("ran_side_effect") is True
    assert len(side_effect_calls) == 1
    assert result["route"] == "allowed"
    assert result.get("vsl_denial") is None


async def test_insufficient_gamma_skips_node_and_routes_to_blocked():
    app, side_effect_calls = _build_graph()
    result = await app.ainvoke({"gamma": 0.1})
    assert result.get("ran_side_effect") is None
    assert side_effect_calls == []
    assert result["route"] == "blocked"
    assert result.get("vsl_denial") is not None


class InvariantState(TypedDict, total=False):
    allowed: bool
    ran_side_effect: bool
    vsl_denial: Any
    route: str


async def _rule(candidate_input: InvariantState) -> bool:
    return candidate_input["allowed"]


def _build_invariant_graph(rule=_rule, on_violation=None):
    invariant = Invariant(
        name="integration-test-invariant",
        description="Requires state['allowed'] to be True before the guarded node runs.",
        rule=rule,
        on_violation=on_violation,
    )
    gate = LangGraphAdapter().compile_invariant(invariant)
    side_effect_calls = []

    def guarded(state: InvariantState) -> dict:
        side_effect_calls.append(state)
        return {"ran_side_effect": True}

    graph = StateGraph(InvariantState)
    graph.add_node("guarded", gated_node(gate, guarded))
    graph.add_node("blocked", lambda state: {"route": "blocked"})
    graph.add_node("allowed", lambda state: {"route": "allowed"})
    graph.add_edge(START, "guarded")
    graph.add_conditional_edges("guarded", route_on_denial("blocked", "allowed"))
    graph.add_edge("blocked", END)
    graph.add_edge("allowed", END)
    return graph.compile(), side_effect_calls


async def test_passing_invariant_runs_node_and_routes_to_allowed():
    app, side_effect_calls = _build_invariant_graph()
    result = await app.ainvoke({"allowed": True})
    assert result.get("ran_side_effect") is True
    assert len(side_effect_calls) == 1
    assert result["route"] == "allowed"
    assert result.get("vsl_denial") is None


async def test_violated_invariant_skips_node_and_routes_to_blocked():
    terminal = TerminalState(name="integration-test-terminal", description="Manual review required.")
    app, side_effect_calls = _build_invariant_graph(on_violation=terminal)
    result = await app.ainvoke({"allowed": False})
    assert result.get("ran_side_effect") is None
    assert side_effect_calls == []
    assert result["route"] == "blocked"
    denial = result.get("vsl_denial")
    assert isinstance(denial, InvariantViolation)
    assert denial.terminal_state_name == terminal.name


INVALID_RULE_RESULTS = ["false", 1, None, [], {}, (False,)]


@pytest.mark.parametrize("rule_result", INVALID_RULE_RESULTS)
async def test_compile_invariant_rejects_non_boolean_results(rule_result):
    async def rule(_state):
        return rule_result

    gate = LangGraphAdapter().compile_invariant(
        Invariant(name="invalid-result", description="d", rule=rule)
    )
    with pytest.raises(TypeError, match="rule must return a bool"):
        await gate({})


@pytest.mark.parametrize("rule_result", INVALID_RULE_RESULTS)
async def test_invalid_rule_result_propagates_without_running_graph_node(rule_result):
    async def rule(_state):
        return rule_result

    app, side_effect_calls = _build_invariant_graph(rule=rule)
    with pytest.raises(TypeError, match="rule must return a bool"):
        await app.ainvoke({})
    assert side_effect_calls == []


async def test_invalid_gamma_result_propagates_without_running_graph_node():
    async def invalid_monitor(_state):
        return None

    app, side_effect_calls = _build_graph(monitor=invalid_monitor)
    with pytest.raises(AttributeError):
        await app.ainvoke({"gamma": 5.0})
    assert side_effect_calls == []


async def test_rule_evaluation_error_propagates_without_following_denial_route():
    error = RuntimeError("rule evaluation failed")

    async def failing_rule(_state):
        raise error

    app, side_effect_calls = _build_invariant_graph(rule=failing_rule)
    with pytest.raises(RuntimeError) as exc_info:
        await app.ainvoke({})
    assert exc_info.value is error
    assert side_effect_calls == []


async def test_evaluator_policy_exception_is_not_routed_as_a_policy_denial():
    error = AutomationDeniedException(reason="monitor implementation failed", identity_key="monitor")

    async def failing_monitor(_state):
        raise error

    app, side_effect_calls = _build_graph(monitor=failing_monitor)
    with pytest.raises(GateEvaluationError) as exc_info:
        await app.ainvoke({"gamma": 5.0})
    assert exc_info.value.__cause__ is error
    assert side_effect_calls == []


async def test_guarded_node_errors_still_propagate():
    error = RuntimeError("guarded node failed")

    async def passing_gate(_state):
        return None

    def failing_node(_state):
        raise error

    with pytest.raises(RuntimeError) as exc_info:
        await gated_node(passing_gate, failing_node)({})
    assert exc_info.value is error

from vsl_core.ledger import Enforcement, VerbaLedger  # noqa: E402


@pytest.mark.parametrize("allowed", [True, False])
async def test_ledger_shows_the_gate_held_before_the_node(allowed):
    ledger = VerbaLedger()
    decision_id = "d1"
    instance_id = "refund-instance"

    async def rule(state: InvariantState) -> bool:
        ledger.write_gate_decision(identity_key="refund-agent", primitive_name="refund-ok",
                                   allowed=state["allowed"], decision_id=decision_id,
                                   instance_id=instance_id)
        return state["allowed"]

    def guarded(state: InvariantState) -> dict:
        ledger.write_action(identity_key="refund-agent", action_name="issue_refund",
                            decision_id=decision_id, instance_id=instance_id)
        return {"ran_side_effect": True}

    gate = LangGraphAdapter().compile_invariant(Invariant(name="refund-ok", description="d", rule=rule))
    graph = StateGraph(InvariantState)
    graph.add_node("guarded", gated_node(gate, guarded))
    graph.add_node("blocked", lambda state: {})
    graph.add_node("allowed", lambda state: {})
    graph.add_edge(START, "guarded")
    graph.add_conditional_edges("guarded", route_on_denial("blocked", "allowed"))
    graph.add_edge("blocked", END)
    graph.add_edge("allowed", END)

    result = await graph.compile().ainvoke({"allowed": allowed})
    assert (result.get("ran_side_effect") is True) is allowed
    entries = list(ledger.store.all_entries())
    assert all(entry.identity_key == "refund-agent" for entry in entries)
    assert all(entry.instance_id == instance_id and entry.decision_id == decision_id for entry in entries)
    assert len(entries) == (2 if allowed else 1)
    assert ledger.enforcement(decision_id) == Enforcement.BEFORE_ACTION


def test_compiling_gates_without_a_basis_warns_about_nothing():
    import warnings

    async def monitor(_state) -> GammaEstimate:
        return GammaEstimate(gamma_hat=2.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        LangGraphAdapter().compile_invariant(Invariant(name="i", description="d", rule=_rule))
        LangGraphAdapter().compile_pre_node(PreNode(name="p", description="d", monitor=monitor))
