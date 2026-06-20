"""Compile the complete resumable ClaimVision LangGraph topology."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Final

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from claimvision.agent.graph_models import GraphDependencies
from claimvision.agent.graph_nodes import GraphNodes
from claimvision.agent.routing_models import RouteTarget
from claimvision.agent.state import ClaimState

_NODE_TARGETS: Final = tuple(
    target for target in RouteTarget if target is not RouteTarget.END
)


def create_claim_graph(
    dependencies: GraphDependencies,
) -> CompiledStateGraph[ClaimState, None, ClaimState, ClaimState]:
    """Compile a closed graph that borrows but never closes its dependencies."""
    nodes = GraphNodes(dependencies)
    builder = StateGraph(ClaimState)
    builder.add_node("dispatch", nodes.dispatch)
    builder.add_node(RouteTarget.LOAD_CONTEXT.value, nodes.load_context)
    builder.add_node(RouteTarget.ANALYZE_MEDIA.value, nodes.analyze_media)
    builder.add_node(RouteTarget.CHECK_EVIDENCE.value, nodes.check_evidence)
    builder.add_node(RouteTarget.CHECK_HISTORY.value, nodes.check_history)
    builder.add_node(RouteTarget.RETRIEVE_CASES.value, nodes.retrieve_cases)
    builder.add_node(RouteTarget.REASON.value, nodes.reason)
    builder.add_node(RouteTarget.REFLECT.value, nodes.reflect)
    builder.add_node(RouteTarget.FINALIZE.value, nodes.finalize)
    builder.add_node(RouteTarget.FALLBACK.value, nodes.fallback)
    builder.add_edge(START, "dispatch")
    paths: dict[Hashable, str] = {
        target.value: target.value for target in _NODE_TARGETS
    }
    paths[RouteTarget.END.value] = END
    builder.add_conditional_edges("dispatch", dependencies.router.route, paths)
    for target in _NODE_TARGETS:
        builder.add_edge(target.value, "dispatch")
    return builder.compile()
