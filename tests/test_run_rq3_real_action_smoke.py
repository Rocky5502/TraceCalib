from scripts.run_rq3_real_action_smoke import SOURCE_RUNS, _directive
from tracecalib.control.rq3 import Action


def test_smoke_actions_are_bounded_and_adapter_specific() -> None:
    assert _directive("agentless").action is Action.BROADEN_RETRIEVAL
    assert _directive("mini_swe_agent").action is Action.REPLAN
    assert SOURCE_RUNS["agentless"]["run_id"] != SOURCE_RUNS["mini_swe_agent"]["run_id"]
