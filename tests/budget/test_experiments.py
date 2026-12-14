import copy
from cegraph.budget.experiments import fixture_graph, fixture_tasks, run_suite, replay_suite


def test_pinned_fixture_is_real_pre_extension_source_and_split_is_explicit():
    graph, manifest = fixture_graph()
    assert manifest["commit"] == "79cb2e39252ffb5b5a91f61d49915170f4627644"
    calibration, evaluation = fixture_tasks(graph)
    assert {t.group for t in calibration}.isdisjoint(t.group for t in evaluation)
    assert any(not t.gold for t in evaluation)
    assert all(t.gold or t.no_gold_reason for t in calibration+evaluation)


def test_small_retained_protocol_replays_and_keeps_negative_controls():
    report = run_suite([96], max_candidates=4)
    assert len(report["rows"]) == 40
    assert replay_suite(report)["valid"]
    assert any(row["split"] == "source_removed" for row in report["rows"])
    assert any(row["metrics"]["has_gold"] is False for row in report["rows"])
    assert all(row["certificate"]["context"]["tokens"] <= row["budget"] for row in report["rows"])
    altered = copy.deepcopy(report)
    altered["rows"][0]["metrics"]["complete_gold_recovered"] = "fabricated"
    assert not replay_suite(altered)["valid"]
