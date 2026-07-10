import json
from pathlib import Path


STAGE4_FIELDS = {"difficulty_dimensions", "decision_expectation", "tool_policy"}
DECISION_EXPECTATION_FIELDS = {
    "should_seek_evidence",
    "should_alarm",
    "should_defer",
    "expected_outcome_after_tool",
}
TOOL_POLICY_FIELDS = {
    "recommended_tools",
    "acceptable_tools",
    "forbidden_redundant_tools",
}


def _load_paths(directory: Path):
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*.json"))]


def test_stage4_regular_episodes_have_policy_metadata():
    episodes = [episode for episode in _load_paths(Path("data/episodes")) if episode.get("stage") == 4]
    assert len(episodes) == 64
    for episode in episodes:
        assert STAGE4_FIELDS <= set(episode)
        assert DECISION_EXPECTATION_FIELDS <= set(episode["decision_expectation"])
        assert TOOL_POLICY_FIELDS <= set(episode["tool_policy"])
        required_tool_time = episode["tool_policy"].get("required_tool_time")
        if required_tool_time is not None:
            assert isinstance(required_tool_time, int)
        if episode["decision_expectation"]["should_seek_evidence"]:
            assert episode["ground_truth"]["required_tools"]


def test_stage4_holdout_episodes_are_separate_and_complete():
    episodes = _load_paths(Path("data/episodes/holdout"))
    assert len(episodes) == 12
