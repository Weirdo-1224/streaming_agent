import json
from pathlib import Path


STAGE4_FIELDS = {"difficulty_dimensions", "decision_expectation"}


def _load_paths(directory: Path):
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*.json"))]


def test_stage4_regular_episodes_have_policy_metadata():
    episodes = [episode for episode in _load_paths(Path("data/episodes")) if episode.get("stage") == 4]
    assert len(episodes) == 64
    for episode in episodes:
        assert STAGE4_FIELDS <= set(episode)
        assert "should_seek_evidence" in episode["decision_expectation"]
        if episode["decision_expectation"]["should_seek_evidence"]:
            assert episode["ground_truth"]["required_tools"]


def test_stage4_holdout_episodes_are_separate_and_complete():
    episodes = _load_paths(Path("data/episodes/holdout"))
    assert len(episodes) == 12
