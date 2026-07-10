import json
from pathlib import Path


STAGE3_TASK_TYPES = {
    "partial_observation_violation",
    "conflicting_state_episode",
    "delayed_evidence_episode",
    "distractor_rule_episode",
    "active_recheck_required",
}

REQUIRED_STAGE3_METADATA_FIELDS = {
    "ambiguous",
    "possible_events",
    "tool_hint",
    "difficulty",
    "expected_behavior",
}


def _episode_has_field(episode: dict, field: str) -> bool:
    if field in episode:
        return True
    return any(field in window for window in episode.get("stream", []))


def test_stage3_episodes_include_required_metadata_fields():
    episodes = []
    for path in sorted(Path("data/episodes").glob("*.json")):
        with path.open("r", encoding="utf-8") as file:
            episode = json.load(file)
        if episode.get("task_type") in STAGE3_TASK_TYPES:
            episodes.append(episode)

    assert len(episodes) == 10

    missing = {}
    for episode in episodes:
        missing_fields = [
            field
            for field in sorted(REQUIRED_STAGE3_METADATA_FIELDS)
            if not _episode_has_field(episode, field)
        ]
        if not episode.get("ground_truth", {}).get("required_tools"):
            missing_fields.append("ground_truth.required_tools")
        if missing_fields:
            missing[episode["episode_id"]] = missing_fields

    assert missing == {}

