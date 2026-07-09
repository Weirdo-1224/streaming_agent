import json
from pathlib import Path


def _normalize_window(window: dict) -> dict:
    """Ensure newer optional window fields have safe defaults."""
    normalized = dict(window)
    normalized.setdefault("ambiguous", False)
    normalized.setdefault("possible_events", [])
    normalized.setdefault("tool_hint", None)
    return normalized


def normalize_episode(episode: dict) -> dict:
    """Return an episode dict with optional new fields defaulted.

    This keeps backward compatibility with Stage-1 episodes while allowing
    Stage-2 episodes to include fields like ``ambiguous``,
    ``possible_events``, ``tool_hint``, ``difficulty`` and
    ``expected_behavior``.
    """
    normalized = dict(episode)
    normalized.setdefault("difficulty", "unknown")
    normalized.setdefault("expected_behavior", "")
    if "stream" in normalized:
        normalized["stream"] = [_normalize_window(w) for w in normalized["stream"]]
    return normalized


def load_episode(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        return normalize_episode(json.load(file))


def load_episodes(directory: str | Path) -> list[dict]:
    return [load_episode(path) for path in sorted(Path(directory).glob("*.json"))]
