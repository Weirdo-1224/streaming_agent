import json
from pathlib import Path


def load_episode(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def load_episodes(directory: str | Path) -> list[dict]:
    return [load_episode(path) for path in sorted(Path(directory).glob("*.json"))]
