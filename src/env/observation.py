from copy import deepcopy


def sanitize_observation(observation: dict) -> dict:
    """Return a detached observation without evaluator-only fields."""
    clean = deepcopy(observation)
    clean.pop("ground_truth", None)
    return clean
