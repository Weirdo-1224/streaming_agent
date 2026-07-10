from copy import deepcopy


HIDDEN_TOOL_RESULTS_KEY = "hidden_tool_results"
GROUND_TRUTH_KEY = "ground_truth"


def sanitize_observation(observation: dict, *, include_history: bool = False) -> dict:
    """Return a detached observation without evaluator-only fields.

    By default removes ``ground_truth`` and all ``hidden_tool_results``.
    When ``include_history`` is True, preserves ``hidden_tool_results["history"]``
    if it exists (used by ``get_recent_history``).
    """
    clean = deepcopy(observation)
    clean.pop(GROUND_TRUTH_KEY, None)

    hidden = clean.pop(HIDDEN_TOOL_RESULTS_KEY, None)
    if include_history and hidden is not None:
        history = hidden.get("history")
        if history is not None:
            clean[HIDDEN_TOOL_RESULTS_KEY] = {"history": deepcopy(history)}

    return clean
