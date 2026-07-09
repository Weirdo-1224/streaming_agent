OBSERVE_CURRENT_WINDOW = "observe_current_window"
GET_RECENT_HISTORY = "get_recent_history"
QUERY_PROCEDURE = "query_procedure"
QUERY_RULE = "query_rule"
DETECTOR = "detector"
RAISE_ALARM = "raise_alarm"
CONTINUE = "continue"

VALID_ACTIONS = {
    OBSERVE_CURRENT_WINDOW,
    GET_RECENT_HISTORY,
    QUERY_PROCEDURE,
    QUERY_RULE,
    DETECTOR,
    RAISE_ALARM,
    CONTINUE,
}


def validate_action(action: dict) -> None:
    if not isinstance(action, dict):
        raise ValueError("action must be a dict")
    action_type = action.get("type")
    if action_type not in VALID_ACTIONS:
        raise ValueError(f"unsupported action type: {action_type}")
