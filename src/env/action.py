OBSERVE_CURRENT_WINDOW = "observe_current_window"
GET_RECENT_HISTORY = "get_recent_history"
QUERY_PROCEDURE = "query_procedure"
QUERY_RULE = "query_rule"
QUERY_RULE_DETAIL = "query_rule_detail"
DETECTOR = "detector"
ZOOM_REGION = "zoom_region"
QUERY_SENSOR = "query_sensor"
RAISE_ALARM = "raise_alarm"
CONTINUE = "continue"

VALID_ACTIONS = {
    OBSERVE_CURRENT_WINDOW,
    GET_RECENT_HISTORY,
    QUERY_PROCEDURE,
    QUERY_RULE,
    QUERY_RULE_DETAIL,
    DETECTOR,
    ZOOM_REGION,
    QUERY_SENSOR,
    RAISE_ALARM,
    CONTINUE,
}

REQUIRED_PARAMETERS = {
    ZOOM_REGION: {"target"},
    QUERY_SENSOR: {"device_id"},
    QUERY_RULE_DETAIL: {"rule_id"},
}


def validate_action(action: dict) -> None:
    if not isinstance(action, dict):
        raise ValueError("action must be a dict")
    action_type = action.get("type")
    if action_type not in VALID_ACTIONS:
        raise ValueError(f"unsupported action type: {action_type}")
    for param in REQUIRED_PARAMETERS.get(action_type, set()):
        if param not in action or action[param] is None:
            raise ValueError(f"action type '{action_type}' requires parameter '{param}'")
