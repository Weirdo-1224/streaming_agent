from src.agents.base_agent import BaseAgent
from src.env.action import CONTINUE, OBSERVE_CURRENT_WINDOW, QUERY_RULE, RAISE_ALARM


class SummaryAgent(BaseAgent):
    def __init__(self):
        super().__init__("SummaryAgent")
        self.event_history = []
        self.text_summary = ""
        self.evidence_history = []

    def reset(self):
        self.tool_cost = 0
        self.actions = []
        self.alarm = None
        self.event_history = []
        self.text_summary = ""
        self.evidence_history = []

    def act(self, env) -> dict:
        obs_result = self.do(env, {"type": OBSERVE_CURRENT_WINDOW})
        observation = obs_result["tool_result"]
        event = observation["observed_event"]
        self.event_history.append(event)
        self.evidence_history.append(observation["t"])
        self.text_summary = " -> ".join(self.event_history)

        rules = self.do(env, {"type": QUERY_RULE})["tool_result"]
        for rule in rules:
            if rule.get("trigger_event") != event:
                continue
            missing = [step for step in rule.get("required_preconditions", []) if step not in self.event_history[:-1]]
            if missing:
                return self.do(
                    env,
                    {
                        "type": RAISE_ALARM,
                        "reason": f"{event} missing preconditions: {', '.join(missing)}",
                        "evidence": self.evidence_history,
                        "violation_type": env.task_type,
                        "missing_preconditions": missing,
                        "risk_score": 0.7,
                        "violated_rule": rule.get("rule_id"),
                    },
                )
        return self.do(env, {"type": CONTINUE})
