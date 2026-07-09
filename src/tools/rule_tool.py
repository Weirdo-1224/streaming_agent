class RuleTool:
    def __init__(self, rules: list[dict]):
        self.rules = list(rules)

    def get_rules(self) -> list[dict]:
        return list(self.rules)

    def get_rules_by_trigger_event(self, event: str) -> list[dict]:
        return [rule for rule in self.rules if rule.get("trigger_event") == event]

    def check_preconditions(self, rule: dict, completed_steps: list[str]) -> list[str]:
        completed = set(completed_steps)
        return [step for step in rule.get("required_preconditions", []) if step not in completed]
