from abc import ABC, abstractmethod


class BaseAgent(ABC):
    def __init__(self, name: str):
        self.name = name
        self.tool_cost = 0
        self.actions = []
        self.alarm = None

    @abstractmethod
    def reset(self):
        self.tool_cost = 0
        self.actions = []
        self.alarm = None

    @abstractmethod
    def act(self, env) -> dict:
        raise NotImplementedError

    def record_action(self, action: dict, step_result: dict) -> None:
        saved = dict(action)
        saved["cost"] = step_result.get("cost", 0)
        saved["time"] = step_result.get("current_time")
        self.actions.append(saved)
        self.tool_cost += step_result.get("cost", 0)

    def do(self, env, action: dict) -> dict:
        result = env.step(action)
        self.record_action(action, result)
        if action.get("type") == "raise_alarm":
            self.alarm = result["tool_result"]
        return result

    def result(self, episode_id: str, memory_snapshot: dict | None = None) -> dict:
        return {
            "episode_id": episode_id,
            "agent_name": self.name,
            "alarm": self.alarm or {"alarm": False},
            "actions": list(self.actions),
            "total_tool_cost": self.tool_cost,
            "memory_snapshot": memory_snapshot or {},
        }
