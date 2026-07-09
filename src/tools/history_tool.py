class HistoryTool:
    def __init__(self, history: list[dict]):
        self.history = list(history)

    def get_recent_history(self, k: int) -> list[dict]:
        return self.history[-k:]

    def get_evidence_by_times(self, times: list[int]) -> list[dict]:
        wanted = set(times)
        return [item for item in self.history if item.get("t") in wanted]
