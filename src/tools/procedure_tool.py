class ProcedureTool:
    def __init__(self, procedure: list[str]):
        self.procedure = list(procedure)

    def get_procedure(self) -> list[str]:
        return list(self.procedure)

    def get_expected_next_step(self, completed_steps: list[str]) -> str | None:
        completed = set(completed_steps)
        for step in self.procedure:
            if step not in completed:
                return step
        return None

    def is_step_in_order(self, step: str, completed_steps: list[str]) -> bool:
        expected = self.get_expected_next_step(completed_steps)
        return expected is None or step == expected
