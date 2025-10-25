class BasalGanglia:
    """Maps tasks to adapters (skills) for routing through the model."""

    def __init__(self, mode: str = "shared"):
        self.mode = mode
        self._routing = {}
        self.adapters = set()
        self._shared_adapter = "adapter_shared"

    def route(self, task_name: str) -> str:
        if self.mode == "shared":
            self._routing.setdefault(task_name, self._shared_adapter)
            return self._shared_adapter
        if task_name not in self._routing:
            self._routing[task_name] = f"adapter_{task_name}"
        return self._routing[task_name]

    def has_adapter(self, name: str) -> bool:
        if self.mode == "shared":
            return self._shared_adapter in self.adapters
        return name in self.adapters

    def ensure_adapter_for_training(self, name: str) -> None:
        if self.mode == "shared":
            self.adapters.add(self._shared_adapter)
        else:
            self.adapters.add(name)

    def drop_adapter(self, name: str) -> None:
        self.adapters.discard(name)

    def adapters(self):
        return list(self.adapters)
