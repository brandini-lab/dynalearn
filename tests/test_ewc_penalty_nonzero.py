from types import SimpleNamespace

import torch

from dynalearn.learners.ewc import EWC


class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 1)

    def forward(self, x: torch.Tensor) -> SimpleNamespace:
        out = self.linear(x)
        loss = (out ** 2).mean()
        return SimpleNamespace(loss=loss)


def test_ewc_penalty_nonzero():
    model = DummyModel()
    ewc = EWC(lambda_=1.0)
    ewc.set_reference(model)

    batches = [{"x": torch.randn(4, 2)} for _ in range(3)]
    ewc.estimate_fisher(model, batches, device=torch.device("cpu"))
    assert ewc.ready

    with torch.no_grad():
        for param in model.parameters():
            param.add_(0.5)

    penalty = ewc.penalty(model)
    assert penalty.item() > 0.0
