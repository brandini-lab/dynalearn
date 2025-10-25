import pytest
from types import SimpleNamespace

from dynalearn.learners.llm_agent import LLMAgent


def test_perplexity_does_not_create_missing_adapter():
    agent = object.__new__(LLMAgent)
    agent.model = SimpleNamespace(peft_config={})
    agent.set_adapter = lambda name: None  # pragma: no cover
    agent.block_size = 8
    agent.tokenizer = None  # not used when the guard triggers

    with pytest.raises(ValueError):
        agent.perplexity("adapter_unseen", ["hello world"], batch_size=2)

    assert "adapter_unseen" not in agent.model.peft_config
