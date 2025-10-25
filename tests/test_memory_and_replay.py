import numpy as np

from dynalearn.brain.hippocampus import Hippocampus
from dynalearn.learners.replay import ReplayBuffer


def test_replay_buffer_reservoir_sampling():
    buffer = ReplayBuffer(capacity=10)
    for idx in range(100):
        buffer.add({"text": f"sample-{idx}", "task": "task_A"})
    assert len(buffer) == 10
    sample = buffer.sample(5)
    assert len(sample) == 5
    assert all("text" in item for item in sample)


def test_hippocampus_compression():
    hippo = Hippocampus(dim=4)
    embeddings = np.random.randn(50, 4).astype(np.float32)
    payloads = [{"text": f"text-{i}"} for i in range(50)]
    hippo.encode(embeddings, payloads)
    assert hippo.size() == 50
    hippo.compress(max_entries=25, coreset_k=20)
    assert hippo.size() <= 25
