from dynalearn.brain.prefrontal import PrefrontalCortex


def test_replay_mix_ratio_prefers_hippocampus():
    cortex = PrefrontalCortex(replay_ratio=0.3, hippo_priority=0.75)
    buffer_samples = [{"text": f"buffer_{i}"} for i in range(100)]
    hippo_samples = [f"hippo_{i}" for i in range(100)]

    selection = cortex.select_for_replay(buffer_samples, hippo_samples, limit=40)
    stats = cortex.last_replay_mix

    assert len(selection) == 40
    assert stats["hippocampus"] == 30
    assert stats["buffer"] == 10
