from dynalearn.envs.text_tasks import toy_text_tasks


def test_toy_text_tasks_lengths():
    n = 120
    tasks = toy_text_tasks(n_per_task=n)
    assert set(tasks.keys()) == {"task_A", "task_B", "task_C"}
    for name, texts in tasks.items():
        assert len(texts) == n, f"{name} length mismatch"
