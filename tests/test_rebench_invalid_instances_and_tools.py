import pytest

from platoon.issue_resolution import tasks


@pytest.fixture
def fake_dataset(monkeypatch, tmp_path):
    rows = [{"instance_id": f"r{i}", "problem_statement": "fix it"} for i in range(40)]
    monkeypatch.setattr(tasks, "load_dataset", lambda *args, **kwargs: rows)
    monkeypatch.setattr(tasks, "named_agent_server_image_for_instance", lambda instance: "image")
    monkeypatch.setattr(tasks, "create_task_from_instance", lambda instance: instance["instance_id"])
    invalid = tmp_path / "invalid_instance_ids.txt"
    invalid.write_text("r3\nr7\n\nr11\n")
    monkeypatch.setattr(tasks, "INVALID_INSTANCES_FILE", invalid)
    monkeypatch.delenv("SWEREBENCH_KEEP_INVALID", raising=False)
    monkeypatch.delenv("SWEREBENCH_MAX_INSTANCES", raising=False)
    monkeypatch.delenv("SWEREBENCH_INSTANCE_IDS_FILE", raising=False)

    def load():
        monkeypatch.setattr(tasks, "data_loaded", False)
        return tasks.load_data()

    return load


def test_invalid_instances_are_left_out_and_the_rest_keep_their_split(fake_dataset, monkeypatch):
    train, validation = fake_dataset()
    assert set(train) == {f"r{i}" for i in range(40)} - {"r3", "r7", "r11"}
    assert set(validation) <= set(train)
    monkeypatch.setenv("SWEREBENCH_KEEP_INVALID", "1")
    all_train, all_validation = fake_dataset()
    assert len(all_train) == 40
    # The validation draw happens before the exclusion, so every kept instance keeps its split.
    assert set(validation) == set(all_validation) - {"r3", "r7", "r11"}


def test_an_instance_list_keeps_only_listed_valid_instances_in_their_split(fake_dataset, monkeypatch, tmp_path):
    _, all_validation = fake_dataset()
    listed = tmp_path / "subset.txt"
    listed.write_text("r1\nr3\nr5\n\nr20\nr39\nnot_in_dataset\n")
    monkeypatch.setenv("SWEREBENCH_INSTANCE_IDS_FILE", str(listed))
    train, validation = fake_dataset()
    assert set(train) == {"r1", "r5", "r20", "r39"}  # r3 is invalid, not_in_dataset is ignored
    # The validation draw is unchanged, so a listed instance keeps the split it had without the list.
    assert set(validation) == set(all_validation) & set(train)


def test_an_empty_instance_list_is_an_error(fake_dataset, monkeypatch, tmp_path):
    listed = tmp_path / "subset.txt"
    listed.write_text("\n")
    monkeypatch.setenv("SWEREBENCH_INSTANCE_IDS_FILE", str(listed))
    with pytest.raises(RuntimeError):
        fake_dataset()


def test_the_shipped_hard_subset():
    ids = {line.strip() for line in (tasks.INVALID_INSTANCES_FILE.parent / "hard_subset_q3le5_q35f2p05.txt")
           .read_text().splitlines() if line.strip()}
    assert len(ids) == 1698
    assert not ids & tasks.invalid_instance_ids()


def test_the_shipped_invalid_instance_list():
    ids = tasks.invalid_instance_ids()
    assert len(ids) == 470 + 38  # invalid, then too slow for the 300 s test timeout
    assert "Textualize__textual-3896" in ids and "pgmpy__pgmpy-1899" in ids


def test_minimal_tools_drop_think_and_task_tracker():
    from openhands.sdk import LLM

    from platoon.issue_resolution.rollout import prepare_agent

    llm = LLM(model="openai/test", api_key="x", usage_id="test")
    default, minimal = prepare_agent(llm), prepare_agent(llm, minimal_tools=True)
    assert [tool.name for tool in default.tools] == ["terminal", "file_editor", "task_tracker"]
    assert set(default.include_default_tools) == {"FinishTool", "ThinkTool"}
    assert [tool.name for tool in minimal.tools] == ["terminal", "file_editor"]
    assert minimal.include_default_tools == ["FinishTool"]
