import json

import pytest

pytestmark = pytest.mark.train_extra


def test_serial_selection_and_restart(tmp_path, monkeypatch):
    from hma.extraction import queue

    trained = []
    compared = []

    def train(path, updates, seconds, seed, stage):
        path.mkdir()
        trained.append(seed)
        policy = path / "step.zip"
        policy.write_text(str(seed))
        checkpoint = dict(file=policy.name, sha256=queue.digest(policy))
        queue.write(path / "run.json", dict(status="complete", checkpoints=[checkpoint]))

    def compare(path, reference, policy, cases, stage):
        path.mkdir()
        seed = int(policy.read_text())
        compared.append(seed)
        if len(compared) == 1:
            raise KeyboardInterrupt

        def result(file):
            return dict(
                sha256=queue.digest(file), trials=[dict(case=i, final_rad=0.1) for i in cases]
            )

        queue.write(
            path / "comparison.json",
            dict(
                incumbent=result(reference),
                candidate=result(policy),
                decision="retain" if seed == 1 else "advance",
            ),
        )

    monkeypatch.setattr(queue, "train", train)
    monkeypatch.setattr(queue, "compare", compare)
    reference = tmp_path / "ref.zip"
    reference.write_text("0")
    path = tmp_path / "runs"
    args = (path, reference, [1, 2], [[1, 1, 20], [2, 1, 20]])
    with pytest.raises(KeyboardInterrupt):
        queue.queue(*args)
    assert trained == [1]
    result = queue.queue(*args)
    assert trained == [1, 2] and compared == [1, 1, 2]
    assert result["decision"] == "advance"
    assert result["attempts"][0]["reason"] == "retain"
    assert result["best"] == result["attempts"][1]["sha256"]
    assert queue.queue(*args) == result
    assert trained == [1, 2] and compared == [1, 1, 2]
    assert json.loads((path / "result.json").read_text()) == result
    reference.write_text("changed")
    with pytest.raises(ValueError, match="configuration"):
        queue.queue(*args)


def test_incomplete_cannot_advance(tmp_path):
    from hma.extraction.queue import queue, rank

    item = dict(trials=[dict(case=1, final_rad=0.01)])
    assert rank(dict(decision="advance", candidate=item, incumbent=item), [1, 2]) == (
        None,
        "incomplete",
    )
    ref = tmp_path / "ref.zip"
    ref.write_text("ref")
    path = tmp_path / "queue"
    (path / "candidate-0").mkdir(parents=True)
    (path / "candidate-0" / "run.json").write_text(
        json.dumps(dict(status="stopped", reason="budget"))
    )
    result = queue(path, ref, [1], [[1, 1, 20]])
    assert result["decision"] == "retain" and result["attempts"][0]["reason"] == "budget"
