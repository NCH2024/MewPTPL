import json

import numpy as np
import pytest
from PIL import Image

from ai.audit import audit
from ai.dataset import COLUMNS, LENGTH, has_labels, is_holdout, read_session, split
from ai.inference import Action, Inference
from ai.trainer import train
from tests.test_planet import screen


def dataset(root, n=48):
    root.mkdir()
    with (root / "actions.jsonl").open("w") as log:
        for i in range(n):
            name = f"{i}.jpg"
            Image.new("RGB", (64, 48), (5 * i, 22, 13)).save(root / name)
            row = {
                "image": name,
                "t_ms": i * 125,
                "keys": ["w"] if i % 2 else [],
                "fps": 8,
                "mouse": [i, 0],
                "events": [[i * 125 - 2, "tab", True], [i * 125 - 1, "tab", False]]
                if i % 3 == 1
                else [],
            }
            log.write(json.dumps(row) + "\n")
    return root


def test_audit_and_map_exclusion(tmp_path):
    folder = dataset(tmp_path / "session")
    Image.fromarray(screen()).save(folder / "15.jpg", quality=95)
    original = (folder / "actions.jsonl").read_bytes()
    report = audit(folder)
    assert report["map_frames"] == 1 and report["errors"] == 0
    assert report["mouse_moves"] == 46 and report["press"]["tab"] == 16
    train, _ = split([folder])
    assert all(not (seq[0].time <= 15 * 125 <= seq[-1].time) for seq in train.windows)
    (folder / "5.jpg").write_bytes((folder / "4.jpg").read_bytes())
    (folder / "7.jpg").write_bytes(b"bad jpeg")
    report = audit(folder)
    assert report["errors"] == 1 and report["duplicates"] == 1
    assert original == (folder / "actions.jsonl").read_bytes()


def test_labels_and_split(tmp_path):
    root = dataset(tmp_path / "session")
    data, val = split([root])
    assert data.windows[-1][-1].time < val.windows[0][0].time
    row = read_session(root)[1]
    assert row.action[COLUMNS.index("tap:tab")] == row.action[0] == 1
    assert not row.action[COLUMNS.index("tab")]
    (root / "0.jpg").unlink()
    with pytest.raises(ValueError, match="dòng 1"):
        read_session(root)
    with pytest.raises(ValueError):
        split([])


def test_holdout_never_enters_training_or_validation(tmp_path):
    train = dataset(tmp_path / "train")
    test = dataset(tmp_path / "test")
    (tmp_path / "holdout").mkdir()
    (tmp_path / "holdout" / "test.txt").touch()
    assert is_holdout(test) and not is_holdout(train)
    for folders in ([test], [train, test], [test, train]):
        with pytest.raises(ValueError, match="kiểm thử"):
            split(folders)


def test_image_only_sessions_are_skipped(tmp_path):
    log = tmp_path / "actions.jsonl"
    log.write_text('{"keys":[],"events":[],"mouse":[0,0]}\n')
    assert not has_labels(tmp_path)
    log.write_text('{"keys":[],"events":[[14,"tab",true],[24,"tab",false]]}\n')
    assert has_labels(tmp_path)


def test_train_export_inference(tmp_path):
    folders = [dataset(tmp_path / x, 12) for x in ("train", "val")]
    for label, color in [("tree", "green"), ("background", "black")]:
        path = tmp_path / "icons" / label
        path.mkdir(parents=True)
        Image.new("RGB", (50, 50), color).save(path / "img.png")
    result = train(folders, "tiny", 1, tmp_path / "models", icons=tmp_path / "icons")
    policy = Inference(result)
    for _ in range(LENGTH):
        action = policy.predict(
            np.zeros((80, 80, 3), np.uint8), Action(), [0, 0, 0.5, 0.5]
        )
    assert isinstance(action, Action) and policy.icon
    assert action.held <= {"w"} and action.taps <= {"tab"}
    assert (result / "best.pt").is_file()
    assert action.mouse[1] == 0


def test_timestamp_gap_and_corruption(tmp_path):
    root = dataset(tmp_path / "s")
    path = root / "actions.jsonl"
    lines = path.read_text().splitlines()
    rows = list(map(json.loads, lines))
    for row in rows[15:]:
        row["t_ms"] += 2000
    path.write_text("\n".join(map(json.dumps, rows)))
    examples, _ = split([root])
    assert all(w[-1].time - w[0].time == 1000 for w in examples.windows)
    path.write_text("broken")
    with pytest.raises(ValueError, match="dòng 1"):
        read_session(root)


def test_bad_model(tmp_path):
    (tmp_path / "metadata.json").write_text("{}")
    with pytest.raises(ValueError, match="không tương thích"):
        Inference(tmp_path)


def test_spawn_training(tmp_path):
    import multiprocessing

    from ai.trainer import worker

    ctx = multiprocessing.get_context("spawn")
    folders = [dataset(tmp_path / x, 12) for x in ("train", "val")]
    out = tmp_path / "exports"
    messages = ctx.Queue()
    # Keep the event alive while the spawned process opens the semaphore.
    cancel = ctx.Event()
    task = ctx.Process(
        target=worker, args=(folders, "tiny", 1, False, False, messages, cancel, out)
    )
    task.start()
    task.join(60)
    if task.is_alive():
        task.terminate()
        task.join(5)
        pytest.fail("Worker timed out")
    assert task.exitcode == 0
    files = list(out.glob("*/model.onnx"))
    assert len(files) == 1
    assert Inference(files[0].parent).fps == 8
    messages.close()
