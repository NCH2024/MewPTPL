import json

import numpy as np
import pytest
from PIL import Image

from ai import evaluate_regions as evaluate
from ai.plant_icons import feature, fit, ranking, train


def icon(color):
    image = Image.new("RGBA", (64, 64))
    image.paste(color, (8, 10, 56, 54))
    return image


def test_icon_prediction_and_alpha():
    images = [icon("red"), icon("yellow"), icon("blue")]
    w = fit(images)
    assert np.isfinite(w).all()
    for i, img in enumerate(images):
        assert ranking(img.resize((20, 20)), w)[0] == i
    for img in [Image.new("RGB", (20, 20)), Image.new("RGBA", (20, 20))]:
        with pytest.raises(ValueError):
            feature(img)


def test_no_reused_icon_file(tmp_path):
    (tmp_path / "icons").mkdir()
    (tmp_path / "compare").mkdir()
    for folder in ["icons", "compare"]:
        icon("green").save(tmp_path / folder / "1.webp")
    (tmp_path / "sources.json").write_text(
        json.dumps([{"id": "1", "crosscheck": "url"}])
    )
    with pytest.raises(ValueError, match="identical"):
        train(tmp_path)


def test_one_to_one_scoring():
    a = [0, 0, 20, 20]
    assert evaluate.match([a], [a, a]) == [[0, 0, 1.0]]
    assert evaluate.match([a], [[0, 0, 20, 10]]) == [[0, 0, 0.5]]
    assert not evaluate.match([a], [[0, 0, 20, 9]])
    assert evaluate.metrics(0, 0, 0)["recall"] is None
    assert evaluate.metrics(0, 0, 2)["recall"] == 0
    assert evaluate.metrics(2, 4, 3)["precision"] == 0.5


def test_no_locked_session_access(tmp_path, monkeypatch):
    class Offline:
        class regions:
            labels = ("test",)

        def close(self):
            pass

    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    monkeypatch.setattr(evaluate, "Detector", Offline)
    (tmp_path / "holdout").mkdir()
    (tmp_path / "holdout" / "locked.txt").touch()
    path = tmp_path / "ann.json"
    for img in ["locked/frame.jpg", "locked/sub/frame.jpg", "../other/frame.jpg"]:
        path.write_text(json.dumps([{"image": img, "boxes": []}]))
        with pytest.raises(ValueError, match="reserved"):
            evaluate.evaluate(path, tmp_path / "out")
