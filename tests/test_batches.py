import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from services.batches import process_batches
from services.file_handler import FileHandler


class Detector:
    def __init__(self):
        self.calls = []

    def extract_embeddings(self, images, names):
        assert len(images) == len(names) > 0
        self.calls.append(tuple(names))
        self.failed_files = {"failed"} & set(names)
        return [SimpleNamespace(filename=n) for n in names if n not in ("empty", "failed")]


def test_mixed_failures_and_final_flush():
    photos = [SimpleNamespace(filename=n) for n in ("a", "empty", "failed", "b", "bad")]
    def decode(photo):
        if photo.filename == "bad":
            raise OSError()
        return photo.filename

    progress = []
    detector = Detector()
    result = process_batches(photos, detector, progress.append, 3, 2, decode)
    assert detector.calls == [("a", "empty", "failed"), ("b",)]
    assert [x.filename for x in result.embeddings] == ["a", "b"]
    assert result.no_face == ["empty"]
    assert set(result.failed) == {"failed", "bad"}
    assert progress == [3, 5]


@pytest.mark.parametrize("size", [1, 64, 65, 1000])
def test_bounded_prefetch(size):
    consumed = []
    def files():
        for i in range(size):
            consumed.append(i)
            yield SimpleNamespace(filename=str(i))

    def progress(done):
        assert len(consumed) <= done + 8

    detector = Detector()
    result = process_batches(files(), detector, progress, decode=lambda photo: photo.filename)
    assert len(result.embeddings) == size
    assert all(len(call) <= 64 for call in detector.calls)


def test_zip_decode_and_cleanup():
    data = io.BytesIO()
    data.name = "album.zip"
    with zipfile.ZipFile(data, "w") as archive:
        for folder in ["one", "two"]:
            archive.writestr(folder + "/a.png", cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes())
        archive.writestr("broken.png", b"bad")
    data.seek(0)
    handler = FileHandler()
    root = Path(handler.temp_dir)
    try:
        files = handler.extract_images_from_uploads([data])
        result = process_batches(files, Detector(), lambda done: None)
        assert result.failed == ["broken.png"]
        assert [f.filename for f in result.embeddings] == ["a.png", "a_1.png"]
    finally:
        handler.cleanup()
    assert not root.exists()


def test_normalized_clusters_ignore_magnitude():
    from services.face_clusterer import FaceClusterer
    faces = [
        SimpleNamespace(filename=str(i), thumbnail_path=None, embedding=np.array(pair, float))
        for i, pair in enumerate([(1, 0), (100, 1), (10, .2), (0, 1), (1, 100), (.2, 10)])
    ]
    clusterer = FaceClusterer()
    assert clusterer.cluster(faces[:1]) == ([], faces[:1])
    groups, noise = clusterer.cluster(faces)
    assert not noise
    assert sorted(sorted(group.filenames) for group in groups) == [["0", "1", "2"], ["3", "4", "5"]]
    assert faces[1].embedding[0] == 100


@pytest.mark.parametrize("size,workers", [(0, 1), (-1, 1), (1, 0), (1, -1)])
def test_bad_configuration_never_reads_uploads(size, workers):
    def files():
        pytest.fail("consumed a file before validating limits")
        yield
    with pytest.raises(ValueError, match="Invalid batch"):
        process_batches(files(), Detector(), pytest.fail, batch_size=size, workers=workers)


def test_empty_upload_is_idle():
    detector = Detector()
    result = process_batches([], detector, pytest.fail)
    assert not detector.calls
    assert not (result.embeddings or result.failed or result.no_face)


def test_workers_finishing_out_of_order_preserve_file_order():
    from threading import Event

    second_started = Event()
    def decode(photo):
        if photo.filename == "first":
            assert second_started.wait(5)
        else:
            second_started.set()
        return photo.filename

    files = [SimpleNamespace(filename=name) for name in ("first", "second", "third")]
    progress = []
    detector = Detector()
    result = process_batches(files, detector, progress.append, batch_size=2, workers=2, decode=decode)
    assert detector.calls == [("first", "second"), ("third",)]
    assert [f.filename for f in result.embeddings] == ["first", "second", "third"]
    assert progress == [2, 3]


def test_all_unreadable_finishes_without_inference():
    detector = Detector()
    progress = []
    files = [SimpleNamespace(filename=str(i), read=lambda: b"broken") for i in range(3)]
    result = process_batches(files, detector, progress.append, batch_size=2)
    assert result.failed == ["0", "1", "2"]
    assert not result.no_face and not detector.calls
    assert progress == [3]
