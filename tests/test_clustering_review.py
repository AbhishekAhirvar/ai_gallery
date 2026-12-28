import numpy as np
from types import SimpleNamespace

from services.face_clusterer import FaceClusterer


def face(filename, embedding):
    return SimpleNamespace(
        filename=filename, thumbnail_path=None, embedding=np.array(embedding)
    )


def test_cooccurrence_sends_entire_proposal_to_review():
    faces = [
        face("group.jpg", (1.0, 0.02)),
        face("group.jpg", (1.0, 0.03)),
        face("portrait.jpg", (1.0, 0.04)),
        face("guest-a.jpg", (0.02, 1.0)),
        face("guest-b.jpg", (0.03, 1.0)),
        face("guest-c.jpg", (0.04, 1.0)),
    ]

    albums, review = FaceClusterer().cluster(faces)

    assert [album.filenames for album in albums] == [["guest-a.jpg", "guest-b.jpg", "guest-c.jpg"]]
    assert [id(item) for item in review] == [id(item) for item in faces[:3]]
    assert {id(item) for album in albums for item in album.embeddings}.isdisjoint(
        id(item) for item in review
    )
