
from services.face_clusterer import PersonCluster
from streamlit.testing.v1 import AppTest


def test_upload_starts_with_explicit_disabled_action():
    app = AppTest.from_file("app.py").run(timeout=20)
    assert not app.exception
    assert app.title[0].value == "Find your people in every photo."
    assert app.button[0].label == "Group photos"
    assert app.button[0].disabled


def test_open_album_rename_and_view_photo():
    app = AppTest.from_file("app.py").run(timeout=20)
    app.session_state["processed"] = True
    app.session_state["processed_photo_count"] = 1
    app.session_state["clusters"] = [PersonCluster("Person 1", ["sample.jpg"])]
    try:
        app.run()
        app.button(key="person_0").click().run()
        assert app.header[0].value == "Person 1"
        app.text_input[0].set_value("Asha")
        next(button for button in app.button if button.label == "Save name").click().run()
        assert app.header[0].value == "Asha"
        app.button(key="photo_0_sample.jpg").click().run()
        assert app.header[0].value == "sample.jpg"
        assert next(button for button in app.button if button.label == "Next photo").disabled
        assert not app.exception
    finally:
        app.session_state["file_handler"].cleanup()


def test_review_faces_when_no_automatic_album_is_safe():
    from types import SimpleNamespace

    app = AppTest.from_file("app.py").run(timeout=20)
    app.session_state["processed"] = True
    app.session_state["processed_photo_count"] = 1
    app.session_state["no_face_filenames"] = ["group.jpg"]
    app.session_state["unclustered_embeddings"] = [
        SimpleNamespace(filename="group.jpg", face_index=index, thumbnail_path=None, facial_area=None)
        for index in range(2)
    ]

    try:
        app.run()
        assert app.info[0].value == "2 faces need review before grouping."
        action = next(button for button in app.button if button.label.startswith("Review unmatched"))
        assert action.type == "button"
        action.click().run()
        assert app.header[0].value == "Unmatched photos"
        app.text_input(key="face_name_group.jpg_0").set_value("Asha")
        next(button for button in app.button if button.label == "Save assignments").click().run()
        assert not app.exception
        assert app.session_state["clusters"][0].label == "Asha"
        assert [face.face_index for face in app.session_state["unclustered_embeddings"]] == [1]
        assert app.session_state["no_face_filenames"] == ["group.jpg"]
    finally:
        app.session_state["file_handler"].cleanup()
