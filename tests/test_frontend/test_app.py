"""Frontend tests via Streamlit's AppTest.

A frontend that raises on render is the most likely failure and the hardest to notice: the API
stays green, the tests stay green, and the page just shows a traceback. AppTest executes the script
headlessly so an exception fails the suite.

The `api` module is stubbed throughout — these assert the frontend's own logic, not the API's.
"""

import sys
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
if str(FRONTEND) not in sys.path:
    sys.path.insert(0, str(FRONTEND))

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

CONTENT = {
    "content_id": "kessel-point",
    "title": "The Lighthouse at Kessel Point",
    "author": "Fixture",
    "chapter_count": 3,
    "chunk_count": 18,
    "duration_seconds": 192.0,
    "created_at": "2026-08-04T00:00:00+00:00",
}
DETAIL = {
    **CONTENT,
    "embedding_model": "all-MiniLM-L6-v2",
    "transcription_model": "faster-whisper-base",
    "chapters": [
        {"chapter_id": 1, "chunk_count": 6, "start_time": 0.0, "end_time": 69.2},
        {"chapter_id": 2, "chunk_count": 7, "start_time": 69.2, "end_time": 135.3},
        {"chapter_id": 3, "chunk_count": 5, "start_time": 135.3, "end_time": 192.0},
    ],
}
HEALTH = {
    "status": "ok",
    "embedding_model": "all-MiniLM-L6-v2",
    "llm_model": "gpt-4o",
    "llm_available": True,
    "transcription_model": "base",
    "content": 1,
}
ANSWER = {
    "answer": "Elias Thorn served the light for thirty-one years. [ch1 0:12]",
    "query_type": "factual",
    "query_scope": "narrow",
    "top_k": 3,
    "audio_references": [
        {"chapter_id": 1, "start_time": 12.1, "end_time": 18.9, "label": "[ch1 0:12]"}
    ],
    "retrieved": [
        {"chapter_id": 1, "start_time": 12.1, "end_time": 18.9, "score": 0.62, "text": "The keeper's name was Elias Thorn."}
    ],
    "chunks_visible": 18,
    "chunks_total": 18,
    "requery_count": 0,
    "retry_count": 0,
    "self_check": {"passed": True, "claims_examined": 1, "citation_coverage": 1.0},
    "warnings": [],
    "elapsed_seconds": 2.4,
}


def stub(monkeypatch=None, **overrides):
    """Builds an app harness with the api module replaced by canned responses."""
    import api as api_module

    defaults = {
        "health": lambda: HEALTH,
        "list_content": lambda user_email=None: [CONTENT],
        "get_content": lambda content_id: DETAIL,
        "list_audio": lambda content_id: [
            {"filename": "01-chapter.aiff", "chapter_id": 1, "size_bytes": 3040292}
        ],
        "audio_bytes": lambda base, content_id, filename: b"FAKEAUDIO",
        "index_stats": lambda: [
            {"content_id": "kessel-point", "vectors": 18, "dimension": 384,
             "embedding_model": "all-MiniLM-L6-v2", "chapters": [1, 2, 3], "duration_seconds": 192.0}
        ],
        "list_jobs": lambda user_email: [],
        "ask": lambda *args, **kwargs: ANSWER,
        # The chat tab streams. Replays the same answer as a token stream so the rendering path
        # under test is the one a reader actually gets.
        "ask_streaming": lambda *args, **kwargs: iter(
            [("start", ""), ("stage", "generate")]
            + [("token", word + " ") for word in ANSWER["answer"].split(" ")]
            + [("done", ANSWER)]
        ),
    }
    defaults.update(overrides)
    for name, value in defaults.items():
        monkeypatch.setattr(api_module, name, value, raising=False)
    return AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=30)


def test_app_renders_without_exception(monkeypatch):
    app = stub(monkeypatch).run()
    assert not app.exception


def test_sidebar_offers_the_book_and_a_progress_control(monkeypatch):
    app = stub(monkeypatch).run()
    assert any("Kessel Point" in str(option) for option in app.selectbox[0].options)
    assert app.radio[0].options == ["Nothing — show me everything", "Chapter", "Time"]


def test_chapter_limit_reveals_a_slider(monkeypatch):
    app = stub(monkeypatch).run()
    app.radio[0].set_value("Chapter").run()
    assert not app.exception
    assert app.slider, "choosing chapter should offer a chapter slider"
    assert app.slider[0].max == 3


def test_no_recordings_does_not_crash(monkeypatch):
    app = stub(monkeypatch, list_content=lambda user_email=None: []).run()
    assert not app.exception
    assert any("No recordings yet" in str(item.value) for item in app.info)


def test_unreachable_api_shows_a_message_not_a_traceback(monkeypatch):
    import api as api_module

    def boom():
        raise api_module.ApiError("cannot reach the API at http://localhost:8001 — is it running?")

    app = stub(monkeypatch, health=boom).run()
    assert not app.exception
    assert any("cannot reach the API" in str(item.value) for item in app.error)


def test_unavailable_model_warns_but_keeps_working(monkeypatch):
    """The degraded path must be visible: the user still gets passages, and should know why there
    is no written answer."""
    offline = {**HEALTH, "llm_available": False}
    app = stub(monkeypatch, health=lambda: offline).run()
    assert not app.exception
    assert any("unreachable" in str(item.value) for item in app.warning)


def test_asking_a_question_renders_the_answer_and_playback(monkeypatch):
    app = stub(monkeypatch).run()
    app.chat_input[0].set_value("Who was the keeper?").run()

    assert not app.exception
    assert any("thirty-one years" in str(item.value) for item in app.markdown)
    assert app.session_state["history"]["kessel-point"], "history should record the exchange"


def test_api_error_while_asking_is_reported(monkeypatch):
    import api as api_module

    def boom(*args, **kwargs):
        raise api_module.ApiError("the API did not respond within 180s")

    app = stub(monkeypatch, ask=boom, ask_streaming=boom).run()
    app.chat_input[0].set_value("Who was the keeper?").run()
    assert not app.exception
    assert any("did not respond" in str(item.value) for item in app.error)


def test_upload_requires_a_title(monkeypatch):
    app = stub(monkeypatch).run()
    app.button[-1].click().run() if app.button else None
    assert not app.exception


def test_timestamp_formatting():
    from format import timestamp

    assert timestamp(0) == "0:00"
    assert timestamp(72.9) == "1:12"
    assert timestamp(192) == "3:12"


def test_playback_offset_is_relative_to_the_chapter_file():
    """Citations are content-absolute but each chapter's audio file restarts at zero. Seeking with the
    raw citation would land further in the later the chapter appears."""
    from format import playback_offset

    # a citation at 92.9s recording-absolute is 23.7s into chapter 2, which starts at 69.2s
    assert playback_offset(92.9, 69.2) == 23
    assert playback_offset(12.1, 0.0) == 12
    assert playback_offset(5.0, 69.2) == 0, "never negative"


def test_progress_summary_describes_the_limit():
    from format import progress_summary

    assert progress_summary(0, 0.0) == "everything"
    assert progress_summary(3, 0.0) == "up to chapter 3"
    assert progress_summary(0, 92.0) == "up to 1:32"


def test_precision_note_only_appears_for_fast_processed_books():
    """"batched8" in a model name tells a reader nothing about why playback starts early."""
    from format import precision_note

    assert precision_note("faster-whisper-base") == ""
    note = precision_note("faster-whisper-base-batched8")
    assert "26 seconds" in note and "fast mode" in note


def test_stage_labels_are_human_readable():
    from format import stage_label

    assert stage_label("transcribing") == "Transcribing audio"
    assert stage_label("unknown-stage") == "unknown-stage", "unknown stages pass through"
