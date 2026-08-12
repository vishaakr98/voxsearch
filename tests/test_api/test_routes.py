import io
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.api import deps as deps_module
from app.api.deps import Services, make_content_id
from app.config import Settings
from app.main import create_app
from app.services.job_service import JobStore
from app.services.metadata_service import MetadataStore
from tests.conftest import RecordingFakeChat, label_every_excerpt


@pytest.fixture
def services(tmp_path, embedder, kessel_chunks):
    """A container wired to temporary storage, a scripted LLM, and one pre-ingested content.

    Skips transcription: it is covered by test_transcription, and a real Whisper run would make
    every API test take seconds.
    """
    settings = Settings(
        data_dir=tmp_path / "data",
        faiss_store_dir=tmp_path / "faiss",
        database_path=tmp_path / "data" / "test.db",
    )
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.faiss_store_dir.mkdir(parents=True, exist_ok=True)

    container = Services(
        settings=settings,
        metadata=MetadataStore(settings.database_path),
        jobs=JobStore(settings.database_path),
        embedder=embedder,
        llm=RecordingFakeChat(handlers={"RelevanceVerdicts": label_every_excerpt("answers")}),
    )
    container.metadata.upsert_content(
        content_id="kessel-point",
        title="The Lighthouse at Kessel Point",
        chunks=kessel_chunks,
        author="Fixture",
        user_email="reader@example.com",
        embedding_model=embedder.model_name,
        transcription_model="fixture",
    )
    return container


@pytest.fixture
def client(services):
    with TestClient(create_app(services=services)) as test_client:
        yield test_client


@pytest.fixture
def fail_open_client(services):
    """A client whose model answers no structured schema, so several nodes fail open at once.

    The default `services` model handles RelevanceVerdicts, so a happy-path question finishes with
    an empty `errors` list — and an empty list cannot tell an accumulating reducer apart from a
    shallow merge that overwrites it. Dropping every handler makes the double return
    None throughout, so `analyse_query` and `score_relevance` each append their fail-open string.
    Two writers is the minimum that makes the difference observable.

    The graph is compiled lazily from `services.llm`, so replacing it before the first request is
    enough; nothing at startup touches `Services.graph`.
    """
    services.llm = RecordingFakeChat()
    with TestClient(create_app(services=services)) as test_client:
        yield test_client


def test_content_id_is_readable_and_unique():
    first = make_content_id("The Lighthouse at Kessel Point")
    second = make_content_id("The Lighthouse at Kessel Point")
    assert first.startswith("the-lighthouse-at-kessel-point-")
    assert first != second, "two uploads of one title must not collide"


def test_content_id_survives_a_hostile_title():
    assert make_content_id("../../etc/passwd").startswith("etc-passwd-")
    assert "/" not in make_content_id("a/b/c")


def test_health_reports_component_state(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["embedding_model"] == "all-MiniLM-L6-v2"
    assert body["llm_available"] is True
    assert body["content"] == 1


def test_list_books(client):
    content = client.get("/content").json()
    assert len(content) == 1
    assert content[0]["content_id"] == "kessel-point"
    assert content[0]["chapter_count"] == 3
    assert content[0]["chunk_count"] > 0


def test_list_books_filters_by_user(client):
    assert len(client.get("/content", params={"user_email": "reader@example.com"}).json()) == 1
    assert client.get("/content", params={"user_email": "nobody@example.com"}).json() == []


def test_book_detail_includes_chapters(client):
    body = client.get("/content/kessel-point").json()
    assert [c["chapter_id"] for c in body["chapters"]] == [1, 2, 3]
    assert all(c["end_time"] > c["start_time"] for c in body["chapters"])
    assert body["transcription_model"] == "fixture"


def test_unknown_book_is_404(client):
    assert client.get("/content/nope").status_code == 404


def test_ask_returns_an_answer_with_citations(client):
    response = client.post(
        "/qa/ask", json={"query": "Who was the keeper?", "content_id": "kessel-point"}
    )
    assert response.status_code == 200
    body = response.json()

    assert body["answer"]
    assert body["query_type"] == "factual"
    assert body["retrieved"]
    assert body["audio_references"]
    assert body["chunks_visible"] == body["chunks_total"]
    assert body["elapsed_seconds"] >= 0


def test_ask_applies_the_spoiler_filter(client):
    body = client.post(
        "/qa/ask",
        json={
            "query": "What happened to the Marianne?",
            "content_id": "kessel-point",
            "until_chapter": 1,
        },
    ).json()

    assert body["chunks_visible"] < body["chunks_total"]
    assert all(chunk["chapter_id"] == 1 for chunk in body["retrieved"])
    assert not any("Marianne" in chunk["text"] for chunk in body["retrieved"])


def sse_events(response) -> list[tuple[str, str]]:
    """Parses an SSE body into (event, data) pairs."""
    events = []
    for block in response.text.split("\n\n"):
        if not block.strip():
            continue
        kind = data = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                kind = line[7:]
            elif line.startswith("data: "):
                data = line[6:]
        events.append((kind, data))
    return events


def test_ask_stream_delivers_tokens_before_the_final_payload(client):
    """The whole answer takes tens of seconds; the first token should not."""
    response = client.post(
        "/qa/ask/stream", json={"query": "Who was the keeper?", "content_id": "kessel-point"}
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = sse_events(response)
    kinds = [kind for kind, _ in events]

    assert "token" in kinds, "the answer must arrive as it is generated"
    assert kinds[-1] == "done", "the stream must end with the complete payload"
    assert kinds.index("token") < kinds.index("done"), "tokens must precede the final payload"
    assert "start" in kinds, "a fresh generation must be signalled so the reader can reset"


def test_ask_stream_final_payload_matches_the_blocking_endpoint(client):
    """A caller that cannot stream loses the wait, not the answer."""
    body = {"query": "Who was the keeper?", "content_id": "kessel-point"}
    blocking = client.post("/qa/ask", json=body).json()
    streamed = json.loads(
        next(data for kind, data in sse_events(client.post("/qa/ask/stream", json=body)) if kind == "done")
    )

    for field in (
        "answer",
        "query_type",
        "chunks_visible",
        "chunks_total",
        "audio_references",
        # The counters and the warning list are reduced state rather than plain assignments, so
        # they are where the two endpoints are most likely to drift apart. See
        # test_ask_stream_accumulates_warnings_like_the_blocking_endpoint for the case that has
        # more than one writer; on this happy path they agree at zero.
        "warnings",
        "requery_count",
        "retry_count",
    ):
        assert streamed[field] == blocking[field], f"{field} differs between the two endpoints"


def test_ask_stream_accumulates_warnings_like_the_blocking_endpoint(fail_open_client):
    """Every fail-open warning must survive to the streamed payload, not just the last one.

    `errors` is declared `Annotated[list[str], operator.add]` (states.py:51), so the graph's own
    answer is the concatenation of what each node appended. `/qa/ask` reads that reduced state
    directly. `/qa/ask/stream` rebuilds it by shallow-merging `stream_mode="updates"` payloads
    (routes.py:444), and a shallow merge *assigns* the key rather than reducing it — so the last
    node to append silently discards every earlier warning.

    This is a real user-visible divergence: the same question answered through two endpoints
    reports a different number of things that went wrong.
    """
    body = {"query": "Who was the keeper?", "content_id": "kessel-point"}
    blocking = fail_open_client.post("/qa/ask", json=body).json()
    streamed = json.loads(
        next(
            data
            for kind, data in sse_events(fail_open_client.post("/qa/ask/stream", json=body))
            if kind == "done"
        )
    )

    assert len(blocking["warnings"]) >= 2, (
        "the fixture is meant to make at least two nodes fail open; with fewer than two writers "
        "this test cannot distinguish an accumulating reducer from a shallow merge"
    )
    assert streamed["warnings"] == blocking["warnings"]


def test_the_graph_is_compiled_once_under_concurrent_first_use(services, monkeypatch):
    """Two simultaneous first requests must share one compiled graph.

    `Services.graph` (deps.py:81-85) is an unguarded lazy property: it tests `self._graph is None`
    and then assigns, with no lock between. Two requests arriving together on a cold process can
    both pass the test and both compile, and one of them then answers from a graph that is not the
    one cached — wasted work at best, and two divergent objects if either ever holds state.

    The window is nanoseconds wide in practice, so this test widens it deliberately rather than
    racing and hoping: `build_query_graph` is made slow, which makes the interleaving reliable
    instead of occasional. A flaky test for a real defect is worse than no test.
    """
    compiles: list[float] = []
    real_build = deps_module.build_query_graph

    def slow_build(*args, **kwargs):
        compiles.append(time.perf_counter())
        time.sleep(0.05)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(deps_module, "build_query_graph", slow_build)

    grabbed: list[object] = []
    threads = [threading.Thread(target=lambda: grabbed.append(services.graph)) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(compiles) == 1, f"the graph was compiled {len(compiles)} times, not once"
    assert grabbed[0] is grabbed[1], "concurrent callers received different graph objects"


def test_ask_stream_reports_the_stages_it_passes_through(client):
    stages = [
        json.loads(data)
        for kind, data in sse_events(
            client.post("/qa/ask/stream", json={"query": "Who?", "content_id": "kessel-point"})
        )
        if kind == "stage"
    ]
    assert "generate" in stages
    assert "faiss_search" in stages


def test_ask_stream_on_an_unknown_book_is_404(client):
    response = client.post("/qa/ask/stream", json={"query": "x", "content_id": "nope"})
    assert response.status_code == 404


def test_ask_on_an_unknown_book_is_404(client):
    response = client.post("/qa/ask", json={"query": "anything", "content_id": "nope"})
    assert response.status_code == 404


def test_ask_rejects_an_empty_query(client):
    assert client.post("/qa/ask", json={"query": "", "content_id": "kessel-point"}).status_code == 422


def test_ask_rejects_negative_progress(client):
    response = client.post(
        "/qa/ask",
        json={"query": "x", "content_id": "kessel-point", "until_chapter": -1},
    )
    assert response.status_code == 422


def test_index_stats(client):
    stats = client.get("/vector-db/stats").json()
    assert len(stats) == 1
    assert stats[0]["dimension"] == 384
    assert stats[0]["chapters"] == [1, 2, 3]

    single = client.get("/vector-db/stats/kessel-point").json()
    assert single["vectors"] == stats[0]["vectors"]


def test_index_stats_for_unknown_book_is_404(client):
    assert client.get("/vector-db/stats/nope").status_code == 404


def test_index_stats_does_not_load_or_rebuild_indexes(client, services):
    """The endpoint reports on indexes without touching them.

    It used to call `index_for` per recording, which pulled the whole library into a cache nothing
    evicted — and, for any recording whose index file was missing, re-embedded it synchronously inside
    the request. Opening the admin page could therefore re-embed the entire library.
    """
    directory = services.settings.faiss_store_dir / "kessel-point"
    assert not directory.exists(), "fixture stored no index, so a rebuild would be observable"

    stats = client.get("/vector-db/stats").json()
    assert stats[0]["vectors"] > 0, "stats must still be reported"

    assert not directory.exists(), "reporting stats must not have rebuilt the index"
    assert services._indexes == {}, "reporting stats must not have populated the index cache"


def stub_ingestion(monkeypatch, captured: dict):
    """Captures what run_ingestion hands to ingest_content, without running Whisper."""
    import app.api.routes as routes
    from app.services.ingestion import IngestionResult

    def fake(**kwargs):
        captured.update(kwargs)
        return IngestionResult(
            content_id=kwargs["content_id"],
            chunk_count=1,
            chapter_count=1,
            duration_seconds=1.0,
            transcription_model="fixture",
        )

    monkeypatch.setattr(routes, "ingest_content", fake)
    return routes


@pytest.mark.parametrize("fast,expected", [("true", 8), ("false", 0), (None, 0)])
def test_the_fast_flag_reaches_the_worker(client, monkeypatch, fast, expected):
    """End to end over HTTP: the form field has to survive the route, not just the worker."""
    import app.api.routes as routes

    seen: dict = {}

    def capture(services, job_id, content_id, title, author, user_email, audio, batch_size=0):
        seen["batch_size"] = batch_size
        services.jobs.complete(job_id, "stubbed")

    monkeypatch.setattr(routes, "run_ingestion", capture)

    data = {"title": "Fast Content"}
    if fast is not None:
        data["fast"] = fast
    response = client.post(
        "/upload-audio",
        files=[("files", ("01.wav", io.BytesIO(b"RIFF one"), "audio/wav"))],
        data=data,
    )

    assert response.status_code == 202
    assert seen["batch_size"] == expected


def test_whisper_does_not_outlive_the_job_that_needed_it(services, monkeypatch):
    """The model is ~320 MB and reloads in about a second. Holding it on the container meant a
    deployment that ingested one recording carried it for every query afterwards."""
    captured: dict = {}
    routes = stub_ingestion(monkeypatch, captured)
    job = services.jobs.create(content_id="b", title="t", user_email="")

    routes.run_ingestion(services, job.job_id, "b", "t", "", "", [])

    assert captured["transcriber"] is not None, "the job still gets a transcriber"
    assert not hasattr(services, "_transcriber"), "the container must not retain one"


def test_fast_upload_selects_batched_decoding_for_that_book(services, monkeypatch):
    """Batching is a per-content judgement — precision for a reference work, throughput for a long
    series — so it travels with the job rather than being a process-wide setting."""
    captured: dict = {}
    routes = stub_ingestion(monkeypatch, captured)
    job = services.jobs.create(content_id="b", title="t", user_email="")

    routes.run_ingestion(
        services, job.job_id, "b", "t", "", "", [], services.settings.whisper_fast_batch_size
    )

    assert captured["transcriber"].batch_size == 8
    assert "batched8" in captured["transcriber"].transcript_model


def test_a_normal_upload_keeps_precise_segments(services, monkeypatch):
    captured: dict = {}
    routes = stub_ingestion(monkeypatch, captured)
    job = services.jobs.create(content_id="b", title="t", user_email="")

    routes.run_ingestion(services, job.job_id, "b", "t", "", "", [], 0)

    assert captured["transcriber"].batch_size == 0
    assert "batched" not in captured["transcriber"].transcript_model


def test_two_jobs_do_not_share_a_transcriber(services, monkeypatch):
    """The batched pipeline keeps mutable decode state across calls, so two concurrent uploads
    through one instance would interleave it."""
    first: dict = {}
    routes = stub_ingestion(monkeypatch, first)
    job_a = services.jobs.create(content_id="a", title="a", user_email="")
    routes.run_ingestion(services, job_a.job_id, "a", "a", "", "", [], 0)
    one = first["transcriber"]

    second: dict = {}
    stub_ingestion(monkeypatch, second)
    job_b = services.jobs.create(content_id="b", title="b", user_email="")
    routes.run_ingestion(services, job_b.job_id, "b", "b", "", "", [], 0)

    assert second["transcriber"] is not one


def test_ingestion_failure_still_reaches_a_terminal_state(services, monkeypatch):
    import app.api.routes as routes

    def explode(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(routes, "ingest_content", explode)
    job = services.jobs.create(content_id="b", title="t", user_email="")

    routes.run_ingestion(services, job.job_id, "b", "t", "", "", [])

    assert services.jobs.get(job.job_id).status == "failed"


def test_index_cache_evicts_least_recently_used(services, kessel_chunks):
    """Each cached index holds its vectors and every chunk's text, so an unbounded cache grows
    with the size of the library rather than with what is being read."""
    services.settings.index_cache_size = 2
    for content_id in ("content-a", "content-b", "content-c"):
        services.metadata.upsert_content(
            content_id=content_id,
            title=content_id,
            chunks=kessel_chunks,
            embedding_model=services.embedder.model_name,
            transcription_model="fixture",
        )

    services.index_for("content-a")
    services.index_for("content-b")
    services.index_for("content-a")          # refreshes a, so b is now the oldest
    services.index_for("content-c")

    assert set(services._indexes) == {"content-a", "content-c"}
    assert len(services._indexes) == 2


def test_index_is_rebuilt_when_the_file_is_missing(client, services):
    """SQLite is the source of truth: a lost index costs one round of embedding, not a
    re-transcription."""
    directory = services.settings.faiss_store_dir / "kessel-point"
    assert not directory.exists(), "fixture stored no index, so this exercises the rebuild"

    body = client.post(
        "/qa/ask", json={"query": "Who was the keeper?", "content_id": "kessel-point"}
    ).json()
    assert body["retrieved"]
    assert directory.exists(), "rebuild should persist the index it just created"


def test_delete_book_removes_it(client):
    assert client.delete("/content/kessel-point").status_code == 204
    assert client.get("/content").json() == []
    assert client.get("/content/kessel-point").status_code == 404


def test_delete_unknown_book_is_404(client):
    assert client.delete("/content/nope").status_code == 404


def test_upload_rejects_an_unsupported_format(client):
    response = client.post(
        "/upload-audio",
        files={"files": ("notes.txt", io.BytesIO(b"not audio"), "text/plain")},
        data={"title": "Bad Upload"},
    )
    assert response.status_code == 415
    assert "unsupported format" in response.json()["detail"]


def test_upload_rejects_an_empty_file(client):
    response = client.post(
        "/upload-audio",
        files={"files": ("silence.wav", io.BytesIO(b""), "audio/wav")},
        data={"title": "Empty Upload"},
    )
    assert response.status_code == 400


def test_upload_rejects_duplicate_filenames(client):
    """Uploads are reduced to a basename, so two files named alike overwrite each other on disk
    while both count towards the chapter list — ingestion would see two chapters where the audio
    listing sees one, and the second would have no file to play back."""
    response = client.post(
        "/upload-audio",
        files=[
            ("files", ("01.wav", io.BytesIO(b"RIFF one"), "audio/wav")),
            ("files", ("01.wav", io.BytesIO(b"RIFF two"), "audio/wav")),
        ],
        data={"title": "Duplicate Names"},
    )
    assert response.status_code == 400
    assert "duplicate filename" in response.json()["detail"]


def test_rejected_upload_leaves_no_partial_files(client, services):
    """Otherwise a retry mixes files from the failed attempt with the new one."""
    client.post(
        "/upload-audio",
        files=[
            ("files", ("good.wav", io.BytesIO(b"RIFF fake audio payload"), "audio/wav")),
            ("files", ("bad.txt", io.BytesIO(b"nope"), "text/plain")),
        ],
        data={"title": "Mixed Upload"},
    )
    leftovers = [
        path for path in services.settings.upload_dir.glob("mixed-upload-*/*") if path.is_file()
    ]
    assert leftovers == []


def test_upload_accepts_audio_and_returns_a_job(client, monkeypatch):
    """Ingestion itself is stubbed: this asserts the HTTP contract and job wiring, not Whisper."""
    import app.api.routes as routes

    captured = {}

    def fake_ingestion(services, job_id, content_id, title, author, user_email, audio, batch_size=0):
        captured.update(job_id=job_id, content_id=content_id, title=title, files=[p.name for p in audio])
        services.jobs.complete(job_id, "stubbed")

    monkeypatch.setattr(routes, "run_ingestion", fake_ingestion)

    response = client.post(
        "/upload-audio",
        files=[
            ("files", ("01-chapter.wav", io.BytesIO(b"RIFF payload one"), "audio/wav")),
            ("files", ("02-chapter.wav", io.BytesIO(b"RIFF payload two"), "audio/wav")),
        ],
        data={"title": "New Content", "author": "A Narrator", "user_email": "reader@example.com"},
    )
    assert response.status_code == 202
    body = response.json()
    assert body["files"] == ["01-chapter.wav", "02-chapter.wav"]
    assert captured["files"] == ["01-chapter.wav", "02-chapter.wav"]

    job = client.get(f"/jobs/{body['job_id']}").json()
    assert job["status"] == "complete"
    assert job["progress"] == 1.0


def test_job_lifecycle_and_progress(client, services):
    job = services.jobs.create(content_id="kessel-point", title="X", user_email="r@example.com")
    assert client.get(f"/jobs/{job.job_id}").json()["progress"] == 0.0

    services.jobs.advance(job.job_id, "embedding", "40 chunks")
    body = client.get(f"/jobs/{job.job_id}").json()
    assert body["status"] == "running"
    assert 0.0 < body["progress"] < 1.0
    assert body["detail"] == "40 chunks"

    services.jobs.fail(job.job_id, "disk full")
    body = client.get(f"/jobs/{job.job_id}").json()
    assert body["status"] == "failed"
    assert body["error"] == "disk full"


def test_unknown_job_is_404(client):
    assert client.get("/jobs/deadbeef").status_code == 404


def test_jobs_listed_per_user(client, services):
    services.jobs.create(content_id="a", user_email="one@example.com")
    services.jobs.create(content_id="b", user_email="one@example.com")
    services.jobs.create(content_id="c", user_email="two@example.com")

    assert len(client.get("/jobs/user/one@example.com").json()) == 2
    assert len(client.get("/jobs/user/two@example.com").json()) == 1
    assert client.get("/jobs/user/nobody@example.com").json() == []


def test_process_audio_without_stored_files_is_404(client):
    assert client.post("/process-audio/kessel-point").status_code == 404


def test_openapi_schema_is_generated(client):
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    for expected in ("/health", "/content", "/qa/ask", "/upload-audio", "/jobs/{job_id}"):
        assert expected in paths, expected


def test_cited_references_keeps_only_what_the_answer_cites():
    """State carries every chunk shown, which is right for grounding and wrong for playback
    links: a refusal would arrive with one."""
    from app.api.routes import cited_references

    references = [
        {"chapter_id": 1, "start_time": 12.1, "end_time": 18.0, "label": "[ch1 0:12]"},
        {"chapter_id": 2, "start_time": 92.9, "end_time": 99.0, "label": "[ch2 1:32]"},
    ]
    kept = cited_references("The keeper served thirty-one years. [ch1 0:12]", references)
    assert [r["label"] for r in kept] == ["[ch1 0:12]"]


def test_cited_references_is_empty_for_an_uncited_answer():
    from app.api.routes import cited_references

    references = [{"chapter_id": 1, "start_time": 12.1, "end_time": 18.0, "label": "[ch1 0:12]"}]
    assert cited_references("There is no mention of that.", references) == []


def test_refusal_offers_no_playback_links(client):
    body = client.post(
        "/qa/ask",
        json={
            "query": "What happened to the Marianne?",
            "content_id": "kessel-point",
            "until_chapter": 1,
        },
    ).json()
    if "no mention" in body["answer"].lower():
        assert body["audio_references"] == []


def test_noisy_third_party_loggers_are_quieted():
    """Model loading alone emits ~25 httpx INFO lines; at INFO they bury the application's own
    logs and put model-hub URLs into production output."""
    import logging

    import app.main  # noqa: F401 - importing configures logging

    for name in ("httpx", "sentence_transformers"):
        assert logging.getLogger(name).level >= logging.WARNING, name


def test_book_order_is_by_filename_not_arrival():
    """Upload order is not persisted, so honouring it at ingest and losing it in the audio listing
    and on reprocess would assign the same file different chapters by different code paths."""
    from pathlib import Path

    from app.api.routes import in_content_order

    arrival = [Path("03-c.mp3"), Path("01-a.mp3"), Path("02-b.mp3")]
    assert [p.name for p in in_content_order(arrival)] == ["01-a.mp3", "02-b.mp3", "03-c.mp3"]


def test_book_order_is_case_insensitive():
    from pathlib import Path

    from app.api.routes import in_content_order

    mixed = [Path("Beta.mp3"), Path("alpha.mp3")]
    assert [p.name for p in in_content_order(mixed)] == ["alpha.mp3", "Beta.mp3"]


def test_the_audio_listing_agrees_with_ingestion_on_chapter_numbers(client, monkeypatch):
    """The defect the single ordering rule exists to close, asserted across the two code paths
    rather than on the rule in isolation: unnumbered files uploaded out of alphabetical order used
    to get one chapter map at ingest and another from the listing, so a citation's playback link
    pointed at the wrong file."""
    import app.api.routes as routes
    from app.nodes.chunking.chapter_detect import detect_chapters

    captured = {}

    def fake_ingestion(services, job_id, content_id, title, author, user_email, audio, batch_size=0):
        captured["chapters"] = {
            path.name: chapter for path, chapter in zip(audio, detect_chapters(audio))
        }
        services.metadata.upsert_content(
            content_id=content_id,
            title=title,
            chunks=[],
            author=author,
            user_email=user_email,
            embedding_model="fixture",
            transcription_model="fixture",
        )
        services.jobs.complete(job_id, "stubbed")

    monkeypatch.setattr(routes, "run_ingestion", fake_ingestion)

    # Unnumbered, and deliberately not in alphabetical order in the request.
    response = client.post(
        "/upload-audio",
        files=[
            ("files", ("zulu.wav", io.BytesIO(b"RIFF z"), "audio/wav")),
            ("files", ("alpha.wav", io.BytesIO(b"RIFF a"), "audio/wav")),
            ("files", ("mike.wav", io.BytesIO(b"RIFF m"), "audio/wav")),
        ],
        data={"title": "Unnumbered Content"},
    )
    assert response.status_code == 202
    content_id = response.json()["content_id"]

    listing = client.get(f"/content/{content_id}/audio")
    assert listing.status_code == 200
    listed = {item["filename"]: item["chapter_id"] for item in listing.json()}

    assert listed == captured["chapters"]
    assert listed == {"alpha.wav": 1, "mike.wav": 2, "zulu.wav": 3}


def test_multiple_files_become_one_book_with_ordered_chapters(client, monkeypatch):
    """One request, one content. Uploading separately would create a content per file, which is the
    mistake the multi-file form exists to prevent."""
    import io

    import app.api.routes as routes

    captured = {}

    def fake_ingestion(services, job_id, content_id, title, author, user_email, audio, batch_size=0):
        captured["files"] = [p.name for p in audio]
        captured["content_id"] = content_id
        services.jobs.complete(job_id, "stubbed")

    monkeypatch.setattr(routes, "run_ingestion", fake_ingestion)

    # deliberately out of order in the request
    response = client.post(
        "/upload-audio",
        files=[
            ("files", ("03-third.wav", io.BytesIO(b"RIFF three"), "audio/wav")),
            ("files", ("01-first.wav", io.BytesIO(b"RIFF one"), "audio/wav")),
            ("files", ("02-second.wav", io.BytesIO(b"RIFF two"), "audio/wav")),
        ],
        data={"title": "Three Chapters"},
    )
    assert response.status_code == 202
    body = response.json()

    assert captured["files"] == ["01-first.wav", "02-second.wav", "03-third.wav"]
    assert body["files"] == captured["files"], "the response must report the order actually used"
    assert len({body["content_id"], captured["content_id"]}) == 1, "all files belong to one content"


# ------------------------------------------------------- the one-release compatibility window
#
# Phase 0.5 renamed `book` to `content` across the API. Two separate surfaces break for an outside
# client, and the plan is explicit that fixing only the first is worse than fixing neither —
# a `/books` path alias implies a compatibility promise that the request *body* does not honour.


def test_the_deprecated_books_paths_still_answer(client):
    """Path aliases, kept for one release. The in-repo frontend was updated in the same commit, so
    these exist for clients outside it."""
    assert client.get("/books").status_code == 200
    assert client.get("/books").json() == client.get("/content").json()
    assert client.get("/books/kessel-point").json() == client.get("/content/kessel-point").json()


def test_a_legacy_request_body_is_still_accepted(client):
    """`book_id` is a *field*, not just a path segment. A client outside this repo posts
    `{"query": ..., "book_id": ...}`, and renaming it silently would 422 every one of them."""
    legacy = client.post(
        "/qa/ask", json={"query": "Who was the keeper?", "book_id": "kessel-point"}
    )
    current = client.post(
        "/qa/ask", json={"query": "Who was the keeper?", "content_id": "kessel-point"}
    )

    assert legacy.status_code == 200
    assert legacy.json()["answer"] == current.json()["answer"]


def test_the_deprecated_spelling_is_not_advertised(client):
    """Kept out of the OpenAPI document, so nothing new gets written against it."""
    paths = client.get("/openapi.json").json()["paths"]
    assert "/content" in paths
    assert "/books" not in paths
