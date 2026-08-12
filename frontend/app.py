from __future__ import annotations

import time

import streamlit as st

import api
from format import (
    playback_offset,
    precision_note,
    progress_summary,
    stage_label,
    timestamp,
)

st.set_page_config(page_title="VoxSearch", page_icon="🎧", layout="wide")


def init_state() -> None:
    st.session_state.setdefault("api_url", api.DEFAULT_BASE_URL)
    st.session_state.setdefault("user_email", "reader@example.com")
    st.session_state.setdefault("history", {})
    st.session_state.setdefault("job_id", None)


def sidebar() -> tuple[dict | None, int, float]:
    """Returns the selected content and the listener's progress.

    Progress lives in the sidebar rather than the chat because it applies to every question, and
    burying the control that decides what the assistant may reveal would make spoiler leaks feel
    like the assistant's fault.
    """
    with st.sidebar:
        st.title("🎧 VoxSearch")

        with st.expander("Connection", expanded=False):
            st.text_input("API URL", key="api_url")
            st.text_input("Your email", key="user_email")

        try:
            status = api.health()
        except api.ApiError as error:
            st.error(str(error))
            st.stop()

        if status["llm_available"]:
            st.caption(f"Model: {status['llm_model']} · ready")
        else:
            st.warning(
                f"{status['llm_model']} is unreachable. Questions still return the relevant "
                "passages, but no written answer."
            )

        try:
            content = api.list_content()
        except api.ApiError as error:
            st.error(str(error))
            st.stop()

        if not content:
            st.info("No recordings yet. Add one from the Upload tab.")
            return None, 0, 0.0

        labels = {f"{b['title']} ({b['chapter_count']} ch)": b for b in content}
        chosen = labels[st.selectbox("Content", list(labels))]

        st.divider()
        st.subheader("How far have you listened?")
        st.caption("Answers never reveal anything past this point.")

        chapters = chosen["chapter_count"]
        mode = st.radio("Limit by", ["Nothing — show me everything", "Chapter", "Time"])

        until_chapter, until_time = 0, 0.0
        if mode == "Chapter" and chapters > 0:
            until_chapter = st.slider("Up to and including chapter", 1, max(chapters, 1), chapters)
        elif mode == "Time":
            total = int(chosen["duration_seconds"]) or 1
            until_time = float(
                st.slider("Up to", 0, total, total, format="%ds", help="seconds into the recording")
            )
            st.caption(f"= {timestamp(until_time)} of {timestamp(total)}")

        return chosen, until_chapter, until_time


def render_answer(content_id: str, result: dict) -> None:
    st.markdown(result["answer"])

    references = result.get("audio_references") or []
    if references:
        st.caption("Listen to the passages this answer cites:")
        audio_files = {a["chapter_id"]: a["filename"] for a in _audio_index(content_id)}
        for reference in references:
            filename = audio_files.get(reference["chapter_id"])
            label = f"Chapter {reference['chapter_id']} at {timestamp(reference['start_time'])}"
            if not filename:
                st.caption(f"· {label} (audio not stored)")
                continue
            with st.expander(label):
                payload = api.audio_bytes(api.base_url(), content_id, filename)
                if payload is None:
                    st.caption("Audio could not be loaded.")
                else:
                    st.audio(
                        payload,
                        start_time=playback_offset(
                            reference["start_time"],
                            _chapter_start(content_id, reference["chapter_id"]),
                        ),
                    )

    checks = result.get("self_check") or {}
    with st.expander("How this answer was produced"):
        left, right = st.columns(2)
        left.metric("Time", f"{result['elapsed_seconds']}s")
        left.metric("Passages searched", f"{result['chunks_visible']} of {result['chunks_total']}")
        right.metric("Question type", f"{result['query_type']} / {result['query_scope']}")
        right.metric("Retries", f"{result['requery_count']} search, {result['retry_count']} answer")

        if checks.get("skipped"):
            st.caption("Verification skipped — no written answer was generated.")
        elif checks:
            st.caption(
                f"Verification: {'passed' if checks.get('passed') else 'failed'} · "
                f"claims checked {checks.get('claims_examined', 0)} · "
                f"citation coverage {checks.get('citation_coverage', 0):.0%}"
            )
            if checks.get("unsupported_claims"):
                st.warning(f"Unsupported: {'; '.join(checks['unsupported_claims'][:3])}")
            if checks.get("invented_citations"):
                st.error(f"Invented citations: {', '.join(checks['invented_citations'])}")

        for warning in result.get("warnings") or []:
            st.caption(f"· {warning}")

        for chunk in result.get("retrieved") or []:
            st.markdown(
                f"**Ch {chunk['chapter_id']} · {timestamp(chunk['start_time'])}** "
                f"(similarity {chunk['score']:.2f})  \n{chunk['text']}"
            )


@st.cache_data(show_spinner=False, ttl=300)
def _audio_index(content_id: str) -> list[dict]:
    try:
        return api.list_audio(content_id)
    except api.ApiError:
        return []


@st.cache_data(show_spinner=False, ttl=300)
def _chapter_starts(content_id: str) -> dict[int, float]:
    try:
        detail = api.get_content(content_id)
    except api.ApiError:
        return {}
    return {c["chapter_id"]: c["start_time"] for c in detail.get("chapters", [])}


def _chapter_start(content_id: str, chapter_id: int) -> float:
    return _chapter_starts(content_id).get(chapter_id, 0.0)


def chat_tab(content: dict, until_chapter: int, until_time: float) -> None:
    content_id = content["content_id"]
    history = st.session_state.history.setdefault(content_id, [])

    st.caption(
        f"Asking about **{content['title']}** · {progress_summary(until_chapter, until_time)}"
    )

    for entry in history:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            render_answer(content_id, entry["result"])

    question = st.chat_input("Ask about this recording")
    if not question:
        return

    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            result = stream_answer(question, content_id, until_chapter, until_time)
        except api.ApiError as error:
            st.error(str(error))
            return
        if result is None:
            st.error("The service ended the answer without returning one.")
            return
        render_answer(content_id, result)

    history.append({"question": question, "result": result})


def stream_answer(question: str, content_id: str, until_chapter: int, until_time: float) -> dict | None:
    """Shows the answer forming, and returns the finished payload.

    The text is written into a placeholder that is cleared once the real answer is rendered, so
    what the reader watches is replaced by the verified version with its citations and playback
    rather than sitting above it as a duplicate.

    An answer that fails verification is regenerated, which is what the "start" event marks: the
    reader is watching a draft that was withdrawn, and appending the replacement to it would show
    two answers run together.
    """
    placeholder = st.empty()
    stages = st.empty()
    text = ""
    result: dict | None = None

    for kind, payload in api.ask_streaming(
        question, content_id, until_chapter, until_time, st.session_state.user_email
    ):
        if kind == "start":
            text = ""
        elif kind == "token":
            text += payload
            placeholder.markdown(text + "▌")
        elif kind == "stage":
            stages.caption(stage_label(payload))
        elif kind == "error":
            placeholder.empty()
            stages.empty()
            raise api.ApiError(str(payload))
        elif kind == "done":
            result = payload

    placeholder.empty()
    stages.empty()
    return result


def upload_tab() -> None:
    st.subheader("Add a recording")
    st.caption(
        "Number the files so chapters are detected in order — `01-chapter.mp3`, "
        "`02-chapter.mp3`. Without numbers, upload order is used."
    )

    with st.form("upload"):
        files = st.file_uploader(
            "Audio files", accept_multiple_files=True,
            type=["mp3", "m4a", "m4b", "wav", "aiff", "aif", "flac", "ogg", "opus", "mp4"],
        )
        title = st.text_input("Title")
        author = st.text_input("Author or narrator")
        fast = st.checkbox(
            "Faster processing, less precise playback",
            help=(
                "Roughly halves transcription time. Citations then point at a ~26 second window "
                "instead of ~4, so playback can start well before the line quoted. Worth it for a "
                "long series; not for something you will cite closely."
            ),
        )
        submitted = st.form_submit_button("Upload and process")

    if submitted:
        if not files:
            st.error("Choose at least one audio file.")
        elif not title.strip():
            st.error("A title is required.")
        else:
            try:
                job = api.upload(
                    files,
                    title.strip(),
                    author.strip(),
                    st.session_state.user_email,
                    fast=fast,
                )
                st.session_state.job_id = job["job_id"]
                st.success(f"Processing {len(job['files'])} file(s).")
            except api.ApiError as error:
                st.error(str(error))

    if st.session_state.job_id:
        watch_job(st.session_state.job_id)


def watch_job(job_id: str) -> None:
    """Polls until the job reaches a terminal state.

    Transcription runs at roughly 18x realtime, so an hour of audio takes minutes — the stage name
    is shown rather than a spinner so it is clear the wait is progress and not a hang.
    """
    st.divider()
    progress = st.progress(0.0)
    label = st.empty()

    for _ in range(600):
        try:
            job = api.get_job(job_id)
        except api.ApiError as error:
            label.error(str(error))
            return

        progress.progress(job["progress"])
        label.write(f"**{stage_label(job['stage'])}** — {job['detail'] or '...'}")

        if job["status"] == "complete":
            st.success(job["detail"] or "Ready to ask questions.")
            st.session_state.job_id = None
            # Chapter boundaries and the audio file list both change on re-ingestion, and stale
            # values would seek playback to the wrong offset.
            _audio_index.clear()
            _chapter_starts.clear()
            return
        if job["status"] == "failed":
            st.error(job["error"] or "Processing failed.")
            st.session_state.job_id = None
            return
        time.sleep(2)

    label.warning("Still processing. Check the Admin tab for the latest status.")


def library_tab() -> None:
    st.subheader("Library")
    try:
        content = api.list_content()
    except api.ApiError as error:
        st.error(str(error))
        return

    if not content:
        st.info("Nothing here yet.")
        return

    for content in content:
        with st.expander(f"{content['title']} — {content['author'] or 'unknown'}"):
            columns = st.columns(4)
            columns[0].metric("Chapters", content["chapter_count"])
            columns[1].metric("Passages", content["chunk_count"])
            columns[2].metric("Length", timestamp(content["duration_seconds"]))
            columns[3].metric("Added", content["created_at"][:10])

            detail = api.get_content(content["content_id"])
            st.dataframe(
                [
                    {
                        "Chapter": c["chapter_id"],
                        "Passages": c["chunk_count"],
                        "Starts": timestamp(c["start_time"]),
                        "Ends": timestamp(c["end_time"]),
                    }
                    for c in detail["chapters"]
                ],
                hide_index=True,
                width="stretch",
            )
            st.caption(
                f"Transcribed with {detail['transcription_model']} · "
                f"embedded with {detail['embedding_model']}"
            )
            note = precision_note(detail["transcription_model"])
            if note:
                st.caption(f":orange[{note}]")

            left, right = st.columns(2)
            if left.button("Re-process audio", key=f"re-{content['content_id']}"):
                try:
                    job = api.reprocess(content["content_id"])
                    st.session_state.job_id = job["job_id"]
                    st.info("Re-processing started — see the Upload tab for progress.")
                except api.ApiError as error:
                    st.error(str(error))
            if right.button("Delete", key=f"del-{content['content_id']}", type="secondary"):
                try:
                    api.delete_content(content["content_id"])
                    st.session_state.history.pop(content["content_id"], None)
                    st.rerun()
                except api.ApiError as error:
                    st.error(str(error))


def admin_tab() -> None:
    st.subheader("Service")
    try:
        status = api.health()
    except api.ApiError as error:
        st.error(str(error))
        return

    columns = st.columns(4)
    columns[0].metric("Content", status["content"])
    columns[1].metric("Embeddings", status["embedding_model"])
    columns[2].metric("Transcription", status["transcription_model"])
    columns[3].metric(
        "Answer model", status["llm_model"], "ready" if status["llm_available"] else "unavailable"
    )

    st.subheader("Indexes")
    try:
        stats = api.index_stats()
    except api.ApiError as error:
        st.error(str(error))
        stats = []
    if stats:
        st.dataframe(stats, hide_index=True, width="stretch")
    else:
        st.caption("No indexes built yet.")

    st.subheader("Recent jobs")
    try:
        jobs = api.list_jobs(st.session_state.user_email)
    except api.ApiError as error:
        st.error(str(error))
        return
    if not jobs:
        st.caption("No jobs for this email.")
        return
    st.dataframe(
        [
            {
                "Status": job["status"],
                "Stage": job["stage"],
                "Content": job["title"] or job["content_id"],
                "Detail": job["detail"] or job["error"],
                "Updated": job["updated_at"],
            }
            for job in jobs
        ],
        hide_index=True,
        width="stretch",
    )


def main() -> None:
    init_state()
    content, until_chapter, until_time = sidebar()

    chat, library, upload, admin = st.tabs(["Ask", "Library", "Upload", "Admin"])
    with chat:
        if content:
            chat_tab(content, until_chapter, until_time)
        else:
            st.info("Add a recording first.")
    with library:
        library_tab()
    with upload:
        upload_tab()
    with admin:
        admin_tab()


main()
