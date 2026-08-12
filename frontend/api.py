from __future__ import annotations

import json
import os
from typing import Any

import requests
import streamlit as st

DEFAULT_BASE_URL = os.environ.get("VOXSEARCH_API_URL", "http://localhost:8001")
TIMEOUT = float(os.environ.get("VOXSEARCH_API_TIMEOUT", "180"))


class ApiError(RuntimeError):
    """Raised with a message fit to show a user, not a stack trace."""


def base_url() -> str:
    return st.session_state.get("api_url", DEFAULT_BASE_URL).rstrip("/")


def _request(method: str, path: str, **kwargs) -> Any:
    url = f"{base_url()}{path}"
    try:
        response = requests.request(method, url, timeout=TIMEOUT, **kwargs)
    except requests.exceptions.ConnectionError:
        raise ApiError(f"cannot reach the API at {base_url()} — is it running?")
    except requests.exceptions.Timeout:
        raise ApiError(f"the API did not respond within {TIMEOUT:.0f}s")

    if response.status_code >= 400:
        raise ApiError(_detail(response))
    if response.status_code == 204 or not response.content:
        return None
    return response.json()


def _detail(response: requests.Response) -> str:
    """Surfaces the API's own message.

    FastAPI puts a useful explanation in `detail`, and validation errors nest it a level deeper.
    Showing "422 Unprocessable Entity" instead would discard the only helpful part.
    """
    try:
        payload = response.json()
    except ValueError:
        return f"{response.status_code}: {response.text[:200]}"
    detail = payload.get("detail", payload)
    if isinstance(detail, list) and detail:
        first = detail[0]
        location = " -> ".join(str(part) for part in first.get("loc", [])[1:])
        return f"{location}: {first.get('msg', 'invalid input')}"
    return str(detail)


def health() -> dict:
    return _request("GET", "/health")


def list_content(user_email: str | None = None) -> list[dict]:
    params = {"user_email": user_email} if user_email else None
    return _request("GET", "/content", params=params)


def get_content(content_id: str) -> dict:
    return _request("GET", f"/content/{content_id}")


def delete_content(content_id: str) -> None:
    _request("DELETE", f"/content/{content_id}")


def ask(
    query: str,
    content_id: str,
    until_chapter: int = 0,
    until_time_seconds: float = 0.0,
    user_email: str = "",
) -> dict:
    return _request(
        "POST",
        "/qa/ask",
        json={
            "query": query,
            "content_id": content_id,
            "until_chapter": until_chapter,
            "until_time_seconds": until_time_seconds,
            "user_email": user_email,
        },
    )


def ask_streaming(
    query: str,
    content_id: str,
    until_chapter: int = 0,
    until_time_seconds: float = 0.0,
    user_email: str = "",
):
    """Yields ("start"|"token"|"stage"|"done"|"error", payload) as the answer is produced.

    Same query as `ask`, and the final `done` payload is the same dictionary — the difference is
    that the caller can show the answer forming instead of waiting tens of seconds for all of it.
    """
    payload = {
        "query": query,
        "content_id": content_id,
        "until_chapter": until_chapter,
        "until_time_seconds": until_time_seconds,
        "user_email": user_email,
    }
    try:
        with requests.post(
            f"{base_url()}/qa/ask/stream", json=payload, timeout=TIMEOUT, stream=True
        ) as response:
            if response.status_code >= 400:
                raise ApiError(_detail(response))
            kind = ""
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if line.startswith("event: "):
                    kind = line[7:]
                elif line.startswith("data: "):
                    yield kind, json.loads(line[6:])
    except requests.exceptions.ConnectionError:
        raise ApiError(f"cannot reach the API at {base_url()} — is it running?")
    except requests.exceptions.Timeout:
        raise ApiError(f"the API did not respond within {TIMEOUT:.0f}s")


def upload(files: list, title: str, author: str, user_email: str, fast: bool = False) -> dict:
    payload = [("files", (f.name, f.getvalue(), "application/octet-stream")) for f in files]
    return _request(
        "POST",
        "/upload-audio",
        files=payload,
        data={
            "title": title,
            "author": author,
            "user_email": user_email,
            "fast": str(fast).lower(),
        },
    )


def reprocess(content_id: str) -> dict:
    return _request("POST", f"/process-audio/{content_id}")


def get_job(job_id: str) -> dict:
    return _request("GET", f"/jobs/{job_id}")


def list_jobs(user_email: str) -> list[dict]:
    return _request("GET", f"/jobs/user/{user_email}")


def index_stats() -> list[dict]:
    return _request("GET", "/vector-db/stats")


def list_audio(content_id: str) -> list[dict]:
    return _request("GET", f"/content/{content_id}/audio")


@st.cache_data(show_spinner=False, max_entries=8)
def audio_bytes(base: str, content_id: str, filename: str) -> bytes | None:
    """Fetches audio through Python rather than pointing the player at a URL.

    The browser and this process may not agree on the API's address — under Docker the frontend
    reaches `api:8001` while the browser only knows the published port. Fetching server-side works
    under either topology. `base` is an argument so the cache key changes if the API moves.
    """
    try:
        response = requests.get(f"{base}/content/{content_id}/audio/{filename}", timeout=TIMEOUT)
    except requests.exceptions.RequestException:
        return None
    return response.content if response.ok else None
