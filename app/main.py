from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.deps import Services
from app.api.routes import router
from app.settings import Settings
from app import observability

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# These log every outbound request at INFO, and model loading alone makes dozens. Left at INFO
# they bury the application's own lines and leak model-hub URLs into production logs.
for noisy in ("httpx", "httpcore", "sentence_transformers", "urllib3", "filelock"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

DESCRIPTION = """Ask questions about audio recordings and get answers cited to chapter and
timestamp. Answers can be restricted to the portion a listener has already heard."""


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    """App factory.

    `settings` lets tests point at a temporary database and index directory; `services` lets them
    inject an already-built container with a stand-in LLM, so the suite needs no running model.
    """
    prebuilt = services

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        services = prebuilt or Services.create(settings)
        app.state.services = services

        # Decided here, once, from settings — the SDK would otherwise take its cue from whatever
        # LANGSMITH_TRACING happens to be in the environment.
        observability.configure(services.settings)

        # Background ingestion runs in this process, so a restart kills any job mid-flight and
        # leaves its row claiming to be running. Nothing is executing them now, so they failed.
        orphaned = services.jobs.fail_orphaned()
        if orphaned:
            logger.warning("marked %d interrupted job(s) as failed", orphaned)

        # The embedder is lazy in a way that charges the first user rather than the boot: it builds
        # its compute graph on first encode. Paying that here moves the cost to where it is
        # expected. The LLM's warm-up is a different thing — one cheap call that confirms the
        # configured model id exists, so a typo is a startup warning rather than five failed stages
        # on the first question.
        services.warm()

        llm_available = services.llm.available()
        logger.info(
            "ready: embeddings=%s llm=%s/%s(%s) books=%d",
            services.embedder.model_name,
            services.settings.llm_provider,
            # The model the configured provider would use, which is empty for "none" — hence the
            # dash rather than a blank field in the middle of the line.
            services.settings.llm_model_in_use or "-",
            "available" if llm_available else "unavailable",
            services.metadata.count_books(),
        )
        yield
        # Traces are uploaded from a background thread in batches. A server that exits without
        # draining them simply loses whatever was queued, which is a reported failure mode rather
        # than a theoretical one (langsmith-sdk#457).
        observability.flush()
        app.state.services = None

    app = FastAPI(
        title="VoxSearch",
        description=DESCRIPTION,
        version="0.6.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
