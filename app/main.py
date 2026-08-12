from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.services.llm_service import llm_available
from app.api.deps import Services
from app.api.routes import router
from app.config import Settings
from app.services import tracing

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
        tracing.configure(services.settings)

        # Background ingestion runs in this process, so a restart kills any job mid-flight and
        # leaves its row claiming to be running. Nothing is executing them now, so they failed.
        orphaned = services.jobs.fail_orphaned()
        if orphaned:
            logger.warning("marked %d interrupted job(s) as failed", orphaned)

        # The embedder builds its compute graph on first encode, charging the first user rather
        # than the boot. Paying it here moves the cost to where it is expected. There is nothing
        # to pre-load for a hosted model.
        services.warm()

        available = llm_available(services.llm)
        logger.info(
            "ready: embeddings=%s llm=%s/%s(%s) content=%d",
            services.embedder.model_name,
            services.settings.llm_provider,
            services.settings.llm_model_in_use or "-",
            "available" if available else "unavailable",
            services.metadata.count_content(),
        )
        yield
        # Traces are uploaded from a background thread in batches. A server that exits without
        # draining them simply loses whatever was queued, which is a reported failure mode rather
        # than a theoretical one (langsmith-sdk#457).
        tracing.flush()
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
