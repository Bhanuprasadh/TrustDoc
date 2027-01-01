from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Thread

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from trustdoc.api.routes import router
from trustdoc.db import create_db_engine_and_sessionmaker, get_database_url
from trustdoc.services import DocumentService, EvaluationService, InferenceService


def create_app(
    storage_dir: Path | None = None,
    database_url: str | None = None,
    inference_service: InferenceService | None = None,
    experiments_root: Path | None = None,
    seed_samples: bool = True,
    warmup: bool = False,
) -> FastAPI:
    """Construct the TrustDoc FastAPI application with decoupled service dependencies."""
    resolved_storage = storage_dir or Path("artifacts/app_storage")
    resolved_db_url = database_url or get_database_url(resolved_storage)
    _, session_factory = create_db_engine_and_sessionmaker(resolved_db_url)

    resolved_inference = inference_service or InferenceService()
    doc_service = DocumentService(
        storage_dir=resolved_storage,
        session_factory=session_factory,
        inference_service=resolved_inference,
    )
    if seed_samples:
        doc_service.seed_curated_funsd_samples()
    doc_service.recover_interrupted_documents()

    eval_service = EvaluationService(
        experiments_root=experiments_root or Path("artifacts/experiments")
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if warmup:
            Thread(target=resolved_inference.warmup, daemon=True, name="trustdoc-warmup").start()
        yield

    application = FastAPI(
        title="TrustDoc API",
        version="0.1.0",
        description="Trustworthy AI for Intelligent Document Understanding",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.state.document_service = doc_service
    application.state.inference_service = resolved_inference
    application.state.evaluation_service = eval_service
    application.state.database_backend = (
        "postgresql" if resolved_db_url.startswith("postgresql") else "sqlite"
    )

    application.include_router(router)
    return application


app = create_app(warmup=True)


def serve() -> None:
    """Launch the local TrustDoc FastAPI backend server via uvicorn."""
    uvicorn.run("trustdoc.api.app:app", host="127.0.0.1", port=8000, reload=False)
