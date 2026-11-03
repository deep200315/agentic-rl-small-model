"""FastAPI app factory: the API under /api/v1 and, once built, the dashboard at /.

Run with `uvicorn app.main:create_app --factory`; there is no module-level app, so importing
this module does not create the database.
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.router import api_router
from app.config import Settings, get_settings
from app.db.session import create_db_engine, init_db, session_factory

WEB_DIST = Path(__file__).resolve().parents[2] / "web" / "dist"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    engine = create_db_engine(settings)
    init_db(engine)
    app = FastAPI(title="Agentic RL small model")
    app.state.session_factory = session_factory(engine)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[f"http://{host}:{settings.web_port}" for host in ("localhost", "127.0.0.1")],
        allow_methods=["GET"],
        allow_headers=["*"],
    )
    app.include_router(api_router)
    # Mounted last, so /api/v1 routes match before the dashboard's catch-all.
    if (WEB_DIST / "index.html").exists():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
    return app
