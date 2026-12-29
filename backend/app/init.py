from contextlib import asynccontextmanager
from os.path import join

from config import ROOT
from database import get_engine
from error_handler import ErrorHandler
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from providers import bootstrap
from routes import router
from security import OriginValidationMiddleware
from websocket_manager import websocket_manager

WEB_DIR = join(ROOT, 'frontend', 'web')

@asynccontextmanager
async def lifespan(app: FastAPI):
    error_handler = ErrorHandler()
    await error_handler.start(websocket_manager.broadcast)

    get_engine()

    await bootstrap()

    try:
        yield
    finally:
        await error_handler.stop()

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    OriginValidationMiddleware
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r'^https?://(localhost|127\.0\.0\.1)(:\d+)?$',
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    # Needed for custom headers in upload endpoint (GET)
    expose_headers=[
        "Attachment-Id",
        "File-Name"
    ]
)

# Added last so it becomes the outermost middleware and rejects forged
# Host headers before CORS/origin processing.
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=[
        'localhost',
        '127.0.0.1',
        '[::1]',
        'testserver'
    ]
)

app.include_router(router)

# Serve static files from frontend
app.mount(
    "/",
    StaticFiles(directory=WEB_DIR, html=True),
    name="frontend",
)
