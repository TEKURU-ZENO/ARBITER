"""FastAPI application initialization for ARBITER."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from arbiter import __version__
from arbiter.api.routes import router

app = FastAPI(
    title="ARBITER Trust Infrastructure API",
    description="Next-Generation Evaluator Trust Infrastructure for Large Language Models.",
    version=__version__,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/")
async def root():
    return {
        "message": "ARBITER Trust Infrastructure Gateway",
        "version": __version__,
        "documentation": "/docs",
    }
