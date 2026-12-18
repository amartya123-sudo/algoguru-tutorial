from datetime import datetime, timezone
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from rq import Worker
from app.api.execute import router as execute_router
from app.api.projects import router as projects_router
from app.api.progress import router as progress_router
from app.api.jobs import router as jobs_router
from app.core.queue import execution_queue, redis


app = FastAPI(
    title="AlgoGuru API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(
    projects_router,
    prefix="/projects",
    tags=["Projects"],
)

app.include_router(
    execute_router,
    prefix="/execute",
    tags=["Execution"],
)

app.include_router(
    progress_router,
    prefix="/progress",
    tags=["Progress"],
)

app.include_router(
    jobs_router,
    prefix="/jobs",
    tags=["Jobs"],
)

@app.get("/")
def root():
    return {
        "name": "AlgoGuru API",
        "status": "running",
        "version": "1.0.0",
    }


@app.get("/health")
def health():
    redis_status = "error"
    worker_count = 0
    queue_depth = 0
    try:
        if redis.ping():
            redis_status = "connected"
            queue_depth = len(execution_queue)
            worker_count = len(Worker.all(queue=execution_queue))
    except Exception:
        redis_status = "error"

    healthy = redis_status == "connected" and worker_count > 0
    payload = {
        "status": "ok" if healthy else "degraded",
        "redis": redis_status,
        "workerCount": worker_count,
        "queueDepth": queue_depth,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    return JSONResponse(status_code=200 if healthy else 503, content=payload)