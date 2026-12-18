import os
from redis import Redis
from rq import Queue

redis = Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", 6379)),
)

execution_queue = Queue(
    "execution",
    connection=redis,
)