import logging
from redis import asyncio as aioredis
from typing import Optional

logger = logging.getLogger(__name__)

class RedisManager:
    def __init__(self, url: str = "redis://localhost:6379"):
        self.url = url
        self._client: Optional[aioredis.Redis] = None

    async def get_client(self) -> Optional[aioredis.Redis]:
        if not self._client:
            try:
                self._client = aioredis.from_url(self.url, decode_responses=True)
                await self._client.ping()
            except Exception as e:
                logger.error(f"Redis connection failed. Running in stateless mode: {e}")
                self._client = None
        return self._client

redis_manager = RedisManager()
