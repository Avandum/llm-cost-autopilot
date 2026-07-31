"""
Background Worker and Asynchronous Quality Verification Queue.

Runs reference-model quality checks and rule validations asynchronously in the
background, updates request logs in SQLite, and triggers periodic classifier retraining.
"""

import asyncio
import logging
from typing import Optional, Callable, Awaitable, List

logger = logging.getLogger(__name__)


class BackgroundWorker:
    """
    Asynchronous task runner for background quality evaluation and classifier retraining.
    """

    def __init__(self):
        self._queue: asyncio.Queue = asyncio.Queue()
        self._worker_task: Optional[asyncio.Task] = None
        self._running: bool = False
        self.processed_count: int = 0

    def start(self) -> None:
        """
        Start the background worker loop.
        """
        if not self._running:
            self._running = True
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    self._worker_task = loop.create_task(self._worker_loop())
            except RuntimeError:
                pass
            logger.info("BackgroundWorker started.")

    def stop(self) -> None:
        """
        Stop the background worker loop.
        """
        self._running = False
        if self._worker_task:
            self._worker_task.cancel()
            self._worker_task = None
        logger.info("BackgroundWorker stopped.")

    async def enqueue(self, task_func: Callable[[], Awaitable[None]]) -> None:
        """
        Add an async function to the background queue.
        """
        await self._queue.put(task_func)
        if not self._running:
            self.start()

    async def _worker_loop(self) -> None:
        """
        Continuous worker loop draining queued tasks.
        """
        while self._running:
            try:
                task_func = await self._queue.get()
                try:
                    await task_func()
                    self.processed_count += 1
                except Exception as e:
                    logger.error(f"Error executing background worker task: {e}")
                finally:
                    self._queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Background worker queue error: {e}")
                await asyncio.sleep(0.5)


# Singleton worker instance
background_worker = BackgroundWorker()
