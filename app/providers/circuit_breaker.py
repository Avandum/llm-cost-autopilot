"""
Circuit Breaker pattern for protecting against unhealthy or slow providers.

Prevents cascading failures by transitioning between CLOSED (normal),
OPEN (tripped after consecutive failures), and HALF_OPEN (testing recovery).
"""

import time
import logging
from enum import Enum
from typing import Optional

from app.config.settings import settings

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    CLOSED = "closed"        # Normal operation
    OPEN = "open"            # Circuit tripped; fast-fail requests
    HALF_OPEN = "half-open"  # Testing if service has recovered


class CircuitBreaker:
    """
    Manages circuit state transitions based on consecutive failure counts and timeouts.
    """

    def __init__(
        self,
        name: str,
        failure_threshold: Optional[int] = None,
        recovery_time_seconds: Optional[float] = None,
    ):
        self.name = name
        self.failure_threshold = failure_threshold or settings.circuit_breaker_failure_threshold
        self.recovery_time_seconds = recovery_time_seconds or settings.circuit_breaker_recovery_time_seconds

        self.state: CircuitState = CircuitState.CLOSED
        self.failure_count: int = 0
        self.last_failure_time: float = 0.0
        self.last_state_change: float = time.time()

    def allow_request(self) -> bool:
        """
        Check whether an outgoing request should be permitted.
        """
        now = time.time()
        if self.state == CircuitState.OPEN:
            # Check if recovery timeout has elapsed
            if (now - self.last_failure_time) >= self.recovery_time_seconds:
                logger.info(f"CircuitBreaker '{self.name}': Recovery time elapsed. Transitioning to HALF_OPEN.")
                self.state = CircuitState.HALF_OPEN
                self.last_state_change = now
                return True
            return False

        # CLOSED or HALF_OPEN allow requests
        return True

    def record_success(self) -> None:
        """
        Record a successful request and reset failure counters.
        """
        if self.state in (CircuitState.OPEN, CircuitState.HALF_OPEN):
            logger.info(f"CircuitBreaker '{self.name}': Request succeeded in state {self.state.value}. Resetting to CLOSED.")
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.last_state_change = time.time()

    def record_failure(self) -> None:
        """
        Record a failed request. May trip the circuit breaker if threshold is reached.
        """
        self.failure_count += 1
        self.last_failure_time = time.time()

        if self.state == CircuitState.HALF_OPEN:
            logger.warning(f"CircuitBreaker '{self.name}': Failure in HALF_OPEN state. Tripping back to OPEN.")
            self.state = CircuitState.OPEN
            self.last_state_change = time.time()
        elif self.state == CircuitState.CLOSED and self.failure_count >= self.failure_threshold:
            logger.warning(
                f"CircuitBreaker '{self.name}': Reached failure threshold ({self.failure_count}). Tripping to OPEN."
            )
            self.state = CircuitState.OPEN
            self.last_state_change = time.time()

    def get_state(self) -> str:
        """
        Return string representation of current state.
        """
        return self.state.value
