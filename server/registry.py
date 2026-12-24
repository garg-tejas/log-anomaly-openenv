"""Process-wide record of episode results, so ``GET /grade/{episode_id}`` can find them."""

from collections import OrderedDict
from threading import Lock
from typing import Any, Dict, Optional

from models import EnvironmentMode, EpisodeResult


class ResultRegistry:
    """
    Bounded, thread-safe map of episode id to graded result.

    Every WebSocket session owns a separate environment instance, so results need
    one shared home. The answer key is only included for TRAINING episodes.
    """

    def __init__(self, max_size: int = 1000):
        self._max_size = max_size
        self._lock = Lock()
        self._results: "OrderedDict[str, Optional[Dict[str, Any]]]" = OrderedDict()

    def start(self, episode_id: str) -> None:
        """Mark an episode as running."""
        self._put(episode_id, None)

    def finish(self, episode_id: str, result: EpisodeResult, mode: EnvironmentMode) -> None:
        """Store the grade of a finished episode."""
        data = result.model_dump(mode="json")
        if mode != EnvironmentMode.TRAINING:
            # decoy_matched would confirm a wrong answer was a planted one.
            data.pop("ground_truth")
            data.pop("decoy_matched")
            data["task_id"] = result.difficulty.value  # the full id contains the seed
        self._put(episode_id, data)

    def get(self, episode_id: str) -> Optional[Dict[str, Any]]:
        """Return the grade, None while running. Raises KeyError if unknown."""
        with self._lock:
            return self._results[episode_id]

    def _put(self, episode_id: str, value: Optional[Dict[str, Any]]) -> None:
        with self._lock:
            self._results[episode_id] = value
            self._results.move_to_end(episode_id)
            while len(self._results) > self._max_size:
                self._results.popitem(last=False)


RESULTS = ResultRegistry()
