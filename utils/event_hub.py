"""In-process JSON event bus for the local web UI (Appendix B event types)."""

from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class DictationEvent:
    type: str
    ts: float = field(default_factory=time.time)
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_json_line(self) -> str:
        body = {"type": self.type, "ts": self.ts, **self.payload}
        return json.dumps(body, separators=(",", ":"))


class EventHub:
    """Thread-safe pub/sub; subscribers receive bounded queues for SSE clients."""

    def __init__(self, subscriber_queue_size: int = 256) -> None:
        self._lock = threading.Lock()
        self._history: List[DictationEvent] = []
        self._history_max = 500
        self._subscribers: List[queue.Queue] = []
        self._subscriber_queue_size = subscriber_queue_size

    def publish(self, event_type: str, **payload: Any) -> DictationEvent:
        event = DictationEvent(type=event_type, payload=dict(payload))
        line = event.to_json_line()
        with self._lock:
            self._history.append(event)
            if len(self._history) > self._history_max:
                self._history = self._history[-self._history_max :]
            dead: List[queue.Queue] = []
            for sub in self._subscribers:
                try:
                    sub.put_nowait(line)
                except queue.Full:
                    dead.append(sub)
            for sub in dead:
                if sub in self._subscribers:
                    self._subscribers.remove(sub)
        return event

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=self._subscriber_queue_size)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def recent_json_lines(self, limit: int = 100) -> List[str]:
        with self._lock:
            events = self._history[-limit:]
        return [e.to_json_line() for e in events]


class NullEventHub:
    """No-op hub when web UI is disabled."""

    def publish(self, event_type: str, **payload: Any) -> None:
        return None

    def subscribe(self) -> queue.Queue:
        return queue.Queue()

    def unsubscribe(self, q: queue.Queue) -> None:
        pass

    def recent_json_lines(self, limit: int = 100) -> List[str]:
        return []
