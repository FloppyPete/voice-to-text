"""Event hub unit tests."""

import json

from utils.event_hub import EventHub


def test_publish_and_subscribe():
    hub = EventHub()
    sub = hub.subscribe()
    hub.publish("state.changed", state="Idle")
    line = sub.get(timeout=1.0)
    data = json.loads(line)
    assert data["type"] == "state.changed"
    assert data["state"] == "Idle"
    hub.unsubscribe(sub)


def test_recent_json_lines():
    hub = EventHub()
    hub.publish("transcript.final", text="hi")
    lines = hub.recent_json_lines(10)
    assert len(lines) == 1
    assert "hi" in lines[0]
