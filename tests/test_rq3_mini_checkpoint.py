from types import SimpleNamespace

import pytest

from tracecalib.control import rq3_mini_checkpoint
from tracecalib.control.rq3 import ResourceUsage
from tracecalib.control.rq3_mini_checkpoint import MiniSweCheckpoint


def test_checkpoint_restores_independent_state_only_on_the_matching_image(monkeypatch):
    clock = SimpleNamespace(time=lambda: 20.0)
    monkeypatch.setattr(rq3_mini_checkpoint, "time", clock)

    def fresh():
        return SimpleNamespace(
            config=SimpleNamespace(model_dump=lambda **_: {"step_limit": 10}),
            messages=[],
            extra_template_vars={},
            n_calls=0,
            cost=0.0,
            n_consecutive_format_errors=0,
            _start_time=10.0,
        )

    source = fresh()
    source.messages = [{"role": "user", "content": "observation", "extra": {"result": [0]}}]
    source.extra_template_vars = {"task": "fixture"}
    source.n_calls = 3
    source.cost = 0.25
    source.n_consecutive_format_errors = 2
    baseline = ResourceUsage(input_tokens=300, output_tokens=30, tests=1, wall_seconds=10)
    checkpoint = MiniSweCheckpoint.capture(source, image_id="sha256:fixture", usage=baseline)
    clock.time = lambda: 40.0

    left = fresh()
    with pytest.raises(ValueError, match="filesystem snapshot"):
        checkpoint.restore(left, image_id="sha256:wrong")
    assert checkpoint.restore(left, image_id="sha256:fixture") == baseline
    assert (left.n_calls, left.cost, left.n_consecutive_format_errors) == (3, 0.25, 2)
    assert left._start_time == 30.0
    with pytest.raises(ValueError, match="fresh agent"):
        checkpoint.restore(left, image_id="sha256:fixture")

    left.messages[0]["extra"]["result"].append(1)
    left.extra_template_vars["task"] = "branch-local change"
    right = fresh()
    checkpoint.restore(right, image_id="sha256:fixture")
    assert right.messages == source.messages
    assert right.messages[0]["extra"]["result"] == [0]
    assert right.extra_template_vars == {"task": "fixture"}
