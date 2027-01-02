"""EdgeInferenceRouter(strategy="lowest_latency") must try an adapter that has
never run before settling on the one with the lowest measured average."""

from apyrobo.inference.edge import EdgeInferenceRouter, MockEdgeInferenceAdapter


def _adapter(model_id: str, inferences: int = 0, total_ms: float = 0.0):
    adapter = MockEdgeInferenceAdapter(model_id)
    adapter.load()
    adapter._total_inferences = inferences
    adapter._total_latency_ms = total_ms
    return adapter


def test_an_unused_adapter_is_tried_before_a_slow_measured_one():
    slow = _adapter("slow", inferences=2, total_ms=1000.0)  # 500 ms average
    fast = _adapter("fast")
    router = EdgeInferenceRouter([slow, fast], strategy="lowest_latency")

    assert router.infer("hello").model_id == "fast"


def test_after_trying_it_the_faster_measured_adapter_keeps_winning():
    slow = _adapter("slow", inferences=2, total_ms=1000.0)
    fast = _adapter("fast")
    router = EdgeInferenceRouter([slow, fast], strategy="lowest_latency")

    picks = [router.infer("hello").model_id for _ in range(4)]

    assert picks == ["fast"] * 4


def test_a_measured_zero_average_is_the_fastest_not_infinite():
    slow = _adapter("slow", inferences=2, total_ms=1000.0)
    instant = _adapter("instant", inferences=3, total_ms=0.0)
    router = EdgeInferenceRouter([slow, instant], strategy="lowest_latency")

    assert router._pick_adapter() is instant


def test_the_lowest_measured_average_wins_when_every_adapter_has_run():
    a = _adapter("a", inferences=1, total_ms=80.0)
    b = _adapter("b", inferences=4, total_ms=120.0)  # 30 ms average
    router = EdgeInferenceRouter([a, b], strategy="lowest_latency")

    assert router._pick_adapter() is b


def test_unloaded_adapters_are_still_skipped():
    unused_unloaded = MockEdgeInferenceAdapter("off")
    slow = _adapter("slow", inferences=2, total_ms=1000.0)
    router = EdgeInferenceRouter([unused_unloaded, slow], strategy="lowest_latency")

    assert router._pick_adapter() is slow
