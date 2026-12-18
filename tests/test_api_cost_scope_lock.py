import threading

from shinka.api_budget import ApiCostScope, api_cost_lock


def test_acknowledge_concurrent_with_record_and_reentrant_outer_lock():
    scope = ApiCostScope(exhausted=lambda: False)
    n_threads = 8
    iters = 500
    barrier = threading.Barrier(n_threads * 2)

    def _recorder():
        barrier.wait()
        for _ in range(iters):
            scope.record(1.0)

    def _acknowledger():
        barrier.wait()
        for _ in range(iters):
            scope.acknowledge(1.0)

    threads = [threading.Thread(target=_recorder) for _ in range(n_threads)] + [
        threading.Thread(target=_acknowledger) for _ in range(n_threads)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
        assert not t.is_alive()

    # Drain any remaining pending balance atomically under the outer lock
    # (mirrors ShinkaEvolveRunner._post_api_cost / _settle_initial_costs).
    with api_cost_lock:
        remaining = scope.pending
        scope.acknowledge(remaining)
    assert scope.pending == 0.0
