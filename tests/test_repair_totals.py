from eval.harness import count_completed_repairs


def test_repairs_are_counted_across_replans():
    trace = [
        {"node": "developer", "event": "initial write"},
        {"node": "developer", "event": "patch #1"},
        {"node": "developer", "event": "patch #2"},
        {"node": "planner", "event": "replan"},
        {"node": "developer", "event": "initial write"},
        {"node": "developer", "event": "patch #1"},
        {"node": "developer", "event": "unreadable reply, retry failed"},
    ]
    assert count_completed_repairs(trace) == 3
    assert count_completed_repairs([{"node": "planner", "event": "patch #1"}]) == 0
