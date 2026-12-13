import json
from async_tools import (AsyncToolGateway, ToolSpec, build_demo_gateway,
                         sync_baseline, ticket_from_dict, ticket_to_dict)


def test_async_elapsed_equals_slowest_not_sum():
    gw = build_demo_gateway()
    calls = [("web_search", None, "a"), ("db_query", None, "b"),
             ("pdf_extract", None, "c"), ("image_tag", None, "d")]
    gw.run_all(calls)
    assert gw.now == 12                      # slowest tool (pdf_extract)
    assert sync_baseline([8, 5, 12, 3]) == 28


def test_completion_order_differs_from_submission_order():
    gw = build_demo_gateway()
    calls = [("pdf_extract", None, "a"), ("image_tag", None, "b")]
    done = gw.run_all(calls)
    assert [t.tool for t in done] == ["image_tag", "pdf_extract"]


def test_results_are_correct():
    gw = build_demo_gateway()
    done = gw.run_all([("db_query", None, "x")])
    assert done[0].status == "ready" and done[0].result == "42 rows"


def test_duplicate_submission_returns_same_ticket_and_runs_once():
    gw = build_demo_gateway()
    t1 = gw.submit("db_query", None, "same-key")
    t2 = gw.submit("db_query", None, "same-key")
    assert t1.ticket_id == t2.ticket_id
    gw.poll(t1, timeout_ticks=50)
    assert gw.executions == 1


def test_timeout_marks_ticket_expired():
    gw = build_demo_gateway()
    t = gw.submit("pdf_extract", None, "slow")   # latency 12
    gw.poll(t, timeout_ticks=4)
    assert t.status == "expired" and t.result is None


def test_ticket_survives_serialisation_round_trip():
    gw = build_demo_gateway()
    t = gw.run_all([("web_search", None, "rt")])[0]
    restored = ticket_from_dict(json.loads(json.dumps(ticket_to_dict(t))))
    assert restored.ticket_id == t.ticket_id
    assert restored.status == "ready" and restored.result == "3 results"


def test_distinct_keys_give_distinct_tickets():
    gw = build_demo_gateway()
    a = gw.submit("db_query", None, "k1")
    b = gw.submit("db_query", None, "k2")
    assert a.ticket_id != b.ticket_id
