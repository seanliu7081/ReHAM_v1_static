"""Measure how the first executable batch and any later commands fared."""


def first_batch(events, steps):
    """Measurements and protocol repair may precede execution. Require actuator receipts."""
    orders = [(i, e) for i, e in enumerate(events)
              if e["event"] == "v3_contract" and e["answer"]["status"] == "execute"]
    if not orders:
        return {"state": "no_executable_batch"}
    index, batch = orders[0]
    queue = batch["queue"]
    expected = len(batch["answer"]["segments"])
    tail = events[index+1:]
    ends = [e for e in tail if e["event"] == "v3_segment_end" and e["queue"] == queue]
    complete = (expected > 0 and [e["index"] for e in ends] == list(range(expected))
                and all(e["result"]["ok"] for e in ends))
    handoff = next((e for e in tail if e["event"] == "v3_handoff" and e["queue"] == queue), None)
    failure = next((e for e in ends if not e["result"]["ok"]), None)
    reason = (failure["result"]["reason"] if failure else handoff["feedback"]["reason"] if handoff else None)
    request = next((i for i, e in enumerate(events) if i > index and e["event"] == "model_request"), None)
    # Only count acknowledged actions from a later batch.
    later = {e["queue"]: e["step"] for i, e in orders if request is not None and i > request}
    tick = next((s for s in steps if s["queue"] in later and s["step"] > later[s["queue"]]
                 and s["phase"] in ("trajectory", "settle", "contact", "gripper")
                 and s.get("segment") is not None and s.get("candidate") is not None
                 and s["executed"] and s["acknowledged"] and not s.get("interrupted")), None)
    rejected = next((e for e in tail if e["event"] == "v3_segment_end" and e["queue"] in later
                     and not e["result"]["ok"]), None)
    return dict(state="complete" if complete else "incomplete", queue=queue, segments=expected,
                passed=sum(e["result"]["ok"] for e in ends), reason=reason,
                handoff_step=handoff["step"] if handoff else None,
                request_step=events[request]["step"] if request is not None else None,
                next_queue=tick["queue"] if tick else None, next_step=tick["step"] if tick else None,
                next_refusal=rejected["result"]["reason"] if rejected else None)
