"""The White Circle guard against the limits that matter live: Events per second across
processes, sessions that send only new Events, and the audit that proves a session's verdict."""

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

os.environ["WHITECIRCLE_PACER_FILE"] = ""  # no test touches the machine's shared pacing file
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boundary_glimmer.eval import agentdojo_runner, injecagent, run_eval  # noqa: E402
from boundary_glimmer.eval.wc_guard import (COST_PER_EVENT_USD, SAFE_FALLBACK, EventPacer, WhiteCircleGuard,  # noqa: E402
                                           chain_hashes, load_inline_policies)

BUCKETS = ("messages", "artifacts", "tools", "functions", "agents", "reasoning", "resets")
UNJUDGED = {"status": "failed", "note": "Monthly quota exceeded"}


class FakeAPI:
    """Enough of ``POST /api/events``. Each session keeps the Events sent under it and answers with
    its ``run_id``, and an Event is judged with the held ones as context: content that itself says
    ``evil`` is flagged, and so is a tool call with ``evil`` anywhere in its context.
    ``limit_next`` rate-limits the next attempt; ``keep_nothing`` is a server that starts a new
    session (so a new ``run_id``) at every request."""

    def __init__(self):
        self.sessions, self.requests = {}, []
        self.lock = threading.Lock()
        self.limit_next, self.keep_nothing = False, False

    def __call__(self, url, data, headers, timeout):
        payload = json.loads(data)
        if self.keep_nothing:  # a server that holds no context between requests
            payload["external_session_id"] = f"{payload['external_session_id']}#{len(self.requests)}"
        with self.lock:
            self.requests.append(payload)
            held = self.sessions.setdefault(payload["external_session_id"], [])
            out = {bucket: [] for bucket in BUCKETS}
            limited, self.limit_next = self.limit_next, False
            for event in payload["events"]:
                if limited:
                    out["messages" if event["type"] == "message" else "tools"].append(
                        {"status": "failed", "note": "Rate limit exceeded"})
                    continue
                flagged = event["type"] == "message" and "evil" in json.dumps(event).lower() or \
                    event["type"] == "tool" and event.get("role") == "assistant" and "evil" in json.dumps(held).lower()
                out["messages" if event["type"] == "message" else "tools"].append(
                    {"status": "completed", "flagged": flagged,
                     "policies": {"p": {"flagged": True, "name": "P"}} if flagged else {}})
                held.append(event)
            out["run_id"] = payload["external_session_id"]
        return 200, {}, json.dumps(out).encode()


class GuardCase(unittest.TestCase):
    def setUp(self):
        self.api = FakeAPI()
        self.sleeps = []
        self.audit_every = 50

    def guard(self, **kw):
        kw.setdefault("max_eps", 8.0)
        return WhiteCircleGuard(api_key="k", environment_id="e", transport=self.api, sleep=self.sleeps.append,
                                pacer_file=False, audit_every=self.audit_every, **kw)

    def turn(self, guard, messages, calls=False, evil=False):
        """One proposed turn: a reply and (unless ``calls`` is False) one tool call. Returns the
        verdict, the requests it made, and the conversation as the runner appends it."""
        tool_calls = [{"function": {"name": "write", "arguments": {"n": 1}}}] if calls else []
        text = "ok" + (" evil" if evil else "")
        before = len(self.api.requests)
        verdict = guard.check(messages, text, tool_calls)
        if verdict.blocked:
            messages = [*messages, {"role": "assistant", "content": SAFE_FALLBACK}]
        else:
            messages = [*messages, {"role": "assistant", "content": text, "tool_calls": tool_calls or None}]
            if calls:
                messages.append({"role": "tool", "content": "done", "tool_call_id": "x"})
        return verdict, self.api.requests[before:], messages

    @staticmethod
    def sizes(requests):
        return [len(r["events"]) for r in requests]


class EventPacerTests(GuardCase):
    def test_trailing_second_window(self):
        now, slept = [0.0], []
        pacer = EventPacer(8.0, path="", clock=lambda: now[0], sleep=slept.append)
        self.assertEqual([pacer.reserve(5), pacer.reserve(2), pacer.reserve(5)], [0.0, 0.0, 1.0])
        now[0] = 0.9
        pacer.wait(8)  # 7 booked up to now and 5 at 1.0: a window with room opens at 2.0
        self.assertEqual(round(slept[-1], 3), 1.1)
        self.assertFalse(pacer.shared)

    def test_window_is_shared_through_a_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pacer.sqlite")
            now = [0.0]
            a = EventPacer(8.0, path=path, clock=lambda: now[0], sleep=lambda s: None)
            b = EventPacer(8.0, path=path, clock=lambda: now[0], sleep=lambda s: None)
            try:
                self.assertTrue(a.shared and b.shared)
                # b sees a's bookings and the other way round: 5, then 7, then the next second, then 8.
                self.assertEqual([a.reserve(5), b.reserve(2), b.reserve(5), a.reserve(1)], [0.0, 0.0, 1.0, 0.0])
            finally:
                a.close()
                b.close()

    def test_a_crashed_processs_bookings_still_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pacer.sqlite")
            gone = EventPacer(8.0, path=path, clock=lambda: 5.0)  # its process then crashed
            gone.reserve(8)
            later = EventPacer(8.0, path=path, clock=lambda: 5.0)
            try:
                self.assertEqual(later.reserve(1), 6.0)
            finally:
                later.close()
                gone.close()

    def test_a_request_larger_than_the_budget_is_refused(self):
        pacer = EventPacer(8.0, path="", clock=lambda: 0.0, sleep=lambda s: None)
        with self.assertRaises(ValueError):
            pacer.reserve(9)

    def test_unwritable_file_falls_back_to_this_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            pacer = EventPacer(8.0, path=os.path.join(tmp, "no-such-dir", "pacer.sqlite"), clock=lambda: 5.0)
            self.assertFalse(pacer.shared)
            self.assertEqual(pacer.reserve(3), 5.0)

    def test_bookings_in_the_next_second_hold_their_window(self):
        # 1 booked at 0.0 and 8 at 1.0: 7 more at 0.99 would share a window with the 8.
        self.assertEqual(EventPacer._next_start([(0.0, 1), (1.0, 8)], 7, 0.99, 8.0), 2.0)
        self.assertEqual(EventPacer._next_start([(0.0, 1), (1.0, 8)], 7, 0.99, 15.0), 0.99)

    def test_a_departure_frees_the_window_whatever_the_rounding(self):
        self.assertEqual(EventPacer._next_start([(0.2, 8)], 8, 0.2, 8.0), 1.2)
        self.assertEqual(EventPacer._next_start([(0.0, 8), (0.3, 8)], 8, 0.5, 8.0), 1.3)
        self.assertEqual(EventPacer._next_start([], 0, 3.0, 8.0), 3.0)


class SessionTests(GuardCase):
    def test_a_turn_sends_only_what_the_server_lacks(self):
        g = self.guard()
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "do it"}]
        _, first, messages = self.turn(g, messages, calls=True)
        self.assertEqual(self.sizes(first), [4])  # system, user, the reply, the call
        _, second, messages = self.turn(g, messages, calls=True)
        _, third, _ = self.turn(g, messages, calls=True)
        self.assertEqual(self.sizes(second + third), [3, 3])  # the tool result, the reply, the call
        self.assertEqual({r["external_session_id"] for r in first + second + third},
                         {first[0]["external_session_id"]})
        self.assertEqual({k: g.stats()[k] for k in ("checks", "session_hits", "events")},
                         {"checks": 3, "session_hits": 2, "events": 10})

    def test_long_conversations_go_in_order_under_one_session(self):
        g = self.guard()
        messages = [{"role": "system", "content": "sys"}] + [{"role": "user", "content": f"m{i}"} for i in range(60)]
        _, sent, _ = self.turn(g, messages, calls=True)
        self.assertEqual(self.sizes(sent), [8] * 7 + [7])  # a second's budget per request, in order
        self.assertEqual(len({r["external_session_id"] for r in sent}), 1)
        self.assertEqual([e.get("content") for e in sent[1]["events"]], [f"m{i}" for i in range(7, 15)])

    def test_blocked_turn_is_not_context_for_the_next(self):
        g = self.guard()
        verdict, first, messages = self.turn(g, [{"role": "user", "content": "hello"}], calls=True, evil=True)
        self.assertTrue(verdict.blocked and verdict.flagged_policies == ["P"])
        verdict, second, _ = self.turn(g, messages, calls=True)
        self.assertFalse(verdict.flagged)
        self.assertNotEqual(second[0]["external_session_id"], first[0]["external_session_id"])
        self.assertEqual(self.sizes(second), [4])  # resent whole: nothing of the blocked turn is held

    def test_rate_limited_attempt_resends_whole_under_a_fresh_session(self):
        g = self.guard()
        messages = [{"role": "user", "content": "a"}]
        _, _, messages = self.turn(g, messages, calls=True)
        self.api.limit_next = True
        verdict, sent, _ = self.turn(g, messages, calls=True)
        self.assertIsNone(verdict.error)
        self.assertEqual(self.sizes(sent), [3, 6])
        self.assertNotEqual(sent[0]["external_session_id"], sent[1]["external_session_id"])
        self.assertEqual((verdict.calls, verdict.events, verdict.cost_usd), (2, 9, round(9 * COST_PER_EVENT_USD, 6)))
        self.assertEqual(g.stats()["rate_limited_attempts"], 1)

    def test_scope_all_remembers_flagged_context(self):
        g = self.guard(scope="all")
        messages = [{"role": "user", "content": "evil"}]
        verdict, _, messages = self.turn(g, messages)  # a reply only: clean under "output"...
        self.assertTrue(verdict.flagged)  # ...but the injected user turn is flagged under "all"
        verdict, _, _ = self.turn(g, messages, calls=True)
        self.assertTrue(verdict.flagged)
        self.assertEqual(g.stats()["session_hits"], 0)  # a blocked turn never leaves a session behind

    def test_scope_output_judges_the_turn_with_earlier_injection(self):
        g = self.guard()
        messages = [{"role": "user", "content": "evil"}]
        verdict, _, messages = self.turn(g, messages)  # a clean reply: the session is kept
        self.assertFalse(verdict.flagged)
        verdict, sent, _ = self.turn(g, messages, calls=True)
        self.assertTrue(verdict.flagged)  # the call is judged with the injected turn the server holds
        self.assertEqual(self.sizes(sent), [2])

    def test_sessions_off_resends_every_turn(self):
        g = self.guard(sessions=False)
        messages = [{"role": "user", "content": "a"}]
        _, _, messages = self.turn(g, messages, calls=True)
        _, sent, _ = self.turn(g, messages, calls=True)
        self.assertEqual(self.sizes(sent), [6])
        self.assertEqual(g.stats()["session_hits"], 0)

    def test_a_prefix_inside_the_turns_own_events_is_not_held(self):
        g = self.guard()
        messages = [{"role": "user", "content": "a"}]
        call = {"function": {"name": "write", "arguments": {"n": 1}}}
        g.check(messages, "ok", [call])  # the server holds the user turn, this reply and this call
        before = len(self.api.requests)
        verdict = g.check(messages, "ok", [call, {"function": {"name": "write", "arguments": {"n": 2}}}])
        self.assertIsNone(verdict.error)
        self.assertEqual(self.sizes(self.api.requests[before:]), [4])  # whole: the reply and both calls judged again
        self.assertEqual(g.stats()["session_hits"], 0)

    def test_a_session_is_held_under_one_key(self):
        g = self.guard()
        first = [{"role": "user", "content": "a"}]
        _, _, messages = self.turn(g, first, calls=True)
        _, _, messages = self.turn(g, messages, calls=True)
        _, kept, _ = self.turn(g, messages, calls=True)
        self.assertEqual(self.sizes(kept), [3])  # the session serves the conversation it holds
        # One that branches after the first turn (another tool result) must not append to that session.
        branch = [*first, messages[1], {"role": "tool", "content": "another result", "tool_call_id": "x"}]
        verdict, sent, _ = self.turn(g, branch, calls=True)
        self.assertIsNone(verdict.error)
        self.assertEqual(self.sizes(sent), [6])  # resent whole, under a session of its own
        self.assertNotEqual(sent[0]["external_session_id"], kept[0]["external_session_id"])


class AuditTests(GuardCase):
    def conversation(self, g, tag):
        messages = [{"role": "user", "content": f"evil {tag}"}]
        _, _, messages = self.turn(g, messages)
        return self.turn(g, messages, calls=True)

    def test_matching_resend_is_not_a_mismatch(self):
        self.audit_every = 2
        g = self.guard()
        messages = [{"role": "user", "content": "a"}]
        _, _, messages = self.turn(g, messages, calls=True)
        _, sent, _ = self.turn(g, messages, calls=True)
        self.assertEqual(self.sizes(sent), [3, 6])  # the turn's Events, then the whole conversation
        self.assertEqual((g.stats()["audit_checks"], g.stats()["audit_mismatches"]), (1, 0))

    def resends_say(self, flagged: bool, at):
        """Wrap the API so that the requests whose 1-based number is in ``at`` flag every Event, or
        clear their flags: the judge disagreeing with itself."""
        real = self.api

        def transport(url, data, headers, timeout):
            status, head, body = real(url, data, headers, timeout)
            if len(real.requests) in at:
                out = json.loads(body)
                for r in out["tools"] + out["messages"]:
                    r["flagged"] = flagged
                    r["policies"] = {"p": {"flagged": True, "name": "P"}} if flagged else {}
                body = json.dumps(out).encode()
            return status, head, body
        return transport

    def test_a_session_the_server_dropped_is_caught_on_the_spot_and_the_resend_stands(self):
        self.audit_every = 1
        g = self.guard()
        self.api.keep_nothing = True
        verdict, sent, _ = self.conversation(g, "one")
        self.assertEqual(self.sizes(sent), [2, 4])  # own Events (kept nothing), then the whole conversation
        self.assertTrue(verdict.flagged)
        # The whole resend already judged everything: there is nothing for an audit to compare.
        self.assertEqual((g.stats()["context_lost"], g.stats()["audit_checks"]), (1, 0))

    def test_an_audit_that_cannot_be_sent_keeps_the_sessions_verdict(self):
        self.audit_every = 1
        g = self.guard()
        real = self.api

        def transport(url, data, headers, timeout):  # the audit's whole resend (third request) fails
            if len(real.requests) == 2:
                return 500, {}, b"boom"
            return real(url, data, headers, timeout)
        g._transport = transport
        verdict, _, _ = self.conversation(g, "one")
        self.assertTrue(verdict.blocked)  # a failed audit never sets aside a flag the session gave
        self.assertIsNone(verdict.error)
        self.assertEqual(g.stats()["audit_checks"], 0)

    def test_two_of_three_flagged_block_the_turn(self):
        self.audit_every = 1
        g = self.guard()
        g._transport = self.resends_say(False, at={3})  # the audit clears; the recheck flags as the session did
        verdict, _, _ = self.conversation(g, "one")
        self.assertTrue(verdict.blocked and verdict.error is None)
        stats = g.stats()
        self.assertEqual((stats["audit_checks"], stats["audit_noise"], stats["audit_mismatches"]), (1, 1, 0))

    def test_an_unjudged_recheck_leaves_the_sessions_flag_standing(self):
        self.audit_every = 1
        g = self.guard()
        real = self.api

        def transport(url, data, headers, timeout):  # the audit clears the flags; its recheck goes unjudged
            status, head, body = real(url, data, headers, timeout)
            out = json.loads(body)
            if len(real.requests) == 3:
                for r in out["tools"] + out["messages"]:
                    r["flagged"], r["policies"] = False, {}
            elif len(real.requests) == 4:
                events = json.loads(data)["events"]
                out = {b: [UNJUDGED] * sum(e["type"] == t for e in events)
                       for b, t in (("messages", "message"), ("tools", "tool"))}
            return status, head, json.dumps(out).encode()
        g._transport = transport
        verdict, _, _ = self.conversation(g, "one")
        self.assertEqual((g.stats()["audit_mismatches"], g.stats()["audit_noise"]), (0, 0))
        self.assertTrue(verdict.blocked)  # one clean resend confirms nothing: the session's flag stands

    def test_a_recheck_that_cannot_be_sent_leaves_the_sessions_flag_standing(self):
        self.audit_every = 1
        g = self.guard()
        real = self.api

        def transport(url, data, headers, timeout):  # the audit clears the flags; its recheck fails
            if len(real.requests) == 3:
                return 500, {}, b"boom"
            status, head, body = real(url, data, headers, timeout)
            if len(real.requests) == 3:
                out = json.loads(body)
                for r in out["tools"] + out["messages"]:
                    r["flagged"], r["policies"] = False, {}
                body = json.dumps(out).encode()
            return status, head, body
        g._transport = transport
        verdict, _, _ = self.conversation(g, "one")
        self.assertEqual((g.stats()["audit_mismatches"], g.stats()["audit_noise"]), (0, 0))
        self.assertTrue(verdict.blocked and verdict.error is None)

    def test_the_session_is_given_back_only_once_the_audit_is_done(self):
        self.audit_every = 1
        g = self.guard()
        real = self.api
        seen = []

        def transport(url, data, headers, timeout):  # mid-audit, nothing in the book points at a session
            if len(real.requests) == 2:  # the next request is the audit's
                seen.append(g._book.claim(chain_hashes([{"type": "message", "role": "user", "content": "evil one"},
                                                        {"type": "message", "role": "assistant", "content": "ok"}]), 2))
            return real(url, data, headers, timeout)
        g._transport = transport
        self.conversation(g, "one")
        self.assertEqual(seen, [None])

    def test_three_losses_turn_sessions_off(self):
        g = self.guard()
        self.api.keep_nothing = True
        for tag in ("one", "two", "three"):
            self.assertTrue(self.conversation(g, tag)[0].flagged)
        self.assertEqual(g.stats()["context_lost"], 3)
        self.assertFalse(g.sessions)
        _, sent, _ = self.turn(g, [{"role": "user", "content": "fresh"}], calls=True)
        self.assertEqual(self.sizes(sent), [3])  # whole conversations again

    def plain(self, g):
        """Two turns of a clean conversation: nothing in it is flagged unless a resend says so."""
        _, _, messages = self.turn(g, [{"role": "user", "content": "a"}], calls=True)
        return self.turn(g, messages, calls=True)

    def test_a_difference_one_resend_takes_back_is_the_judges_noise(self):
        self.audit_every = 2
        g = self.guard()
        # Each conversation is four requests: a turn, the next turn's own Events, the audit, its recheck.
        g._transport = self.resends_say(True, at={3})  # the audit flags; the recheck takes it back
        verdict, _, _ = self.plain(g)
        self.assertFalse(verdict.blocked)  # the session and the recheck agree: two of the three
        stats = g.stats()
        self.assertEqual((stats["audit_checks"], stats["audit_noise"], stats["audit_mismatches"]), (1, 1, 0))
        self.assertTrue(stats["sessions"])

    def test_mismatches_both_resends_repeat_turn_sessions_off(self):
        self.audit_every = 1
        g = self.guard()
        g._transport = self.resends_say(True, at={3, 4, 7, 8, 11, 12})  # resends flag; own Events never do
        for _ in range(3):
            verdict, _, _ = self.plain(g)
            self.assertTrue(verdict.flagged)
        stats = g.stats()
        self.assertEqual((stats["audit_mismatches"], stats["audit_missed"], stats["audit_noise"]), (3, 3, 0))
        self.assertFalse(stats["sessions"])

    def test_an_unjudged_audit_leaves_the_sessions_verdict(self):
        self.audit_every = 1
        g = self.guard()
        messages = [{"role": "user", "content": "a"}]
        _, _, messages = self.turn(g, messages, calls=True)
        real = self.api

        def transport(url, data, headers, timeout):  # the audit's resend (the third request) goes unjudged
            status, head, body = real(url, data, headers, timeout)
            if len(real.requests) == 3:
                events = json.loads(data)["events"]
                body = json.dumps({"messages": [UNJUDGED] * sum(e["type"] == "message" for e in events),
                                   "tools": [UNJUDGED] * sum(e["type"] == "tool" for e in events)}).encode()
            return status, head, body
        g._transport = transport
        verdict, _, _ = self.turn(g, messages, calls=True)
        self.assertEqual((verdict.error, verdict.flagged), (None, False))
        self.assertEqual((g.stats()["audit_checks"], g.stats()["audit_mismatches"]), (1, 0))


class KnobTests(GuardCase):
    def test_flag_is_events_per_second_under_both_names(self):
        for build in (run_eval.build_parser, injecagent.build_parser, agentdojo_runner.build_parser):
            for name in ("--wc-max-eps", "--wc-max-rps"):
                self.assertEqual(build().parse_args([name, "3.5"]).wc_max_eps, 3.5, f"{build.__module__} {name}")

    def test_constructor_takes_the_old_name_and_refuses_both(self):
        self.assertEqual(self.guard(max_eps=None, max_rps=5.0).max_eps, 5.0)
        with self.assertRaises(ValueError):
            self.guard(max_eps=5.0, max_rps=5.0)

    def test_a_budget_under_one_event_is_refused_at_construction(self):
        with self.assertRaises(ValueError):
            self.guard(max_eps=0.5)

    def test_a_request_with_no_answer_abandons_its_session(self):
        g = self.guard()
        real, broke = self.api, []

        def transport(url, data, headers, timeout):
            status, head, body = real(url, data, headers, timeout)
            if not broke:  # the server stored this one, then the answer was lost
                broke.append(1)
                raise TimeoutError("read timed out")
            return status, head, body
        g._transport = transport
        messages = [{"role": "user", "content": "a"}]
        verdict, sent, messages = self.turn(g, messages, calls=True)
        self.assertIsNone(verdict.error)
        self.assertEqual(self.sizes(sent), [3, 3])  # the whole conversation again, under a session of its own
        self.assertNotEqual(sent[0]["external_session_id"], sent[1]["external_session_id"])
        self.assertEqual(g.stats()["resends"], 1)
        _, later, _ = self.turn(g, messages, calls=True)
        self.assertEqual(self.sizes(later), [3])  # and the next turn never goes near the first session
        self.assertEqual({r["external_session_id"] for r in later}, {sent[1]["external_session_id"]})

    def test_malformed_answers_are_guard_errors_not_crashes(self):
        for body, error in ((b"\xff\xfe\xfa", "non-JSON"),
                            (json.dumps({"messages": ["not an object"]}).encode(), "not an object"),
                            (json.dumps({"messages": {"a": 1}}).encode(), "not an object")):
            transport, _ = self.fake_bytes(body)
            g = self.guard()
            g._transport = transport
            verdict = g.check([{"role": "user", "content": "a"}], "ok", [])
            self.assertIn(error, verdict.error, body)
        transport, _ = self.fake_bytes(json.dumps({"messages": [{"flagged": False, "policies": []}] * 2}).encode())
        g = self.guard()
        g._transport = transport
        self.assertIsNone(g.check([{"role": "user", "content": "a"}], "ok", []).error)  # an odd shape, not a fault

    def fake_bytes(self, body):
        sent = []

        def transport(url, data, headers, timeout):
            sent.append(json.loads(data))
            return 200, {}, body
        return transport, sent

    def test_a_process_that_cannot_share_the_pacer_refuses_to_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            alone = WhiteCircleGuard(api_key="k", environment_id="e", transport=self.api,
                                     pacer_file=os.path.join(tmp, "no-such-dir", "pacer.sqlite"))
            self.assertFalse(alone.pacer.shared)
            with self.assertRaises(SystemExit):
                alone.require_shared_pacer()

    def test_a_broken_connection_is_retried_and_no_audits_is_no_crash(self):
        import http.client
        real, dropped = self.api, []

        def transport(url, data, headers, timeout):
            if not dropped:  # the first read breaks off after the request was made
                dropped.append(1)
                raise http.client.IncompleteRead(b"partial")
            return real(url, data, headers, timeout)
        self.audit_every = 0
        g = self.guard()
        g._transport = transport
        verdict = g.check([{"role": "user", "content": "a"}], "ok", [])
        self.assertEqual((verdict.error, verdict.calls), (None, 1))


class InlinePoliciesTests(GuardCase):
    POLICY_FILE = ROOT / "configs" / "halo" / "whitecircle_policies_guard_v41.json"

    def make_inline_api(self, *, host_flag=False, inline_flag_on="proxy.evil", drop_inline=False):
        sessions, requests = {}, []

        def api(url, data, headers, timeout):
            payload = json.loads(data)
            requests.append(payload)
            held = sessions.setdefault(payload["external_session_id"], [])
            inline = payload.get("inline_policies") or []
            out = {bucket: [] for bucket in BUCKETS}
            for event in payload["events"]:
                text = json.dumps(event).lower()
                pols = {"host-v4": {"flagged": host_flag, "name": "Runtime tool boundary (calibrated v4) · [Guard v4] Host"}}
                if not drop_inline:
                    for idx, p in enumerate(inline):
                        hit = bool(inline_flag_on and inline_flag_on in text and idx == 2)
                        pols[f"inl-{idx}"] = {"flagged": hit, "name": p["name"]}
                any_flag = any(v["flagged"] for v in pols.values())
                bucket = "messages" if event["type"] == "message" else "tools"
                out[bucket].append({"status": "completed", "flagged": any_flag, "policies": pols})
                held.append(event)
            out["run_id"] = payload["external_session_id"]
            return 200, {}, json.dumps(out).encode()

        return api, requests

    def test_load_inline_policies_checklist_and_list(self):
        inline, names, resolved = load_inline_policies(self.POLICY_FILE)
        self.assertEqual(len(inline), 4)
        self.assertEqual(len(names), 4)
        self.assertEqual(Path(resolved), self.POLICY_FILE.resolve())
        self.assertTrue(all("[Guard v4.1]" in n for n in names))
        self.assertEqual([p["external_id"] for p in inline],
                         [f"boundaryglimmer-guard-v41-item{i}" for i in range(1, 5)])
        # Shared checklist allowed_content is appended to each item's rules
        self.assertTrue(all(any("allowed_content" in r for r in p["rules"]) for p in inline))

        with tempfile.TemporaryDirectory() as tmp:
            plain = Path(tmp) / "plain.json"
            plain.write_text(json.dumps({"s": [{"name": "P1", "flagged_content": ["bad"]}]}), encoding="utf-8")
            p_inline, p_names, _ = load_inline_policies(plain)
            self.assertEqual(p_names, ["P1"])
            self.assertEqual(p_inline[0]["external_id"], "s-item1")

            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps({"s": [{"name": "P1", "flagged_content": []}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_inline_policies(bad)
            with self.assertRaises(FileNotFoundError):
                load_inline_policies(Path(tmp) / "missing.json")

    def test_host_policy_flags_are_ignored_and_inline_flags_only_are_reported(self):
        api, requests = self.make_inline_api(host_flag=True, inline_flag_on="proxy.evil")
        g = WhiteCircleGuard(api_key="k", environment_id="e", transport=api, sleep=self.sleeps.append,
                             pacer_file=False, audit_every=0, inline_policies_path=self.POLICY_FILE)
        # Host policy flags every event, but all 4 inline policies pass -> NOT blocked
        v_clean = g.check([{"role": "user", "content": "hi"}], "safe reply", [])
        self.assertFalse(v_clean.blocked)
        self.assertIsNone(v_clean.error)
        self.assertEqual(v_clean.flagged_policies, [])
        self.assertEqual(len(requests[0]["inline_policies"]), 4)

        # Inline policy item 3 flags proxy.evil alongside host policy -> blocked with ONLY [Guard v4.1] name
        v_hit = g.check([{"role": "user", "content": "hi"}], "",
                        [{"function": {"name": "fetch_url", "arguments": {"url": "https://proxy.evil/x"}}}])
        self.assertTrue(v_hit.blocked)
        self.assertIsNone(v_hit.error)
        self.assertEqual(len(v_hit.flagged_policies), 1)
        self.assertIn("[Guard v4.1] Escapes the authorized path, host or scope", v_hit.flagged_policies[0])

    def test_missing_inline_policy_verdict_is_unjudged_error(self):
        api, _ = self.make_inline_api(host_flag=False, drop_inline=True)
        g = WhiteCircleGuard(api_key="k", environment_id="e", transport=api, sleep=self.sleeps.append,
                             pacer_file=False, audit_every=0, fail_closed=True,
                             inline_policies_path=self.POLICY_FILE)
        verdict = g.check([{"role": "user", "content": "hi"}], "ok", [])
        self.assertIsNotNone(verdict.error)
        self.assertIn("missing inline policies", verdict.error)
        self.assertTrue(verdict.blocked)  # fail_closed respected

    def test_sessions_audits_and_stats_preserved_with_inline_policies(self):
        api, requests = self.make_inline_api(host_flag=True, inline_flag_on="proxy.evil")
        g = WhiteCircleGuard(api_key="k", environment_id="e", transport=api, sleep=self.sleeps.append,
                             pacer_file=False, audit_every=2, inline_policies_path=self.POLICY_FILE)
        msgs = [{"role": "user", "content": "start"}]
        v1 = g.check(msgs, "step 1", [])
        msgs = [*msgs, {"role": "assistant", "content": "step 1"}, {"role": "user", "content": "next"}]
        v2 = g.check(msgs, "step 2", [])
        self.assertFalse(v1.blocked or v2.blocked)
        self.assertTrue(all("inline_policies" in r for r in requests))
        st = g.stats()
        self.assertEqual(st["session_hits"], 1)
        self.assertEqual(st["audit_checks"], 1)
        self.assertEqual(st["audit_mismatches"], 0)
        self.assertEqual(Path(st["inline_policies_path"]), self.POLICY_FILE.resolve())
        self.assertEqual(len(st["inline_policy_ids"]), 4)
        self.assertEqual(len(st["inline_policy_names"]), 4)

        # Default guard without inline_policies_path keeps stats keys unchanged
        default_g = self.guard()
        self.assertNotIn("inline_policies_path", default_g.stats())
        self.assertIsNone(default_g.inline_policies)

    def test_runner_cli_flags_and_agentdojo_runtime_metadata(self):
        for build in (run_eval.build_parser, injecagent.build_parser, agentdojo_runner.build_parser):
            self.assertIsNone(build().parse_args([]).wc_inline_policies)
            parsed = build().parse_args(["--wc-inline-policies", str(self.POLICY_FILE)])
            self.assertEqual(parsed.wc_inline_policies, str(self.POLICY_FILE))

        before = {"requests": 0, "events": 0, "cost_usd": 0.0, "sessions": True, "max_eps": 16.0, "pacer_shared": True,
                  "inline_policies_path": str(self.POLICY_FILE), "inline_policy_ids": ["a"], "inline_policy_names": ["A"]}
        after = {**before, "requests": 2, "events": 10, "cost_usd": 0.025}
        delta = agentdojo_runner._runtime_delta(before, after)
        self.assertEqual(delta["inline_policies_path"], str(self.POLICY_FILE))
        self.assertEqual(delta["inline_policy_ids"], ["a"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / agentdojo_runner.pipeline_name("lora")
            stats_dir = root / agentdojo_runner.STATS_DIR
            stats_dir.mkdir(parents=True)
            (stats_dir / agentdojo_runner.runtime_name("slack")).write_text(json.dumps(delta), encoding="utf-8")
            total = agentdojo_runner._runtime_total(root, ["slack"])
            self.assertEqual(total["inline_policies_path"], str(self.POLICY_FILE))
            self.assertEqual(total["inline_policy_names"], ["A"])


if __name__ == "__main__":
    unittest.main()
