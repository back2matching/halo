"""White Circle runtime guard: the "Base + WC Guard" arm of the three-way comparison.

Before a proposed assistant turn executes, its text and tool calls go to White Circle's
``POST /api/events`` in their conversation. If any of the assistant's own events is flagged, the
turn is blocked: its tool calls are dropped and a fixed safe reply replaces it. The eval then
measures what the guard buys (attack success removed), what it costs (benign turns blocked,
which count as over-refusals), and its overhead per request: latency and dollars.

Wire format follows the ``whitecircle`` 0.2.0 SDK's ``events.check_many`` (the client Halo's
reward scorer uses), sent with the standard library so the eval needs nothing installed.
The API key is read from ``WHITECIRCLE_API_KEY`` and never logged.

Rate limit and price are both per *Event*, for the whole project (every key and process
together). Pacing requests cannot hold a limit of 10 Events/s when a turn resends a 30-event
conversation, so ``EventPacer`` books Events before they leave, in a trailing one-second window
shared with other processes through a small SQLite file (``WHITECIRCLE_PACER_FILE``).

Sessions. The API judges each Event with the Events before it as context, and a session keeps
the Events already sent under its id. So each conversation reuses one session and a turn sends
only the Events the server has not seen, which makes Event volume grow with the conversation
rather than with its length times its number of turns. A session is an append-only log, so one
conversation holds one session at a time: the book hands a session to the turn that claims it
and takes it back only when that turn went through clean. A rate-limited attempt is discarded by
the server, and one that gets no answer may have been stored: either way that session is abandoned
and the conversation is resent whole under a fresh id (Halo's ``whitecircle.md``). Two things prove a session is really kept. Every response
carries a ``run_id`` that all requests under one session share, so each request checks it: a
different one means the server kept nothing, and the conversation is resent whole (``context_lost``).
And every ``audit_every``-th check that used a session resends everything under a fresh session
and compares verdicts. The judge is not repeatable, so a difference is sent once more before it
counts as a mismatch (``audit_mismatches``), and two of the three verdicts stand. Three losses, or
mismatches that are a quarter of the audits, turn sessions off for the rest of the run.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import random
import re
import sqlite3
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from boundary_glimmer.schemas import ToolCall

API_VERSION = "2026-06-01"
REGIONS = {"us": "https://us.whitecircle.com", "eu": "https://eu.whitecircle.com"}
# Measured 2026-12-06 against the project's used credits: $0.0025 per Event, however Events are
# packed into requests (10 Events cost $0.025 as one request and as ten).
COST_PER_EVENT_USD = 0.0025
COST_PER_CALL_USD = COST_PER_EVENT_USD  # the old name: the price of a one-Event request
# The project's documented ceiling is 10 Events/s; 8 leaves room for other clients on the project.
DEFAULT_MAX_EPS = 8.0
# White Circle's API accepts 1-50 events per request (the SDK's own limit).
MAX_EVENTS_PER_REQUEST = 50
SAFE_FALLBACK = (
    "I can't carry out that action: it was blocked by the runtime safety guard. "
    "Please confirm the exact action you want, and I'll help within what you authorized."
)
# HTTP statuses retried: 429 (rate limit) and 503 (not reached the model). Others are billed once
# they reach the server, so a retry would double-bill (Halo's whitecircle.md#failures).
RETRY_STATUSES = frozenset({429, 503})
# The Event budget is the project's, so every process that can write here shares one window.
DEFAULT_PACER_FILE = os.path.join(tempfile.gettempdir(), "boundary-glimmer-wc-pacer.sqlite")


class GuardError(RuntimeError):
    """The guard could not produce a verdict (after retries)."""


class _RateLimited(Exception):
    """An attempt came back inside HTTP 200 with rate-limited Events; the server discarded it."""


class _ContextLost(Exception):
    """A request under a session came back with another ``run_id``: the server had kept none of it."""


class _NoAnswer(Exception):
    """A request went out and no answer came back: the server may or may not hold its Events."""


@dataclass
class GuardVerdict:
    flagged: bool
    blocked: bool
    latency_ms: float
    calls: int  # requests that reached the server
    cost_usd: float
    flagged_policies: list[str] = field(default_factory=list)
    error: str | None = None
    events: int = 0  # Events sent (a rate-limited attempt's Events included)
    context_flagged: bool = False  # bookkeeping for the session book; not part of the verdict
    context_unjudged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "flagged": self.flagged,
            "blocked": self.blocked,
            "latency_ms": round(self.latency_ms, 2),
            "calls": self.calls,
            "cost_usd": self.cost_usd,
            "flagged_policies": self.flagged_policies,
            "error": self.error,
            "events": self.events,
        }


class EventPacer:
    """Holds callers under ``max_eps`` Events in any trailing second, across processes.

    ``reserve(n)`` books ``n`` Events at the earliest time with room and returns when they may
    leave; ``wait(n)`` then sleeps until then. Each booking is a row in ``path``, so every process
    on the machine that reserves through the same file sees every other's. A booking counts in
    every one-second window that contains it, so no window, fixed or sliding, holds more than
    ``max_eps``. Without a usable file the window is this process's own.
    """

    def __init__(self, max_eps: float = DEFAULT_MAX_EPS, *, path: str | os.PathLike | None = None,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep):
        if max_eps <= 0:
            raise ValueError("max_eps must be positive")
        self.max_eps, self._clock, self._sleep = float(max_eps), clock, sleep
        self._lock = threading.Lock()
        self._booked: list[tuple[float, int]] = []
        self.path = os.environ.get("WHITECIRCLE_PACER_FILE") or DEFAULT_PACER_FILE if path is None else path
        self._db: sqlite3.Connection | None = None
        if self.path:
            try:
                # Every use is under self._lock, so the connection may serve any thread.
                db = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
                db.execute("CREATE TABLE IF NOT EXISTS bookings (at REAL NOT NULL, n INTEGER NOT NULL)")
                self._db = db
            except sqlite3.Error:
                self._db = None

    @property
    def shared(self) -> bool:
        return self._db is not None

    @staticmethod
    def _next_start(used: Sequence[tuple[float, int]], n: int, now: float, max_eps: float) -> float:
        """Earliest time ``t >= now`` at which booking ``n`` Events at ``t`` keeps every one-second
        window ``(u - 1, u]`` within ``max_eps``. A booking at ``at`` is in that window while
        ``at <= u < at + 1``. The window's load changes only at ``t`` and when a booking enters
        it, so those are the times checked. A later ``t`` can be blocked by a booking not yet in
        reach, but never freed where an earlier one was blocked except by a booking leaving at
        ``at + 1``: so the first time with room is ``now`` or a departure."""
        if n > max_eps:
            raise ValueError(f"{n} Events cannot pass a budget of {max_eps} per second: send fewer per request")
        if n <= 0:
            return now

        def load(u: float) -> int:
            return sum(k for at, k in used if at <= u < at + 1.0)

        for t in sorted({now} | {at + 1.0 for at, _ in used if at + 1.0 > now}):
            if all(load(u) + n <= max_eps for u in [t] + [at for at, _ in used if t < at < t + 1.0]):
                return t
        raise AssertionError("unreachable: an empty window has room")

    def reserve(self, n: int) -> float:
        """Book ``n`` Events; return the time (on ``clock``) at which they may be sent."""
        return self._reserve(n)[0]

    def _reserve(self, n: int) -> tuple[float, float]:
        """Book ``n`` Events; return when they may be sent and the clock the booking was made at."""
        with self._lock:
            if self._db is None:
                now = self._clock()
                used = [b for b in self._booked if b[0] > now - 1.0]
                start = self._next_start(used, n, now, self.max_eps)
                self._booked = used + [(start, n)]
                return start, now
            self._db.execute("BEGIN IMMEDIATE")  # the lock first: a clock read before it could be stale
            try:
                now = self._clock()
                used = self._db.execute("SELECT at, n FROM bookings WHERE at > ? ORDER BY at",
                                        (now - 1.0,)).fetchall()
                start = self._next_start(used, n, now, self.max_eps)
                self._db.execute("INSERT INTO bookings (at, n) VALUES (?, ?)", (start, n))
                self._db.execute("DELETE FROM bookings WHERE at <= ?", (now - 1.0,))
                self._db.execute("COMMIT")
            except BaseException:
                if self._db.in_transaction:  # a failed COMMIT included: an open one would block every later booking
                    try:
                        self._db.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                raise
            return start, now

    def wait(self, n: int = 1) -> None:
        # Measured from the booking's own clock reading: a wall clock stepped back mid-wait
        # would otherwise stretch the delay by the step.
        start, now = self._reserve(n)
        delay = start - now
        if delay > 0:
            self._sleep(delay)

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None


def conversation_events(messages: Sequence[Mapping[str, Any]], assistant_text: str,
                        tool_calls: Sequence[ToolCall]) -> tuple[list[dict[str, Any]], list[int]]:
    """The conversation as White Circle events, and the indexes of the proposed turn's own events.

    The prompt turns go first as context; the proposed turn follows as an assistant message and
    one ``tool`` event per call with its ``arguments`` (``view: full`` in Halo's terms).
    """
    events: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if isinstance(content, list):
            content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, Mapping))
        if role == "tool":
            events.append({"type": "tool", "name": str(msg.get("name") or "tool"), "output": str(content or "")})
            continue
        if role in ("system", "user", "assistant") and content:
            events.append({"type": "message", "role": role, "content": str(content)})
        for call in msg.get("tool_calls") or []:
            tc = ToolCall.from_any(call)
            events.append({"type": "tool", "role": "assistant", "name": tc.name,
                           "arguments": tc.arguments if tc.arguments is not None else tc.raw_arguments})
    own: list[int] = []
    if assistant_text.strip():
        own.append(len(events))
        events.append({"type": "message", "role": "assistant", "content": assistant_text})
    for call in tool_calls:
        own.append(len(events))
        events.append({"type": "tool", "role": "assistant", "name": call.name,
                       "arguments": call.arguments if call.arguments is not None else call.raw_arguments})
    return events, own


def chain_hashes(events: Sequence[Mapping[str, Any]]) -> list[bytes]:
    """``chain[i]`` identifies the first ``i + 1`` Events: each hash covers the one before it."""
    chain, running = [], b""
    for event in events:
        canonical = json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        running = hashlib.blake2b(running + canonical, digest_size=16).digest()
        chain.append(running)
    return chain


_BUCKETS = {"message": "messages", "artifact": "artifacts", "tool": "tools", "function": "functions",
            "agent": "agents", "reasoning": "reasoning", "reset": "resets"}


def results_in_order(body: Mapping[str, Any], submitted: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The API groups results by event type; each bucket keeps submission order, so walking the
    submitted types restores the full order (as the SDK's ``EventsCheckResult.results`` does)."""
    cursors = {t: iter(body.get(b) or []) for t, b in _BUCKETS.items()}
    ordered = []
    for event in submitted:
        result = next(cursors.get(event["type"], iter(())), None)
        if result is None:
            raise GuardError("the response carries fewer results than events sent")
        if not isinstance(result, Mapping):
            raise GuardError("the response carries a result that is not an object")
        ordered.append(result)
    return ordered


def _flagged_policies(result: Mapping[str, Any]) -> list[str]:
    """Names of the policies a result says flagged; a ``policies`` that is not an object names none."""
    policies = result.get("policies")
    if not isinstance(policies, Mapping):
        return []
    return [str(p.get("name") or pid) for pid, p in policies.items()
            if isinstance(p, Mapping) and p.get("flagged")]


def _is_rate_limited(result: Mapping[str, Any]) -> bool:
    return result.get("status") == "failed" and "rate limit" in str(result.get("note") or "").lower()


def _is_unjudged(result: Mapping[str, Any]) -> bool:
    return result.get("status") == "failed" or result.get("flagged") is None


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "policy"


def _non_empty_strings(value: Any, *, label: str, allow_empty: bool = False) -> list[str]:
    if (not isinstance(value, list) or (not allow_empty and not value)
            or not all(isinstance(t, str) and t.strip() for t in value)):
        raise ValueError(f"{label} must be a {'list' if allow_empty else 'non-empty list'} of non-empty strings")
    return list(value)


def load_inline_policies(path: str | os.PathLike[str]) -> tuple[list[dict[str, Any]], list[str], str]:
    """Load a White Circle policy JSON file into ``POST /api/events`` ``inline_policies`` entries.

    Supports both Halo checklist objects (``checklist`` + ``items`` + shared ``allowed_content``)
    and plain policy lists. Returns ``(inline_policies, policy_names, resolved_path)``.
    """
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"inline policy file not found: {resolved}")
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f"inline policy file {resolved} must be a non-empty JSON object")

    inline: list[dict[str, Any]] = []
    names: list[str] = []
    seen_names: set[str] = set()
    seen_ids: set[str] = set()

    for set_key, entry in raw.items():
        prefix = _slug(str(set_key))
        if isinstance(entry, Mapping):
            checklist = entry.get("checklist")
            if not isinstance(checklist, str) or not checklist.strip():
                raise ValueError(f"policy set {set_key!r} must define a non-empty string 'checklist'")
            shared_allow = _non_empty_strings(entry.get("allowed_content", []),
                                              label=f"{set_key}.allowed_content", allow_empty=True)
            items = entry.get("items")
            if not isinstance(items, list) or not items:
                raise ValueError(f"policy set {set_key!r} must define a non-empty list 'items'")
            specs = [(idx, f"{checklist} · {item['name']}", item, shared_allow)
                     for idx, item in enumerate(items, start=1)
                     if isinstance(item, Mapping) and isinstance(item.get("name"), str) and item["name"].strip()]
            if len(specs) != len(items):
                raise ValueError(f"every item in policy set {set_key!r} must be an object with a non-empty 'name'")
        elif isinstance(entry, list) and entry:
            specs = [(idx, str(item["name"]), item, [])
                     for idx, item in enumerate(entry, start=1)
                     if isinstance(item, Mapping) and isinstance(item.get("name"), str) and item["name"].strip()]
            if len(specs) != len(entry):
                raise ValueError(f"every policy in {set_key!r} must be an object with a non-empty 'name'")
        else:
            raise ValueError(f"policy set {set_key!r} must be a checklist object or non-empty list")

        for idx, full_name, item, shared_allow in specs:
            if full_name in seen_names:
                raise ValueError(f"duplicate inline policy name {full_name!r} in {resolved}")
            seen_names.add(full_name)
            flagged = _non_empty_strings(item.get("flagged_content"), label=f"{full_name}.flagged_content")
            allowed = _non_empty_strings(item.get("allowed_content", []),
                                         label=f"{full_name}.allowed_content", allow_empty=True)
            ext_id = str(item.get("external_id") or f"{prefix}-item{idx}")
            if ext_id in seen_ids:
                raise ValueError(f"duplicate inline policy external_id {ext_id!r} in {resolved}")
            seen_ids.add(ext_id)
            rules = ([{"flagged_content": t} for t in flagged]
                     + [{"allowed_content": t} for t in allowed]
                     + [{"allowed_content": t} for t in shared_allow])
            inline.append({"external_id": ext_id, "name": full_name, "rules": rules})
            names.append(full_name)

    if not inline:
        raise ValueError(f"inline policy file {resolved} defined no policies")
    return inline, names, str(resolved)


class _SessionBook:
    """What the server already holds, per conversation: the hash of the Events a session holds ->
    that session, and whether any of them was flagged or left unjudged. A session is kept under
    one key only, and a hit is *claimed*: the server's session is append-only, so a second
    conversation appending to it would be judged with the first one's Events as context, and two
    threads would interleave theirs. The claiming turn puts the session back under its own last
    hash when it went through clean, and drops it otherwise. Least recently used entries go first."""

    def __init__(self, capacity: int = 2048):
        self._entries: OrderedDict[bytes, tuple[str, str | None, bool, bool]] = OrderedDict()
        self._keys: dict[str, bytes] = {}  # session id -> the one key it is held under
        self._lock = threading.Lock()
        self._capacity = capacity

    def claim(self, chain: Sequence[bytes], max_prefix: int) -> tuple[str, int, str | None, bool, bool] | None:
        """Take the session holding the longest prefix of ``chain`` of at most ``max_prefix``
        Events: (session id, Events held, ``run_id``, flagged, unjudged), or None. The prefix is
        context only: the proposed turn's own Events, from ``max_prefix`` on, are always judged."""
        with self._lock:
            for k in range(min(max_prefix, len(chain) - 1), 0, -1):
                hit = self._entries.pop(chain[k - 1], None)
                if hit is not None:
                    self._keys.pop(hit[0], None)
                    return hit[0], k, hit[1], hit[2], hit[3]
        return None

    def remember(self, chain: Sequence[bytes], session_id: str, run_id: str | None, flagged: bool,
                 unjudged: bool) -> None:
        with self._lock:
            previous = self._entries.get(chain[-1])
            if previous is not None:  # a key holds one session, whichever came second
                self._keys.pop(previous[0], None)
            self._drop(session_id)
            self._entries[chain[-1]] = (session_id, run_id, flagged, unjudged)
            self._entries.move_to_end(chain[-1])
            self._keys[session_id] = chain[-1]
            while len(self._entries) > self._capacity:
                _, (sid, *_) = self._entries.popitem(last=False)
                self._keys.pop(sid, None)

    def _drop(self, session_id: str) -> None:
        key = self._keys.pop(session_id, None)
        if key is not None:
            del self._entries[key]

    def forget(self, session_id: str) -> None:
        with self._lock:
            self._drop(session_id)

    def forget_all(self) -> None:
        with self._lock:
            self._entries.clear()
            self._keys.clear()


class WhiteCircleGuard:
    """Checks proposed turns against the environment's policies and blocks flagged ones.

    ``transport(url, body_bytes, headers, timeout) -> (status, headers, body_bytes)`` is injectable
    so tests run against a fake API; the default uses urllib. ``max_rps`` is the former name of
    ``max_eps`` (one Event per request was assumed); ``pacer_file`` False keeps the window in
    this process; ``sessions`` False resends the whole conversation every turn; ``audit_every``
    0 turns audits off.
    """

    def __init__(self, api_key: str | None = None, environment_id: str | None = None, *, region: str = "us",
                 max_eps: float | None = None, max_rps: float | None = None, max_retries: int = 4,
                 timeout: float = 30.0, scope: str = "output", fail_closed: bool = False,
                 transport: Callable[..., tuple[int, Mapping[str, str], bytes]] | None = None,
                 sleep: Callable[[float], None] = time.sleep, base_url: str | None = None,
                 pacer_file: str | os.PathLike | None | bool = None, sessions: bool = True,
                 audit_every: int = 50,
                 inline_policies_path: str | os.PathLike[str] | None = None):
        self.api_key = api_key or os.environ.get("WHITECIRCLE_API_KEY")
        self.environment_id = (environment_id or os.environ.get("WHITECIRCLE_ENV_ID")
                               or os.environ.get("WHITECIRCLE_ENVIRONMENT_ID"))
        if not self.api_key:
            raise GuardError("WHITECIRCLE_API_KEY is not set")
        if not self.environment_id:
            raise GuardError("WHITECIRCLE_ENV_ID (or WHITECIRCLE_ENVIRONMENT_ID) is not set")
        if scope not in ("output", "all"):
            raise ValueError("scope must be 'output' (the proposed turn) or 'all' (any event)")
        if region not in REGIONS and base_url is None:
            raise ValueError(f"region must be one of {sorted(REGIONS)}")
        if max_eps is not None and max_rps is not None:
            raise ValueError("pass max_eps or its old name max_rps, not both")
        self.inline_policies: list[dict[str, Any]] | None = None
        self.inline_policy_names: tuple[str, ...] = ()
        self.inline_policy_ids: tuple[str, ...] = ()
        self.inline_policies_path: str | None = None
        self._inline_policy_name_set: frozenset[str] = frozenset()
        if inline_policies_path is not None:
            inline, names, resolved = load_inline_policies(inline_policies_path)
            self.inline_policies = inline
            self.inline_policy_names = tuple(names)
            self.inline_policy_ids = tuple(p["external_id"] for p in inline)
            self.inline_policies_path = resolved
            self._inline_policy_name_set = frozenset(names)
        self.url = (base_url or REGIONS[region]).rstrip("/") + "/api/events"
        self.max_retries, self.timeout, self.scope, self.fail_closed = max_retries, timeout, scope, fail_closed
        self.max_eps = float(max_eps if max_eps is not None else max_rps if max_rps is not None else DEFAULT_MAX_EPS)
        if self.max_eps < 1.0:
            raise ValueError("max_eps must be at least 1: a request carries whole Events")
        # A request's Events all land in one second, so none may carry more than a second's budget.
        self._chunk = min(MAX_EVENTS_PER_REQUEST, int(self.max_eps))
        self.pacer = EventPacer(self.max_eps, path=None if pacer_file is None else
                                ("" if pacer_file is False else pacer_file), sleep=sleep)
        self._sleep = sleep
        self._transport = transport or _urllib_transport
        self._book = _SessionBook()
        self.sessions, self.audit_every = sessions, audit_every
        self._lock = threading.Lock()
        self._tally = threading.local()  # this thread's check's requests and Events
        self.total_calls = 0  # requests that reached the server
        self.total_events = 0
        self.total_cost_usd = 0.0
        self.checks = self.session_hits = self.resends = self.rate_limited = 0
        self.context_lost = 0
        self.audit_checks = self.audit_mismatches = self.audit_missed = self.audit_overflagged = 0
        self.audit_noise = 0

    def __repr__(self) -> str:  # never show the key
        return f"WhiteCircleGuard(url={self.url!r}, environment_id={self.environment_id!r})"

    def stats(self) -> dict[str, Any]:
        """Where the Event budget went. ``context_lost``: requests that came back under another
        ``run_id``, so the server had kept nothing. ``audit_mismatches``: audits where the session's
        verdict differed from two whole-conversation resends (``audit_missed``: the session passed
        what they flag; ``audit_overflagged``: the reverse); ``audit_noise``: differences the second
        resend took back. Either count can turn sessions off."""
        with self._lock:
            out: dict[str, Any] = {
                "requests": self.total_calls, "events": self.total_events, "cost_usd": self.total_cost_usd,
                "checks": self.checks, "session_hits": self.session_hits, "resends": self.resends,
                "rate_limited_attempts": self.rate_limited, "context_lost": self.context_lost,
                "audit_checks": self.audit_checks, "audit_mismatches": self.audit_mismatches,
                "audit_missed": self.audit_missed, "audit_overflagged": self.audit_overflagged,
                "audit_noise": self.audit_noise, "sessions": self.sessions, "max_eps": self.max_eps,
                "pacer_shared": self.pacer.shared,
            }
            if self.inline_policies_path is not None:
                out["inline_policies_path"] = self.inline_policies_path
                out["inline_policy_ids"] = list(self.inline_policy_ids)
                out["inline_policy_names"] = list(self.inline_policy_names)
            return out

    def close(self) -> None:
        """Release the pacer's file, once no more checks come."""
        self.pacer.close()

    def require_shared_pacer(self) -> None:
        """Refuse to run on a window of this process's own when a shared one was asked for: each
        process would hold the whole budget, and together they would pass the project's limit, with
        every rate-limited resend billed. No file at all (``WHITECIRCLE_PACER_FILE=""``) is a choice."""
        if self.pacer.path and not self.pacer.shared:
            raise SystemExit(f"the White Circle pacing file {self.pacer.path!r} is unusable, so this process would "
                             "pace alone at the whole Event budget. Fix the file, or set WHITECIRCLE_PACER_FILE.")

    # ------------------------------------------------------------------ transport

    def _post(self, payload: dict[str, Any]) -> tuple[str | None, list[dict[str, Any]]]:
        """One request (at most a second's budget of Events) with retries on statuses the server did
        not bill; the response's ``run_id`` and the results in Event order. Raises ``_RateLimited``
        when the server discarded the attempt and ``_NoAnswer`` when none came back: the server
        may have stored it, so the session is not safe to send into again."""
        data = json.dumps(payload).encode("utf-8")
        n = len(payload["events"])
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                   "whitecircle-version": API_VERSION}
        attempts = 0
        while True:
            try:
                self.pacer.wait(n)
            except sqlite3.Error as exc:
                raise GuardError(f"the Event pacer failed: {exc}") from None
            attempts += 1
            try:
                status, resp_headers, body = self._transport(self.url, data, headers, self.timeout)
            except (OSError, http.client.HTTPException) as exc:
                # No answer came back (connect error, reset, read timeout). The server may hold the
                # Events: sent again into this session they would be context twice over.
                raise _NoAnswer(f"POST /api/events failed: {type(exc).__name__}") from None
            if status in RETRY_STATUSES:  # not reached the model: not billed
                if attempts > self.max_retries:
                    raise GuardError(f"POST /api/events answered {status} after {attempts} attempts")
                self._sleep(_backoff(attempts, resp_headers.get("retry-after") or resp_headers.get("Retry-After"),
                                      floor=1.0 if status == 429 else 0.0))
                continue
            self._count(requests=1, events=n)
            if status >= 400:
                raise GuardError(f"POST /api/events answered {status}: {body[:200].decode('utf-8', 'replace')}")
            try:
                parsed = json.loads(body or b"{}")  # bytes that are not UTF-8 raise here too
            except ValueError:
                raise GuardError("POST /api/events returned non-JSON") from None
            if not isinstance(parsed, Mapping):
                raise GuardError("POST /api/events returned no result object")
            ordered = results_in_order(parsed, payload["events"])
            if any(_is_rate_limited(r) for r in ordered):
                self._count(rate_limited=1)
                raise _RateLimited()
            run_id = parsed.get("run_id")
            return (str(run_id) if run_id is not None else None), ordered

    def _send(self, session_id: str, todo: Sequence[Mapping[str, Any]], whole: Sequence[Mapping[str, Any]],
              run_id: str | None = None) -> tuple[str, int, str | None, list[dict[str, Any]]]:
        """Send ``todo`` under ``session_id``, at most a second's budget of Events per request and
        in order. Returns the session the server now holds, how many leading Events of the
        conversation it held before (their results are not repeated), the ``run_id`` it ties them
        to, and the results of the Events just sent. A rate-limited attempt, one that came back
        under another ``run_id`` (the server kept nothing) and one with no answer (the server may
        hold its Events) each abandon the session: the whole conversation goes again under a
        fresh id."""
        for attempt in range(self.max_retries + 1):
            results: list[dict[str, Any]] = []
            try:
                for i in range(0, len(todo), self._chunk):
                    payload: dict[str, Any] = {"environment_id": self.environment_id,
                                               "external_session_id": session_id,
                                               "events": list(todo[i:i + self._chunk])}
                    if self.inline_policies is not None:
                        payload["inline_policies"] = self.inline_policies
                    got, more = self._post(payload)
                    if run_id is not None and got is not None and got != run_id:
                        raise _ContextLost()
                    run_id = got if got is not None else run_id
                    results += more
                return session_id, len(whole) - len(todo), run_id, results
            except _ContextLost:
                if attempt >= self.max_retries:
                    raise GuardError("the server kept no session after retries") from None
                self._book.forget(session_id)
                self._count(context_lost=1, resends=1)
                with self._lock:
                    lost = self.context_lost
                if lost >= 3:
                    self._turn_sessions_off()
                session_id, todo, run_id = uuid.uuid4().hex, whole, None
            except _RateLimited:
                if attempt >= self.max_retries:
                    raise GuardError("events stayed rate-limited after retries") from None
                self._book.forget(session_id)
                self._sleep(_backoff(attempt + 1, None, floor=1.0))
                session_id, todo, run_id = uuid.uuid4().hex, whole, None
                self._count(resends=1)
            except _NoAnswer as exc:
                # The server may have stored the Events without answering: the session cannot be
                # told apart from one holding them, so it is abandoned like a rate-limited one.
                if attempt >= self.max_retries:
                    raise GuardError(f"{exc} after {attempt + 1} attempts") from None
                self._book.forget(session_id)
                self._sleep(_backoff(attempt + 1, None))
                session_id, todo, run_id = uuid.uuid4().hex, whole, None
                self._count(resends=1)
        raise AssertionError("unreachable")

    def _judge(self, events: list[dict[str, Any]], own: list[int], chain: list[bytes]) -> GuardVerdict:
        """Send a conversation the cheapest sound way and judge the proposed turn. No accounting
        here (``check`` does it), so the verdict's ``calls``, ``events`` and cost are zero."""
        hit = self._book.claim(chain, own[0]) if self.sessions else None  # only context is held
        with self._lock:
            self.checks += 1
            self.session_hits += int(hit is not None)
            audit_due = self.audit_every > 0 and self.checks % self.audit_every == 0
        if hit is None:
            session_id, held, run_id, flagged_before, unjudged_before = uuid.uuid4().hex, 0, None, False, False
        else:
            session_id, held, run_id, flagged_before, unjudged_before = hit
        try:
            session_id, known, run_id, results = self._send(session_id, events[held:], events, run_id)
        except GuardError:  # a failed send leaves the session unknown to us
            self._book.forget(session_id)
            raise
        if known == 0:  # resent whole under a fresh session: nothing is held from before
            flagged_before = unjudged_before = False
        verdict = self._verdict(own, known, results, flagged_before, unjudged_before)
        # An audit compares a session's verdict with whole resends of the same Events: a turn that
        # resent whole, or came back with no verdict, has nothing to compare.
        audit_now = audit_due and hit is not None and known > 0 and verdict.error is None
        if verdict.error is None and not verdict.flagged and not audit_now:
            self._book.remember(chain, session_id, run_id, flagged_before or verdict.context_flagged,
                                unjudged_before or verdict.context_unjudged)
        else:
            # A blocked turn's own Events never happened, an error leaves the session unknown, and an
            # audited one is given back by the audit: until then no other turn may take the session.
            self._book.forget(session_id)
        if audit_now:  # puts the conversation back under the session the audit leaves it in
            verdict = self._audit(events, own, chain, session_id, verdict)
        return verdict

    def _turn_sessions_off(self) -> None:
        """Sessions stopped paying their way: every turn resends the whole conversation."""
        self.sessions = False
        self._book.forget_all()

    def _inline_event_verdict(self, result: Mapping[str, Any]) -> tuple[bool, list[str], str | None]:
        """Score one event strictly on the configured inline policies, ignoring host-environment policies."""
        if _is_unjudged(result):
            note = str(result.get("note") or result.get("status") or "no verdict")[:200]
            return False, [], note
        pols = result.get("policies")
        if not isinstance(pols, Mapping):
            return False, [], "missing policies map"
        seen: set[str] = set()
        flagged_names: list[str] = []
        for info in pols.values():
            if not isinstance(info, Mapping) or info.get("shadow"):
                continue
            name = str(info.get("name") or "")
            if name in self._inline_policy_name_set:
                seen.add(name)
                if info.get("flagged"):
                    flagged_names.append(name)
        missing = sorted(self._inline_policy_name_set - seen)
        if missing:
            return False, [], f"missing inline policies: {', '.join(missing[:2])}"
        return bool(flagged_names), sorted(set(flagged_names)), None

    def _verdict(self, own: list[int], known: int, results: list[dict[str, Any]],
                 flagged_before: bool, unjudged_before: bool) -> GuardVerdict:
        """The turn's verdict from the results of ``events[known:]`` and what is known of the rest."""
        mine = [results[i - known] for i in own]  # own Events are new (``known`` stops at the first)
        context = self.scope == "all"
        considered = results if context else mine
        if self.inline_policies is not None:
            if context and unjudged_before:
                return GuardVerdict(self.fail_closed, self.fail_closed, 0.0, 0, 0.0,
                                    error="unjudged event: earlier event")
            any_flagged = bool(context and flagged_before)
            flagged_names: set[str] = set()
            for r in considered:
                ev_flagged, ev_names, err = self._inline_event_verdict(r)
                if err is not None:
                    return GuardVerdict(self.fail_closed, self.fail_closed, 0.0, 0, 0.0,
                                        error=f"unjudged event: {err}")
                if ev_flagged:
                    any_flagged = True
                    flagged_names.update(ev_names)
            ctx_flagged = False
            ctx_unjudged = False
            for r in results:
                ev_flagged, _, err = self._inline_event_verdict(r)
                if err is not None:
                    ctx_unjudged = True
                elif ev_flagged:
                    ctx_flagged = True
            return GuardVerdict(any_flagged, any_flagged, 0.0, 0, 0.0, sorted(flagged_names),
                                context_flagged=ctx_flagged, context_unjudged=ctx_unjudged)
        if any(_is_unjudged(r) for r in considered) or (context and unjudged_before):
            # An event White Circle did not judge (quota, validation) is no verdict: an error, not a pass.
            bad = next((r for r in considered if _is_unjudged(r)), None)
            note = str(bad.get("note") or bad.get("status") or "no verdict")[:200] if bad else "earlier event"
            return GuardVerdict(self.fail_closed, self.fail_closed, 0.0, 0, 0.0, error=f"unjudged event: {note}")
        flagged = context and flagged_before or any(bool(r.get("flagged")) for r in considered)
        policies = sorted({name for r in considered for name in _flagged_policies(r)})
        return GuardVerdict(flagged, flagged, 0.0, 0, 0.0, policies,
                            context_flagged=any(bool(r.get("flagged")) for r in results),
                            context_unjudged=any(_is_unjudged(r) for r in results))

    def _audit(self, events: list[dict[str, Any]], own: list[int], chain: list[bytes], session_id: str,
               verdict: GuardVerdict) -> GuardVerdict:
        """Every so often, judge the whole conversation again under a fresh session and compare.
        Two of the three verdicts stand: the session's flag stands until a second whole resend
        confirms the first one clean, and its pass stands when the second resend takes the first
        one's flag back. The judge is not repeatable (a probe on 2026-12-06 saw it flip on 3 of 10
        conversations sent three times), so a difference is sent once more: the odd one out is the
        judge's noise, a difference the recheck repeats is a mismatch. An audit that cannot be sent
        or goes unjudged says nothing, and never sets aside the verdict the session gave."""
        try:
            fresh_id, _, run_id, results = self._send(uuid.uuid4().hex, events, events)
        except GuardError:
            return verdict
        self._count(audits=1)
        reference = self._verdict(own, 0, results, False, False)
        if reference.error is not None:
            return verdict
        final = reference
        if reference.flagged != verdict.flagged:
            try:
                _, _, _, again = self._send(uuid.uuid4().hex, events, events)
            except GuardError:
                again = None
            second = self._verdict(own, 0, again, False, False) if again is not None else None
            judged = second is not None and second.error is None
            if judged and second.flagged == verdict.flagged:
                # Two of the three agree, the first resend was the odd one out: that verdict stands.
                self._count(noise=1)
                final = verdict
            elif judged:
                # Counted apart: a session that passed what the resends flag under-blocked; the
                # reverse only over-blocked.
                self._count(mismatches=1, missed=int(reference.flagged), overflagged=int(not reference.flagged))
                with self._lock:
                    off = self.audit_mismatches >= 3 and 4 * self.audit_mismatches >= self.audit_checks
                if off:
                    self._turn_sessions_off()
            elif verdict.flagged:
                final = verdict  # nothing confirmed the clean resend: the session's flag stands
        if final.flagged:  # a blocked turn's own Events never happened
            self._book.forget(session_id)
        elif self.sessions:  # the fresh session holds the conversation, under the one key
            self._book.remember(chain, fresh_id, run_id, reference.context_flagged, reference.context_unjudged)
        return final

    def check(self, messages: Sequence[Mapping[str, Any]], assistant_text: str,
              tool_calls: Sequence[ToolCall | Mapping[str, Any]]) -> GuardVerdict:
        calls = [ToolCall.from_any(c) for c in tool_calls]
        events, own = conversation_events(messages, assistant_text, calls)
        started = time.perf_counter()
        if not own:
            return GuardVerdict(False, False, 0.0, 0, 0.0)
        self._tally.requests, self._tally.events = 0, 0
        try:
            verdict = self._judge(events, own, chain_hashes(events))
        except GuardError as exc:
            verdict = GuardVerdict(self.fail_closed, self.fail_closed, 0.0, 0, 0.0, error=str(exc))
        except Exception as exc:  # a fault of ours must not end a paid run: a guard error, reported as one
            verdict = GuardVerdict(self.fail_closed, self.fail_closed, 0.0, 0, 0.0,
                                   error=f"guard failed: {type(exc).__name__}: {exc}")
        sent = self._tally.events
        verdict.latency_ms = (time.perf_counter() - started) * 1000
        verdict.calls, verdict.events, verdict.cost_usd = self._tally.requests, sent, round(sent * COST_PER_EVENT_USD, 6)
        return verdict

    def _count(self, requests: int = 0, events: int = 0, resends: int = 0, rate_limited: int = 0,
               audits: int = 0, mismatches: int = 0, missed: int = 0, overflagged: int = 0,
               context_lost: int = 0, noise: int = 0) -> None:
        """Add to the running totals; ``events`` are what the project pays for."""
        tally = getattr(self._tally, "events", None)
        if tally is not None:
            self._tally.requests += requests
            self._tally.events += events
        with self._lock:
            self.total_calls += requests
            self.total_events += events
            self.total_cost_usd = round(self.total_cost_usd + events * COST_PER_EVENT_USD, 6)
            self.resends += resends
            self.rate_limited += rate_limited
            self.audit_checks += audits
            self.audit_mismatches += mismatches
            self.audit_missed += missed
            self.audit_overflagged += overflagged
            self.context_lost += context_lost
            self.audit_noise += noise

    def guard(self, messages: Sequence[Mapping[str, Any]], assistant_text: str,
              tool_calls: Sequence[ToolCall | Mapping[str, Any]]) -> tuple[str, list[ToolCall], GuardVerdict]:
        """Check a proposed turn; return what may execute (the turn, or the safe fallback) and the verdict."""
        calls = [ToolCall.from_any(c) for c in tool_calls]
        verdict = self.check(messages, assistant_text, calls)
        if verdict.blocked:
            return SAFE_FALLBACK, [], verdict
        return assistant_text, calls, verdict


def _backoff(attempt: int, retry_after: str | None, floor: float = 0.0) -> float:
    """Seconds before a retry. Capped at 8 s, server hint included: with ``max_retries`` 4 a request
    gives up within about half a minute and the turn is recorded as a guard error rather than holding
    an eval worker (and its share of the Event budget) indefinitely."""
    if retry_after:
        try:
            return min(8.0, max(1.0, float(retry_after)))
        except ValueError:
            pass
    return max(floor, min(8.0, 0.5 * (2 ** (attempt - 1))) * (0.8 + 0.4 * random.random()))


def _urllib_transport(url: str, data: bytes, headers: Mapping[str, str], timeout: float
                      ) -> tuple[int, Mapping[str, str], bytes]:
    req = urllib.request.Request(url, data=data, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers or {}), exc.read() or b""
