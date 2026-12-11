import contextvars
import itertools
import re

CITATION_MARKER_RE = re.compile(r"\[\[cite:([a-zA-Z0-9_\-]+)\]\]")

CITATION_INSTRUCTION = (
    "Some tool results include a cite_id field alongside a result that has "
    "a real source url. When you state a fact that came from such a result, "
    "append the exact token [[cite:<cite_id>]] right after that claim, using "
    "the result's own cite_id. Only use cite ids that actually appeared in "
    "tool results you received — never invent one. Results without a "
    "cite_id have no url to cite; don't fabricate a marker for them."
)

CITATION_FIELD_INSTRUCTION = (
    "Some tool results include a cite_id field alongside a result that has "
    "a real source url. Write answer as plain prose with no inline "
    "markers. Instead, list every cite_id that backs a claim in answer in "
    "the cite_ids field, in the order those claims appear. Only include "
    "cite ids that actually appeared in tool results you received — never "
    "invent one. Results without a cite_id have no url to cite; don't "
    "include one for them."
)

_store: contextvars.ContextVar[dict] = contextvars.ContextVar("citation_store")
_counter: contextvars.ContextVar[itertools.count] = contextvars.ContextVar("citation_counter")


def reset_citations() -> None:
    """Start a fresh citation namespace for one top-level request."""
    _store.set({})
    _counter.set(itertools.count(1))


def register_citation(url: str | None) -> str | None:
    """Record a result's url and return a cite id for the LLM to reference,
    or None if there's no url to cite or no active request context."""
    if not url:
        return None
    try:
        store = _store.get()
        counter = _counter.get()
    except LookupError:
        return None
    cite_id = f"c{next(counter)}"
    store[cite_id] = url
    return cite_id


def get_citation_url(cite_id: str) -> str | None:
    try:
        return _store.get().get(cite_id)
    except LookupError:
        return None


def attach_citations(records: list[dict], url_key: str = "url") -> list[dict]:
    """Return records with a cite_id added wherever they carry a url."""
    out = []
    for record in records:
        cite_id = register_citation(record.get(url_key))
        out.append({**record, "cite_id": cite_id} if cite_id else record)
    return out


_MAX_PENDING_MARKER = 40  # longer than any real "[[cite:<id>]]" marker
_PARTIAL_MARKER_RE = re.compile(r"\[\[?(c(i(t(e(:[a-zA-Z0-9_\-]*)?)?)?)?)?$")


class CitationStreamBuffer:
    """Buffers streamed text so a [[cite:<id>]] marker split across chunks is
    never leaked to the client mid-pattern, and resolves completed markers to
    their real url as soon as they close."""

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, chunk: str) -> list[tuple[str, object]]:
        """Feed a new chunk, return a list of ('text', str) / ('citation',
        {'id', 'url'}) events that are now safe to emit."""
        self._buf += chunk
        events: list[tuple[str, object]] = []

        while True:
            match = CITATION_MARKER_RE.search(self._buf)
            if not match:
                break
            if match.start() > 0:
                events.append(("text", self._buf[:match.start()]))
            cite_id = match.group(1)
            events.append(("citation", {"id": cite_id, "url": get_citation_url(cite_id)}))
            self._buf = self._buf[match.end():]

        safe_len = self._safe_flush_length()
        if safe_len:
            events.append(("text", self._buf[:safe_len]))
            self._buf = self._buf[safe_len:]
        return events

    def _safe_flush_length(self) -> int:
        buf = self._buf
        idx = buf.rfind("[")
        if idx == -1:
            return len(buf)
        tail = buf[idx:]
        if len(tail) <= _MAX_PENDING_MARKER and _PARTIAL_MARKER_RE.match(tail):
            return idx
        return len(buf)

    def flush(self) -> list[tuple[str, object]]:
        """Call at end of stream to emit whatever's left in the buffer."""
        if not self._buf:
            return []
        events = [("text", self._buf)]
        self._buf = ""
        return events
