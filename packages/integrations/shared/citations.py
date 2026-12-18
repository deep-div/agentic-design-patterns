import contextvars
import itertools
import re

from packages.core.logger import logger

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


def register_citation(record: dict, url_key: str = "url") -> str | None:
    """Record a result's full record and return a cite id for the LLM to
    reference, or None if there's no url to cite or no active request
    context."""
    if not record.get(url_key):
        return None
    try:
        store = _store.get()
        counter = _counter.get()
    except LookupError:
        return None
    cite_id = f"c{next(counter)}"
    store[cite_id] = record
    # logger.debug("citation registered: %s -> %s", cite_id, record.get(url_key))
    return cite_id


def get_citation_record(cite_id: str) -> dict | None:
    """Return the full stored record (all original fields) for a cite id."""
    try:
        return _store.get().get(cite_id)
    except LookupError:
        return None


def get_citation_url(cite_id: str) -> str | None:
    record = get_citation_record(cite_id)
    return record.get("url") if record else None


def attach_citations(records: list[dict], url_key: str = "url") -> list[dict]:
    """Return records with a cite_id added wherever they carry a url."""
    out = []
    for record in records:
        cite_id = register_citation(record, url_key)
        out.append({**record, "cite_id": cite_id} if cite_id else record)
    return out


_MAX_PENDING_MARKER = 40  # longer than any real "[[cite:<id>]]" marker
_PARTIAL_MARKER_RE = re.compile(r"\[\[?(c(i(t(e(:[a-zA-Z0-9_\-]*)?)?)?)?)?$")


class CitationStreamBuffer:
    """Buffers streamed text so a [[cite:<id>]] marker split across chunks is
    never leaked to the client mid-pattern, and substitutes each completed
    marker with a real markdown link as soon as it closes — the client only
    ever sees plain text, already resolved, never a raw marker."""

    def __init__(self) -> None:
        self._buf = ""
        self._cite_index: dict[str, int] = {}
        self._next_index = 1

    def _resolve(self, cite_id: str) -> str:
        url = get_citation_url(cite_id)
        if not url:
            # logger.debug("citation marker [[cite:%s]] has no registered mapping — dropping", cite_id)
            return ""
        index = self._cite_index.setdefault(cite_id, self._next_index)
        if index == self._next_index:
            self._next_index += 1
        return f" [[{index}]]({url})"

    def feed(self, chunk: str) -> str:
        """Feed a new chunk, return the text that's now safe to emit —
        already stripped of markers, with resolved citations inlined as
        markdown links."""
        self._buf += chunk
        out = ""

        while True:
            match = CITATION_MARKER_RE.search(self._buf)
            if not match:
                break
            out += self._buf[:match.start()]
            out += self._resolve(match.group(1))
            self._buf = self._buf[match.end():]

        safe_len = self._safe_flush_length()
        if safe_len:
            out += self._buf[:safe_len]
            self._buf = self._buf[safe_len:]
        return out

    def _safe_flush_length(self) -> int:
        buf = self._buf
        idx = buf.rfind("[")
        if idx == -1:
            return len(buf)
        # A chunk can deliver both opening brackets together (e.g. ". [[");
        # rfind only finds the last one, so walk back over the full run of
        # consecutive "[" to hold back the whole potential marker prefix.
        while idx > 0 and buf[idx - 1] == "[":
            idx -= 1
        tail = buf[idx:]
        if len(tail) <= _MAX_PENDING_MARKER and _PARTIAL_MARKER_RE.match(tail):
            return idx
        return len(buf)

    def flush(self) -> str:
        """Call at end of stream to resolve any trailing marker and return
        whatever text is left in the buffer."""
        out = ""
        while True:
            match = CITATION_MARKER_RE.search(self._buf)
            if not match:
                break
            out += self._buf[:match.start()]
            out += self._resolve(match.group(1))
            self._buf = self._buf[match.end():]
        out += self._buf
        self._buf = ""
        return out
