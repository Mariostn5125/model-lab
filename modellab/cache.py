"""Private on-disk cache and bounded HTTP for discovery metadata."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from email.utils import parsedate_to_datetime
from hashlib import sha256
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
from time import sleep, time
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import ProxyHandler, Request, build_opener

from modellab import privacy
from modellab.engines.openai import _NoRedirect, _ReadableResponse
from modellab.runner import _atomic_json

MAX_RESPONSE_BYTES = 2 * 1024**2
MAX_RECORD_BYTES = 8 * 1024**2
CACHING_SCHEMA = 1
_REDIRECTS = {301, 302, 303, 307, 308}
_PAGING_KEYS = {"cursor", "limit", "offset", "page", "per_page"}


class _Response(_ReadableResponse):
    def getcode(self) -> int: ...


class ScoutError(ValueError):
    """A fixed scout diagnostic that cannot contain request or response data."""


def default_cache_dir() -> Path:
    xdg = Path(os.environ.get("XDG_CACHE_HOME", ""))
    return (xdg if xdg.is_absolute() else Path.home() / ".cache") / "modellab"


def http_url(value: str) -> str:
    try:
        parts = urlsplit(value)
        parts.port
        if (len(value) > 16384 or any(not 33 <= ord(char) <= 126 for char in value) or "\\" in value
                or parts.scheme not in ("http", "https") or not parts.hostname
                or parts.username is not None or parts.password is not None or parts.fragment):
            raise ValueError
        return value
    except (ValueError, TypeError):
        raise ScoutError("invalid_endpoint") from None


def api_base(value: str) -> str:
    url = http_url(value)
    if "?" in url:
        raise ScoutError("invalid_endpoint")
    return url.rstrip("/")


def origin(url: str) -> tuple[str, str, int]:
    parts = urlsplit(url)
    return parts.scheme, parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)


def _next_page(url: str, link: str | None) -> str | None:
    if not link:
        return None
    if len(link) > 16384:
        raise ScoutError("invalid_pagination")
    for match in re.finditer(r'<([^<>]+)>\s*;\s*rel\s*=\s*(?:"([^"]+)"|([^;,\s]+))', link):
        if "next" not in (match[2] or match[3]).split():
            continue
        target = http_url(urljoin(url, match[1]))
        start, end = urlsplit(url), urlsplit(target)
        if origin(target) != origin(url) or end.path != start.path:
            raise ScoutError("invalid_pagination")
        try:
            previous = dict(parse_qsl(start.query, max_num_fields=32))
            following = parse_qsl(end.query, max_num_fields=32)
        except ValueError:
            raise ScoutError("invalid_pagination") from None
        if not any(key in _PAGING_KEYS for key, _ in following):
            raise ScoutError("invalid_pagination")
        for key, value in following:
            if key in _PAGING_KEYS:
                previous[key] = value
            elif previous.get(key) != value:
                raise ScoutError("invalid_pagination")
        return urlunsplit(start._replace(query=urlencode(sorted(previous.items()))))
    return None


def _header(value: str | None) -> str | None:
    return value if value and len(value) <= 512 and all(32 <= ord(char) <= 126 for char in value) else None


@dataclass(frozen=True)
class CacheRecord:
    request_key: str
    fetched_at: int
    ttl: int
    etag: str | None
    last_modified: str | None
    source_revision: str | None
    next_page: str | None
    value: object

    def to_dict(self) -> dict[str, object]:
        return {"schema_version": CACHING_SCHEMA, "request_key": self.request_key, "fetched_at": self.fetched_at,
                "ttl": self.ttl, "etag": self.etag, "last_modified": self.last_modified,
                "source_revision": self.source_revision, "next_page": self.next_page, "value": self.value}


@dataclass(frozen=True)
class CachedValue:
    value: object
    next_page: str | None
    age_seconds: int
    stale: bool


class MetadataCache:
    def __init__(self, path: Path | None = None, *, ttl: int = 3600, offline: bool = False,
                 timeout: float = 15, secrets: tuple[str, ...] = (),
                 clock: Callable[[], float] = time, wait: Callable[[float], None] = sleep) -> None:
        if type(ttl) is not int or ttl < 0 or not 0 < timeout <= 120:
            raise ScoutError("invalid_cache_settings")
        if any(not secret.isascii() or not all(33 <= ord(char) <= 126 for char in secret) for secret in secrets):
            raise ScoutError("invalid_api_credential")
        try:
            self.path = privacy.scratch_path(path if path is not None else default_cache_dir())
        except (OSError, ValueError):
            raise ScoutError("cache_directory_must_be_outside_checkout") from None
        self.ttl, self.offline, self.timeout = ttl, offline, timeout
        self._clock, self._wait = clock, wait
        self._secrets = tuple(secret for secret in secrets if secret)
        self._opener = None

    def reject_credentials(self, text: str) -> None:
        if self._secrets:
            decoded = unquote(text)
            if any(secret in text or secret in decoded for secret in self._secrets):
                raise ScoutError("credential_in_response")

    def _load(self, key: str) -> CacheRecord | None:
        try:
            with privacy.open_case(self.path / (key + ".json")) as handle:
                raw = handle.read(MAX_RECORD_BYTES + 1)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            raise ScoutError("cache_read_failed") from None
        try:
            if len(raw) > MAX_RECORD_BYTES:
                return None
            value = json.loads(raw)
            if value.pop("schema_version") != CACHING_SCHEMA:
                return None
            result = CacheRecord(**value)
            if (result.request_key != key or type(result.fetched_at) is not int or result.fetched_at < 0
                    or type(result.ttl) is not int or result.ttl < 0
                    or any(item is not None and (not isinstance(item, str) or _header(item) != item)
                           for item in (result.etag, result.last_modified, result.source_revision))
                    or (result.next_page is not None and not isinstance(result.next_page, str))):
                return None
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            return None
        try:
            self.reject_credentials(json.dumps(value, ensure_ascii=False, allow_nan=False))
        except (ValueError, RecursionError) as error:
            if isinstance(error, ScoutError):
                raise
            return None
        return result

    def _store(self, record: CacheRecord) -> None:
        data = record.to_dict()
        try:
            encoded = json.dumps(data, ensure_ascii=True, indent=2, allow_nan=False)
        except (ValueError, RecursionError):
            raise ScoutError("invalid_metadata_response") from None
        if len(encoded) + 1 > MAX_RECORD_BYTES:
            raise ScoutError("response_too_large")
        self.reject_credentials(json.dumps(data, ensure_ascii=False, allow_nan=False))
        try:
            with privacy.open_directory(self.path, create=True):
                pass
            _atomic_json(self.path / (record.request_key + ".json"), data)
        except OSError:
            raise ScoutError("cache_write_failed") from None

    @staticmethod
    def _key(kind: str, url: str) -> str:
        # The request URL and representation form the identity. Authentication
        # and validation headers never participate.
        return sha256((kind + "\n" + url).encode("ascii")).hexdigest()

    def _lookup(self, kind: str, url: str) -> tuple[str, CacheRecord | None, CachedValue | None]:
        http_url(url)
        self.reject_credentials(url)
        key = self._key(kind, url)
        record = self._load(key)
        if record:
            if record.next_page:
                checked = _next_page(url, f'<{record.next_page}>; rel="next"')
                if checked != record.next_page:
                    raise ScoutError("invalid_pagination")
            age = max(0, int(self._clock()) - record.fetched_at)
            stale = age >= min(self.ttl, record.ttl)
            if self.offline or not stale:
                return key, record, CachedValue(record.value, record.next_page, age, stale)
        if self.offline:
            raise ScoutError("offline_cache_miss")
        return key, record, None

    def _delay(self, reply: _Response, attempt: int) -> float:
        raw = reply.headers.get("Retry-After")
        if raw:
            try:
                delay = int(raw) if raw.isascii() and raw.isdecimal() and len(raw) <= 10 else (
                    parsedate_to_datetime(raw).timestamp() - self._clock())
                return max(0, delay)
            except (ValueError, OverflowError, TypeError, OSError):
                pass
        if reply.headers.get("X-RateLimit-Remaining") == "0":
            reset = reply.headers.get("X-RateLimit-Reset", "")
            if reset.isascii() and reset.isdecimal() and len(reset) <= 12:
                return max(0, int(reset) - self._clock())
        return float(2**attempt)

    @contextmanager
    def open(self, url: str, *, token: str = "", headers: dict[str, str] | None = None,
             allow_redirect: Callable[[str], bool] | None = None) -> Iterator[_Response]:
        if self.offline:
            raise ScoutError("offline_cache_miss")
        if self._opener is None:
            self._opener = build_opener(ProxyHandler({}), _NoRedirect())
        current = http_url(url)
        remaining_retries = 2
        remaining_redirects = 0 if allow_redirect is None else 3
        while True:
            self.reject_credentials(current)
            request_headers = {"Accept-Encoding": "identity", "User-Agent": "modellab", **(headers or {})}
            if token and origin(current) == origin(url):
                request_headers["Authorization"] = "Bearer " + token
            try:
                try:
                    reply = self._opener.open(Request(current, headers=request_headers), timeout=self.timeout)
                except HTTPError as error:
                    reply = error
                with reply:
                    status = reply.getcode()
                    if status in _REDIRECTS:
                        location = reply.headers.get("Location")
                        target = http_url(urljoin(current, location)) if location else None
                        if not (remaining_redirects and target and allow_redirect and allow_redirect(target)):
                            raise ScoutError("redirect_refused")
                        remaining_redirects -= 1
                        current = target
                        continue
                    limited = status == 429 or (status == 403 and (
                        reply.headers.get("Retry-After") or reply.headers.get("X-RateLimit-Remaining") == "0"))
                    if limited or status in (502, 503, 504):
                        delay = self._delay(reply, 2 - remaining_retries)
                        if not remaining_retries or delay > 30:
                            raise ScoutError("rate_limited" if limited else "service_unavailable")
                        remaining_retries -= 1
                    else:
                        yield reply
                        return
                self._wait(delay)
            except (HTTPException, URLError, OSError, UnicodeError):
                raise ScoutError("http_transport_failed") from None

    def json(self, url: str, *, token: str, kind: str, project: Callable[[object], object]) -> CachedValue:
        key, record, hit = self._lookup(kind, url)
        if hit is not None:
            return hit
        headers = {"Accept": "application/json"}
        if record and record.etag:
            headers["If-None-Match"] = record.etag
        if record and record.last_modified:
            headers["If-Modified-Since"] = record.last_modified
        with self.open(url, token=token, headers=headers) as reply:
            now = int(self._clock())
            etag = _header(reply.headers.get("ETag"))
            modified = _header(reply.headers.get("Last-Modified"))
            if reply.getcode() == 304 and record:
                updated = replace(record, fetched_at=now, ttl=self.ttl, etag=etag or record.etag,
                                  last_modified=modified or record.last_modified,
                                  source_revision=_header(reply.headers.get("X-Repo-Commit")) or record.source_revision)
            elif reply.getcode() == 200:
                if reply.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise ScoutError("unexpected_content_encoding")
                content_length = reply.headers.get("Content-Length", "")
                if content_length and (not content_length.isascii() or not content_length.isdecimal()
                                       or len(content_length) > 10 or int(content_length) > MAX_RESPONSE_BYTES):
                    raise ScoutError("response_too_large")
                raw = reply.read(MAX_RESPONSE_BYTES + 1)
                if len(raw) > MAX_RESPONSE_BYTES:
                    raise ScoutError("response_too_large")
                try:
                    value = project(json.loads(raw))
                except (ValueError, UnicodeError, RecursionError) as error:
                    if isinstance(error, ScoutError):
                        raise
                    raise ScoutError("invalid_metadata_response") from None
                updated = CacheRecord(key, now, self.ttl, etag, modified,
                                      _header(reply.headers.get("X-Repo-Commit")),
                                      _next_page(url, reply.headers.get("Link")), value)
            else:
                raise ScoutError("api_request_failed")
        self._store(updated)
        return CachedValue(updated.value, updated.next_page, 0, False)

    def metadata(self, url: str, *, kind: str, fetch: Callable[[], object],
                 source_revision: str | None = None) -> CachedValue:
        """Cache an already-validated metadata summary; raw artifact bytes stay transient."""
        key, _, hit = self._lookup(kind, url)
        if hit is not None:
            return hit
        value = fetch()
        self._store(CacheRecord(key, int(self._clock()), self.ttl, None, None, _header(source_revision), None, value))
        return CachedValue(value, None, 0, False)
