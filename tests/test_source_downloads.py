"""Hash-checked downloads, with a local stand-in for the network."""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import urllib.request

import pytest

from dspopulations_us_birth_certificates.ingest import sources
from dspopulations_us_birth_certificates.ingest.sources import download
from dspopulations_us_birth_certificates.surveillance.sources import Source, fetch

URL = "https://example.test/file"


class Response(io.BytesIO):
    """An HTTP response that can end early, as a dropped connection does."""

    def __init__(self, body, *, length=None, dropped=False, url=URL):
        super().__init__(body)
        self.url = url
        self.headers = {} if length is None else {"Content-Length": str(length)}
        self.dropped = dropped

    def read(self, size: int | None = -1, /) -> bytes:
        block = super().read(size)
        if not block and self.dropped:
            raise http.client.IncompleteRead(b"")
        return block


@pytest.fixture
def serve(monkeypatch):
    """Answer each request with the next response, and count the requests."""
    monkeypatch.setattr(sources.time, "sleep", lambda _: None)

    def start(*responses):
        requests = []

        def urlopen(request, **_):
            requests.append(request)
            response = responses[len(requests) - 1]
            if isinstance(response, Exception):
                raise response
            return response

        monkeypatch.setattr(urllib.request, "urlopen", urlopen)
        return requests

    return start


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


@pytest.mark.parametrize(
    "first",
    [
        # A chunked body has no length. Its early end is not an OSError.
        lambda: Response(b"whole", dropped=True),
        lambda: Response(b"who", length=5),
        lambda: ConnectionResetError("reset"),
        lambda: http.client.BadStatusLine("garbled"),
    ],
    ids=["dropped chunked body", "short body", "reset", "bad status line"],
)
def test_interrupted_transfer_is_retried(serve, tmp_path, first):
    requests = serve(first(), Response(b"whole", length=5))
    target = tmp_path / "file"
    report = download(URL, target, _digest(b"whole"))
    assert len(requests) == 2
    assert target.read_bytes() == b"whole"
    assert (report["bytes"], report["cached"]) == (5, False)
    assert json.loads((tmp_path / "file.json").read_text()) == report


def test_repeated_interruption_is_reported_and_leaves_nothing(serve, tmp_path):
    requests = serve(*(Response(b"who", dropped=True) for _ in range(3)))
    with pytest.raises(http.client.IncompleteRead):
        download(URL, tmp_path / "file", _digest(b"whole"))
    assert len(requests) == 3
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("response", "options", "message"),
    [
        (lambda: Response(b"other"), {}, "reviewed source hash"),
        (lambda: Response(b"whole"), {"max_bytes": 4}, "larger than the 4 byte limit"),
        (lambda: Response(b"whole", url="http://example.test/"), {}, "away from HTTPS"),
    ],
    ids=["wrong content", "too large", "insecure redirect"],
)
def test_refused_source_is_not_stored_or_retried(
    serve, tmp_path, response, options, message
):
    requests = serve(response())
    with pytest.raises(ValueError, match=message):
        download(URL, tmp_path / "file", _digest(b"whole"), **options)
    assert len(requests) == 1
    assert list(tmp_path.iterdir()) == []


def test_limit_allows_a_source_of_exactly_that_size(serve, tmp_path):
    serve(Response(b"whole"))
    download(URL, tmp_path / "file", _digest(b"whole"), max_bytes=5)
    assert (tmp_path / "file").read_bytes() == b"whole"


def test_normalised_page_matches_its_reviewed_hash(serve, tmp_path):
    page = b"<html>table</html>"
    script = b"<script>x='/cdn-cgi/challenge-platform/token'</script>"
    received = page.replace(b"</html>", script + b"</html>")
    source = Source(
        source_id="page",
        family="family",
        title="",
        publisher="",
        published="",
        url=URL,
        filename="page.html",
        sha256=_digest(page),
        bytes=len(page),
        checked_on="",
        description="",
        normalise="strip_cdn_script",
    )
    # The stated length is that of the page as sent, before normalising.
    requests = serve(Response(received, length=len(received)))
    stored = fetch(source, tmp_path)
    assert stored == tmp_path / "family/page.html"
    assert stored.read_bytes() == page
    report = json.loads(stored.with_name("page.html.json").read_text())
    assert (report["bytes"], report["normalise"]) == (len(page), "strip_cdn_script")
    # A second call uses the stored copy.
    assert fetch(source, tmp_path) == stored
    assert len(requests) == 1
