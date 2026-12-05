"""Offline scout acceptance coverage using recorded synthetic API replies."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from email.message import Message
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from modellab import privacy
from modellab.cache import MAX_RESPONSE_BYTES, MetadataCache, ScoutError, default_cache_dir
from modellab.cli import main
from modellab.config import load_profile
from modellab.scout import HEADER_BYTES, HF_BASE, scout
from tests.test_metadata_gguf import DirectoryOnlyStream, dense_file, gguf

ROOT = Path(__file__).resolve().parents[1]
HF = "http://example.com/hf"
GH = "http://example.com/gh"
PROFILE = ROOT / "profiles" / "rtx4080super-16g.toml"
REPO = "synthetic-org/synthetic-engine"
HF_TOKEN = "synthetic-hf-credential-canary"
GH_TOKEN = "synthetic-github-credential-canary"
FIXTURES = json.loads((ROOT / "tests" / "fixtures" / "scout_api.json").read_text())


class Response(BytesIO):
    def __init__(self, value: object, status: int = 200, headers: dict[str, str] | None = None) -> None:
        super().__init__(json.dumps(value).encode())
        self.code = status
        self.headers = Message()
        for key, entry in (headers or {}).items():
            self.headers[key] = entry

    def getcode(self) -> int:
        return self.code


class FakeHttp:
    def __init__(self) -> None:
        self.calls = []
        self.rate_once = False
        self.rate_always = False
        self.cross_origin = False
        self.reflected_token = False
        self.revalidate = False
        self.header_status = 206
        self.fixtures = {}
        self.header_streams = []
        self.fail_release = False

    def open(self, request, timeout):
        parts = urlsplit(request.full_url)
        query = parse_qs(parts.query)
        self.calls.append((parts.path, query, dict(request.header_items())))
        path = parts.path
        expected_token = HF_TOKEN if path.startswith("/hf/") else GH_TOKEN
        if request.get_header("Authorization") != "Bearer " + expected_token:
            raise AssertionError("incorrect API authorization")
        if path == "/hf/api/models":
            if self.rate_always or self.rate_once:
                self.rate_once = False
                return Response({}, 429, {"Retry-After": "2"})
            if query.get("cursor") == ["second"]:
                return Response(FIXTURES["models_second"])
            if self.revalidate:
                return Response({}, 304, {"ETag": '"synthetic-new"'})
            next_url = ("http://example.com/other/api/models?cursor=second" if self.cross_origin
                        else HF + "/api/models?cursor=second")
            rows = FIXTURES["models_first"]
            if self.reflected_token:
                rows = [{"id": f"synthetic-org/{HF_TOKEN}"}]
            return Response(rows, headers={"Link": f'<{next_url}>; rel="next"', "ETag": '"synthetic-v1"',
                                            "Last-Modified": "Thu, 02 Jan 2025 03:04:05 GMT"})
        if "/tree/" in path:
            group = "small_files" if "/small/" in path else "other_files"
            files = [dict(row) for row in FIXTURES[group]]
            for row in files:
                fixture = self.fixtures.get(row["path"])
                if fixture is not None:
                    row["size"] = len(fixture.data)
            # Ignore unsolicited fields, even if a test service echoes a credential.
            files[0]["description"] = expected_token
            return Response(files, headers={"X-Repo-Commit": "a" * 40})
        if "/resolve/" in path:
            filename = path.rsplit("/", 1)[-1]
            fixture = self.fixtures.get(filename)
            if fixture is None:
                return Response({}, 404)
            if request.get_header("Range") != f"bytes=0-{HEADER_BYTES - 1}":
                raise AssertionError("missing bounded Range request")
            stream = DirectoryOnlyStream(fixture)
            self.header_streams.append(stream)
            stream.getcode = lambda: self.header_status
            stream.headers = Message()
            stream.headers["Content-Range"] = f"bytes 0-{len(fixture.data) - 1}/{len(fixture.data)}"
            return stream
        if path == "/gh/repos/" + REPO:
            return Response(FIXTURES["repository"])
        if path == "/gh/repos/" + REPO + "/releases":
            if self.fail_release:
                return Response({}, 404)
            if query.get("page") == ["2"]:
                return Response(FIXTURES["release_second"])
            return Response(FIXTURES["release_first"], headers={
                "Link": f'<{GH}/repos/{REPO}/releases?page=2>; rel=next',
            })
        raise AssertionError(f"unrecognized synthetic route {path}")


class ScoutTests(unittest.TestCase):
    def setUp(self) -> None:
        area = Path(self.enterContext(TemporaryDirectory(dir=ROOT)))
        self.workspace = area / "checkout"
        self.workspace.mkdir()
        self.path = area / "cache"
        self.enterContext(patch.object(privacy, "WORKSPACE", self.workspace))
        self.now = 100
        self.waits = []
        self.http = FakeHttp()
        self.opener = self.enterContext(patch("modellab.cache.build_opener", return_value=self.http))

    def cache(self, **kwargs) -> MetadataCache:
        return MetadataCache(self.path, secrets=(HF_TOKEN, GH_TOKEN), clock=lambda: self.now,
                             wait=self.waits.append, **kwargs)

    def scout(self, *, profile=PROFILE, cache=None, **kwargs):
        return scout(cache if cache is not None else self.cache(), load_profile(profile) if isinstance(profile, Path) else profile,
                     hf_base=HF, github_base=GH, hf_token=HF_TOKEN, github_token=GH_TOKEN, engine_repos=(REPO,),
                     **kwargs)

    def test_api_pagination_normalization_and_unknown_fit(self) -> None:
        result = self.scout()
        self.assertEqual(len(result.candidates), 4)
        self.assertEqual({candidate.fit for candidate in result.candidates}, {"unknown"})
        first = result.candidates[0]
        self.assertEqual(first.files, ("other-Q8_0-00001-of-00002.gguf",))
        self.assertEqual(first.file_size_lower_bound_bytes, 20)
        self.assertEqual(first.assessment, "incomplete_shards")
        self.assertEqual(first.quantization, "Q8_0")
        self.assertIn("Q4_K_M", [item.quantization for item in result.candidates])
        self.assertTrue(all("/resolve/" not in path for path, _, _ in self.http.calls))
        self.assertEqual([release["tag"] for release in result.engines[0].releases], ["v1.2.0", "v1.1.0"])
        self.assertTrue(any(query.get("cursor") == ["second"] for _, query, _ in self.http.calls))
        files = list(self.path.iterdir())
        self.assertEqual(len(files), 7)
        for file in files:
            raw = file.read_text()
            self.assertNotIn(HF_TOKEN, raw)
            self.assertNotIn(GH_TOKEN, raw)
            self.assertNotIn("Authorization", raw)
            record = json.loads(raw)
            self.assertEqual(record["schema_version"], 1)
            self.assertTrue(record["request_key"] in file.name)
            self.assertEqual(record["ttl"], 3600)

    def test_conditional_revalidation_uses_both_validators_and_refreshes_timestamp(self) -> None:
        url = HF + "/api/models?limit=20"
        cache = self.cache(ttl=3)
        initial = cache.json(url, token=HF_TOKEN, kind="models", project=lambda response: response)
        self.now += 4
        self.http.revalidate = True
        revalidated = cache.json(url, token=HF_TOKEN, kind="models", project=lambda response: response)
        self.assertEqual(initial.value, revalidated.value)
        self.assertEqual(revalidated.next_page, initial.next_page)
        self.assertEqual(revalidated.age_seconds, 0)
        headers = self.http.calls[-1][2]
        self.assertEqual(headers["If-none-match"], '"synthetic-v1"')
        self.assertEqual(headers["If-modified-since"], "Thu, 02 Jan 2025 03:04:05 GMT")
        self.assertEqual(json.loads(next(self.path.iterdir()).read_text())["fetched_at"], self.now)
        self.now += 1
        self.assertEqual(cache.json(url, token=HF_TOKEN, kind="models", project=lambda response: response).age_seconds, 1)
        self.assertEqual(len(self.http.calls), 2)

    def test_offline_stale_cache_miss_and_credential_free_identity(self) -> None:
        initial = self.scout(cache=self.cache(ttl=10))
        self.now += 40
        previous_requests = len(self.http.calls)
        result = self.scout(cache=self.cache(offline=True, ttl=200))
        self.assertEqual([candidate.files for candidate in initial.candidates], [candidate.files for candidate in result.candidates])
        self.assertTrue(all(candidate.stale and candidate.cache_age_seconds == 40 for candidate in result.candidates))
        self.assertTrue(result.engines[0].stale)
        with self.assertRaisesRegex(ScoutError, "offline_cache_miss"):
            self.scout(cache=self.cache(offline=True), query="synthetic-cache-miss")
        self.assertEqual(len(self.http.calls), previous_requests)
        self.opener.assert_called_once()

    def test_rotated_credential_does_not_change_cache_identity(self) -> None:
        url = HF + "/api/models"
        before = self.cache().json(url, token=HF_TOKEN, kind="models", project=lambda raw: raw)
        rotated = "synthetic-rotated-credential"
        cache = MetadataCache(self.path, secrets=(rotated,), offline=True, clock=lambda: self.now)
        after = cache.json(url, token=rotated, kind="models", project=lambda raw: raw)
        self.assertEqual(before.value, after.value)
        self.assertEqual(len(self.http.calls), 1)
        self.assertEqual(len(list(self.path.iterdir())), 1)

    def test_large_json_body_is_not_consumed_or_cached(self) -> None:
        reply = Response({}, headers={"Content-Length": str(MAX_RESPONSE_BYTES + 1)})
        with (patch.object(self.http, "open", return_value=reply),
              patch.object(reply, "read", wraps=reply.read) as read,
              self.assertRaisesRegex(ScoutError, "response_too_large")):
            self.cache().json(HF + "/api/models", token=HF_TOKEN, kind="models", project=lambda raw: raw)
        read.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_header_redirect_never_forwards_authorization_to_other_origin(self) -> None:
        url = HF_BASE + "/synthetic-org/small/resolve/main/small.gguf"
        redirect = Response({}, 302, {"Location": "https://example.com/synthetic-header"})
        consume = Response({}, 206)
        with patch.object(self.http, "open", side_effect=[redirect, consume]) as http:
            with self.cache().open(url, token=HF_TOKEN, headers={"Range": "bytes=0-31"},
                                   allow_redirect=lambda target: target.startswith("https://example.com/")) as reply:
                self.assertEqual(reply.getcode(), 206)
        first, second = [record.args[0] for record in http.call_args_list]
        self.assertEqual(first.get_header("Authorization"), "Bearer " + HF_TOKEN)
        self.assertIsNone(second.get_header("Authorization"))
        self.assertEqual(second.get_header("Range"), "bytes=0-31")

    def test_retry_after_is_honored_and_bounded(self) -> None:
        self.http.rate_once = True
        self.scout()
        self.assertEqual(self.waits, [2])
        self.http.rate_always = True
        self.waits.clear()
        before = len(self.http.calls)
        with self.assertRaisesRegex(ScoutError, "rate_limited"):
            self.scout(query="synthetic-rate-limit")
        self.assertEqual(len(self.http.calls) - before, 3)
        self.assertEqual(self.waits, [2, 2])

    def test_http_date_retry_after_and_unschedulable_delay(self) -> None:
        cache = self.cache()
        for retry, expected in ((formatdate(self.now + 3, usegmt=True), [3]), ("600", [])):
            with self.subTest(retry=retry):
                self.waits.clear()
                response = Response({}, 429, {"Retry-After": retry})
                error = HTTPError(HF, 429, "synthetic", response.headers, response)
                reply = Response({}, 200)
                with patch.object(self.http, "open", side_effect=[error, reply]) as send:
                    if expected:
                        with cache.open(HF, token=HF_TOKEN) as accepted:
                            self.assertEqual(accepted.getcode(), 200)
                        self.assertEqual(send.call_count, 2)
                    else:
                        with self.assertRaisesRegex(ScoutError, "rate_limited"), cache.open(HF, token=HF_TOKEN):
                            pass
                        self.assertEqual(send.call_count, 1)
                self.assertEqual(self.waits, expected)

    def test_reflected_credential_and_cross_origin_links_are_rejected(self) -> None:
        self.http.cross_origin = True
        with self.assertRaisesRegex(ScoutError, "invalid_pagination"):
            self.scout()
        self.assertEqual(len(self.http.calls), 1)
        self.http.cross_origin = False
        self.http.reflected_token = True
        with self.assertRaisesRegex(ScoutError, "credential_in_response"):
            self.scout()
        self.assertFalse(self.path.exists())

    def test_profile_screening_accounts_headers_and_never_reads_payload(self) -> None:
        large = dense_file()
        small = gguf(
            [("general.architecture", 8, "synthetic")],
            [("synthetic.weight", (8,), 1, 0)],
        )
        self.http.fixtures = {"small-Q4_K_M.gguf": large, "other-F16.gguf": small}
        profile = load_profile(PROFILE)
        tiny_gpu = replace(profile.gpus[0], usable_vram_bytes=1024, reserved_margin_bytes=1)
        result = self.scout(profile=replace(profile, gpus=[tiny_gpu]), read_headers=True, context=32)
        self.assertEqual(result.excluded_over_budget, 1)
        retained = next(item for item in result.candidates if item.files == ("other-F16.gguf",))
        self.assertEqual((retained.weights_bytes, retained.kv_bytes, retained.fit), (32, None, "unknown"))
        self.assertEqual(len(self.http.header_streams), 2)
        self.assertEqual([stream.bytes_read for stream in self.http.header_streams], [large.directory_end, small.directory_end])
        before = len(self.http.calls)
        offline = self.scout(cache=self.cache(offline=True), read_headers=True, context=32)
        self.assertEqual(len(self.http.calls), before)
        parsed = next(item for item in offline.candidates if item.files == ("small-Q4_K_M.gguf",))
        self.assertEqual(parsed.weights_bytes, 1504)
        self.assertGreater(parsed.kv_bytes, 0)

    def test_ignoring_range_never_reads_response_body(self) -> None:
        self.http.fixtures["small-Q4_K_M.gguf"] = dense_file()
        self.http.header_status = 200
        report = self.scout(read_headers=True)
        picked = next(candidate for candidate in report.candidates if candidate.model == "synthetic-org/small")
        self.assertEqual((picked.fit, picked.assessment), ("unknown", "invalid_gguf_range"))
        self.assertEqual(self.http.header_streams[0].bytes_read, 0)

    def test_apparent_large_file_does_not_confirm_nonfit_and_page_limit_is_reported(self) -> None:
        profile = load_profile(PROFILE)
        tiny_gpu = replace(profile.gpus[0], usable_vram_bytes=1000, reserved_margin_bytes=1)
        screened = self.scout(profile=replace(profile, gpus=[tiny_gpu]))
        first = next(item for item in screened.candidates if item.model == "synthetic-org/small")
        self.assertEqual(first.profile_screen, "file_size_above_gpu_budget")
        self.assertEqual(first.fit, "unknown")
        limited = self.scout(max_pages=1)
        self.assertTrue(limited.truncated)
        self.assertEqual({item.model for item in limited.candidates}, {"synthetic-org/small"})

    def test_cli_mocks_credentials_and_rejects_checkout_cache_paths(self) -> None:
        args = ["scout", "--profile", str(PROFILE), "--hf-base-url", HF, "--github-base-url", GH,
                "--engine-repo", REPO, "--cache-dir", str(self.path), "--json"]
        with patch.dict("os.environ", MODELLAB_HF_TOKEN=HF_TOKEN, MODELLAB_GITHUB_TOKEN=GH_TOKEN):
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(main(args), 0)
            self.assertEqual(len(json.loads(output.getvalue())["candidates"]), 4)
            self.assertNotIn(HF_TOKEN, output.getvalue())
            self.assertNotIn(GH_TOKEN, output.getvalue())
            for path in (self.workspace / "cache", self.path.parent / "inward"):
                if not path.is_relative_to(self.workspace):
                    path.symlink_to(self.workspace, target_is_directory=True)
                bad = args.copy()
                bad[bad.index(str(self.path))] = str(path)
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
                    main(bad)
                self.assertEqual(caught.exception.code, 2)
        with patch.dict("os.environ", XDG_CACHE_HOME=str(self.path.parent)):
            self.assertEqual(default_cache_dir(), self.path.parent / "modellab")


class ScoutHttpTests(unittest.TestCase):
    def test_loopback_mock_pagination_and_real_urllib_304(self) -> None:
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                seen.append((self.path, self.headers.get("If-None-Match")))
                if seen[-1][1] == '"synthetic"':
                    self.send_response(304)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("ETag", '"synthetic"')
                if "cursor" not in self.path:
                    self.send_header("Link", '</api/models?cursor=second>; rel="next"')
                self.end_headers()
                self.wfile.write(json.dumps(FIXTURES["models_first"]).encode())

        try:
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        except PermissionError:
            self.skipTest("loopback sockets unavailable; in-memory scout transport tests still run")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        area = Path(self.enterContext(TemporaryDirectory(dir=ROOT)))
        workspace = area / "checkout"
        workspace.mkdir()
        with patch.object(privacy, "WORKSPACE", workspace):
            cache = MetadataCache(area / "cache", ttl=0)
            url = f"http://127.0.0.1:{server.server_port}/api/models"
            first = cache.json(url, token="", kind="models", project=lambda raw: raw)
            cache.json(first.next_page, token="", kind="models", project=lambda raw: raw)
            refreshed = cache.json(url, token="", kind="models", project=lambda raw: raw)
        self.assertEqual(first.value, refreshed.value)
        self.assertEqual(seen, [("/api/models", None), ("/api/models?cursor=second", None), ("/api/models", '"synthetic"')])


if __name__ == "__main__":
    unittest.main()
