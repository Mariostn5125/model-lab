"""Defensive SSE and response metadata tests with a synthetic packet source."""

from copy import deepcopy
from dataclasses import replace
from email.message import Message
import io
import json
from random import Random
from unittest.mock import patch

from modellab.engines import ErrorCode, GenerationRequest, Message as ChatMessage, OpenAIAdapter
from tests.fuzz.support import CANARY, FuzzTest, iterations
from tests.test_engines import MemoryResponse, completion, delta, sse

REQUEST = GenerationRequest("synthetic-model", (ChatMessage("user", CANARY),))


class Packets(io.RawIOBase):
    def __init__(self, packets):
        super().__init__()
        self.pending = b""
        self.packets = iter(packets)
        self.bytes_read = 0

    def readable(self):
        return True

    def readinto(self, target):
        if not self.pending:
            self.pending = next(self.packets, b"")
        count = min(len(target), len(self.pending))
        target[:count] = self.pending[:count]
        self.pending = self.pending[count:]
        self.bytes_read += count
        return count


class TransportFuzz(FuzzTest):
    def setUp(self):
        self.open = self.enterContext(patch("modellab.engines.openai.build_opener")).return_value.open
        self.adapter = OpenAIAdapter("http://example.com", api_key="", max_event_bytes=1024, max_response_bytes=4096)
        self.addCleanup(self.adapter.close)

    def stream(self, packets):
        source = Packets(packets)
        response = io.BufferedReader(source, buffer_size=64)
        response.headers = Message()
        response.headers["Content-Type"] = "text/event-stream"
        response.status = 200
        self.open.return_value = response
        result = self.adapter.generate(replace(REQUEST, stream=True))
        self.assertTrue(response.closed)
        return result, source.bytes_read

    def assert_clean_failure(self, result):
        self.assertIn(result.error, tuple(ErrorCode))
        self.assertEqual(result.text, "")
        self.assertEqual(result.tool_calls, ())
        self.assertIsNone(result.counts.input_tokens)
        self.assertNotIn(CANARY, repr(result) + json.dumps(result.metrics()))

    def test_sse_at_every_transport_split_including_utf8(self):
        packet = "data: " + json.dumps(delta("café 雪"), ensure_ascii=False) + "\r\n\r\n"
        data = packet.encode("utf-8") + sse(delta(finish="stop"))
        for index in range(1, len(data)):
            with self.case(split=index):
                result, _ = self.stream((data[:index], data[index:]))
                self.assertTrue(result.ok)
                self.assertEqual(result.text, "café 雪")
        result, _ = self.stream(bytes((byte,)) for byte in data)
        self.assertTrue(result.ok)
        self.assertEqual(result.text, "café 雪")

    def test_sse_utf8_bom_does_not_discard_first_event(self):
        data = b"\xef\xbb\xbfdata: " + json.dumps(delta("synthetic text")).encode() + b"\n\n"
        data += sse(delta(finish="stop"))
        result, _ = self.stream((data[:1], data[1:]))
        self.assertTrue(result.ok)
        self.assertEqual(result.text, "synthetic text")

    def test_sse_bad_event_and_line_budgets(self):
        packets = (
            (f"event: error\ndata: {CANARY}\n\n".encode(), ErrorCode.SERVER_ERROR),
            (b"data: \xff\n\n", ErrorCode.MALFORMED_JSON),
            (sse(delta("synthetic"), done=False), ErrorCode.STREAM_INTERRUPTED),
            (b"data: " + b"x" * (64 * 1024) + b"\n\n", ErrorCode.RESPONSE_TOO_LARGE),
        )
        for index, (data, error) in enumerate(packets):
            with self.case(sample=index):
                result, consumed = self.stream((data,))
                self.assertEqual(result.error, error)
                self.assert_clean_failure(result)
                if error == ErrorCode.RESPONSE_TOO_LARGE:
                    self.assertLessEqual(consumed, 1024 + 64)

    def test_seeded_mutations_of_usage_timings_and_stream_events(self):
        random = Random(54182)
        scalars = [None, CANARY, [], {}, True, -1, 0, 3, 0.125, 2**64, float("nan"), float("inf")]
        for index in range(iterations() * 2):
            payload = deepcopy(completion(timings={"prompt_n": 5, "prompt_ms": 1.25, "predicted_n": 3, "predicted_ms": 2.5}))
            group = random.choice(("usage", "timings", "choices"))
            if group == "choices" or random.randrange(3) == 0:
                payload[group] = random.choice(scalars)
            else:
                fields = payload[group]
                key = random.choice(list(fields))
                if random.randrange(3) == 0:
                    del fields[key]
                else:
                    fields[key] = random.choice(scalars)
            raw = json.dumps(payload).encode()
            with self.case(mutation=index):
                self.open.return_value = MemoryResponse(raw, 200, "application/json")
                result = self.adapter.generate(REQUEST)
                if not result.ok:
                    self.assert_clean_failure(result)
                stream = sse(delta("synthetic completion"), payload, delta(finish="stop"))
                split = random.randrange(1, len(stream))
                result, _ = self.stream((stream[:split], stream[split:]))
                if not result.ok:
                    self.assert_clean_failure(result)
                else:
                    self.assertNotIn(CANARY, json.dumps(result.metrics()))
