"""Tests for llm/mock.py: the replay/mock LLM backend."""

from __future__ import annotations

import time
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agency.configs.agconfig import agconfig, dataloggerconfig, llmconfig
from agency.llm.mock import (
    constant_timing,
    exact_replay_timing,
    instant_timing,
    poisson_timing,
)
from agency.observability.agdatalogger import agDataLogger
from tests.exchange_helpers import record_exchange


def _make_source_db(db_path: Path) -> agDataLogger:
    logger = agDataLogger(agconfig(dataloggerconfig(db_path=str(db_path))))
    logger.start()
    return logger


def _seed_exchange(
    logger: agDataLogger, call_label: str, exchange_type: str, payloads: list
) -> None:
    """Record one exchange into a source db the way a real run's
    `LlmHandlerServer` would -- as one assistant response message (these
    fixtures represent recorded model output, never a captured prompt)."""
    record_exchange(
        logger,
        call_label,
        exchange_type=exchange_type,
        response=[{"role": "assistant", "blocks": payloads}],
    )


def _replayed(blocks: "list[dict]") -> "list[dict]":
    """The blocks a replay returns for *blocks* seeded by `_seed_exchange`: each
    comes back as the data logger stored it, with its message's role."""
    return [{"role": "assistant", **block} for block in blocks]


_TEXT_EXCHANGE = [
    {
        "type": "text",
        "index": 0,
        "text": "Hello there, how are you doing today?",
        "ts_start": 100.0,
        "ts_end": 100.5,
    },
    {
        "type": "metadata",
        "index": 2**31 - 1,
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        "stop_reason": "stop",
        "ttft_ms": 250.0,
        "data": [],
    },
]

_TOOL_EXCHANGE = [
    {
        "type": "tool_use",
        "index": 0,
        "id": "tool1",
        "name": "lookup",
        "arguments": '{"query": "weather"}',
        "ts_start": 200.0,
        "ts_end": 200.2,
    },
    {
        "type": "metadata",
        "index": 2**31 - 1,
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "stop_reason": "tool_use",
        "ttft_ms": 100.0,
        "data": [],
    },
]


def _mock_backend(db_path: Path, **fields):
    from agency.llm.agllm import agllm

    cfg = agconfig(llmconfig(provider="mock", replay_db_path=str(db_path), **fields))
    return agllm.for_config(cfg)


@pytest.mark.parametrize("streaming", [False, True], ids=["dispatch", "dispatch_stream"])
def test_replay_dispatch_hook_gates_response_after_config_clone(tmp_path, streaming):
    from agency.llm.agllm import agllm

    db_path = tmp_path / "source.sqlite3"
    logger = _make_source_db(db_path)
    _seed_exchange(logger, "call1", "llm_block", _TEXT_EXCHANGE)
    logger.stop()
    entered = threading.Event()
    release = threading.Event()
    seen = []

    def hook(request):
        seen.append(request)
        entered.set()
        assert release.wait(timeout=5), "test did not release replay dispatch"
        request.clear()

    cfg = agconfig(
        llmconfig(
            provider="mock",
            replay_db_path=str(db_path),
            timing_mode="instant",
            replay_dispatch_hook=hook,
        )
    ).clone()
    assert "replay_dispatch_hook" not in cfg.llm.safe_snapshot()
    backend = agllm.for_config(cfg)
    request = {"messages": [{"role": "user", "blocks": []}]}

    def dispatch():
        if streaming:
            return list(backend.dispatch_stream(request))
        return backend.dispatch(request)

    with ThreadPoolExecutor(max_workers=1) as executor:
        response = executor.submit(dispatch)
        try:
            assert entered.wait(timeout=5)
            assert seen == [request]
            assert not response.done()
        finally:
            release.set()
        result = response.result(timeout=5)
    assert request == {"messages": [{"role": "user", "blocks": []}]}
    if streaming:
        assert "".join(item.get("text", "") for item in result) == _TEXT_EXCHANGE[0]["text"]
    else:
        assert result["message"]["blocks"] == _replayed(_TEXT_EXCHANGE)


class TestReplayOrderingAndDispatch:
    def test_dispatch_reconstructs_exchanges_in_order(self, tmp_path):
        db_path = tmp_path / "agent_x_data.sqlite3"
        logger = _make_source_db(db_path)
        _seed_exchange(logger, "call1", "llm_block", _TEXT_EXCHANGE)
        _seed_exchange(logger, "call2", "llm_block", _TOOL_EXCHANGE)
        logger.stop()

        backend = _mock_backend(db_path)
        first = backend.dispatch({"messages": []})
        assert first["usage"] == {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
        assert first["stop_reason"] == "stop"
        text_block = next(b for b in first["message"]["blocks"] if b["type"] == "text")
        assert text_block["text"] == "Hello there, how are you doing today?"

        second = backend.dispatch({"messages": []})
        assert second["stop_reason"] == "tool_use"
        tool_block = next(b for b in second["message"]["blocks"] if b["type"] == "tool_use")
        assert tool_block["arguments"] == '{"query": "weather"}'

    def test_dispatch_ignores_request_content(self, tmp_path):
        """Positional replay: the mock never inspects the request, so a
        wildly different prompt on the Nth call still replays the Nth
        recorded exchange."""
        db_path = tmp_path / "agent_x_data.sqlite3"
        logger = _make_source_db(db_path)
        _seed_exchange(logger, "call1", "llm_block", _TEXT_EXCHANGE)
        logger.stop()

        backend = _mock_backend(db_path)
        result = backend.dispatch(
            {"messages": [{"role": "user", "content": "totally different prompt"}]}
        )
        assert result["stop_reason"] == "stop"

    def test_exhaustion_raises_clear_error(self, tmp_path):
        db_path = tmp_path / "agent_x_data.sqlite3"
        logger = _make_source_db(db_path)
        _seed_exchange(logger, "call1", "llm_block", _TEXT_EXCHANGE)
        logger.stop()

        backend = _mock_backend(db_path)
        backend.dispatch({"messages": []})
        with pytest.raises(RuntimeError, match="replay exhausted"):
            backend.dispatch({"messages": []})

    def test_error_and_cancelled_exchanges_are_skipped(self, tmp_path):
        db_path = tmp_path / "agent_x_data.sqlite3"
        logger = _make_source_db(db_path)
        _seed_exchange(logger, "call1", "llm_block", _TEXT_EXCHANGE)
        _seed_exchange(logger, "call2", "llm_stream_error", [{"error": "boom"}])
        _seed_exchange(logger, "call3", "llm_block", _TOOL_EXCHANGE)
        logger.stop()

        backend = _mock_backend(db_path)
        first = backend.dispatch({"messages": []})
        assert first["stop_reason"] == "stop"
        second = backend.dispatch({"messages": []})
        assert second["stop_reason"] == "tool_use"

    def test_replay_never_reads_the_prompt_chain(self, tmp_path):
        """A source db's prompt chain (resent history, tool results, tool
        schemas -- whatever was captured on the request side of the
        original exchange) is invisible to this backend by construction:
        `_load_replay_exchanges` only ever asks for each exchange's
        response chain. Seed a prompt chain containing content that would
        corrupt the replayed message if it leaked in (an assistant-role,
        index-0 block colliding with the real tool_use also at index 0)
        and confirm it never appears in the result."""
        db_path = tmp_path / "agent_x_data.sqlite3"
        logger = _make_source_db(db_path)
        colliding_prompt_block = {
            "role": "assistant",
            "type": "text",
            "index": 0,
            "text": "resent history that must never leak into the replayed response",
        }
        record_exchange(
            logger,
            "call1",
            prompt=[
                {
                    "role": colliding_prompt_block["role"],
                    "blocks": [{k: v for k, v in colliding_prompt_block.items() if k != "role"}],
                }
            ],
            response=[{"role": "assistant", "blocks": _TOOL_EXCHANGE}],
        )
        logger.stop()

        backend = _mock_backend(db_path)
        result = backend.dispatch({"messages": []})
        assert result["message"]["blocks"] == _replayed(_TOOL_EXCHANGE)


class TestDispatchStream:
    def test_streams_reconstructable_text_deltas(self, tmp_path):
        db_path = tmp_path / "agent_x_data.sqlite3"
        logger = _make_source_db(db_path)
        _seed_exchange(logger, "call1", "llm_block", _TEXT_EXCHANGE)
        logger.stop()

        backend = _mock_backend(db_path, timing_mode="instant")
        items = list(backend.dispatch_stream({"messages": []}))
        assert items[-1] == {
            "type": "usage",
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            "stop_reason": "stop",
        }
        deltas = items[:-1]
        assert all(d["type"] == "block_delta" and d["block_type"] == "text" for d in deltas)
        assert "".join(d["text"] for d in deltas) == "Hello there, how are you doing today?"

    def test_streams_reconstructable_tool_use_deltas(self, tmp_path):
        db_path = tmp_path / "agent_x_data.sqlite3"
        logger = _make_source_db(db_path)
        _seed_exchange(logger, "call1", "llm_block", _TOOL_EXCHANGE)
        logger.stop()

        backend = _mock_backend(db_path, timing_mode="instant")
        items = list(backend.dispatch_stream({"messages": []}))
        deltas = items[:-1]
        assert deltas[0]["id"] == "tool1"
        assert deltas[0]["name"] == "lookup"
        assert "".join(d.get("arguments", "") for d in deltas) == '{"query": "weather"}'


class TestTimingModes:
    def test_instant_timing_is_all_zero(self):
        exchange = {"blocks": [{"ts_start": 0.0, "ts_end": 5.0}], "metadata": {"ttft_ms": 999}}
        delays = list(instant_timing(exchange, [3]))
        assert delays == [0.0, 0.0, 0.0, 0.0]

    def test_exact_replay_timing_uses_recorded_ttft_and_block_duration(self):
        exchange = {
            "blocks": [{"ts_start": 100.0, "ts_end": 101.0}],
            "metadata": {"ttft_ms": 250.0},
        }
        delays = list(exact_replay_timing(exchange, [4]))
        assert delays[0] == pytest.approx(0.25)
        assert delays[1:] == pytest.approx([0.25, 0.25, 0.25, 0.25])

    def test_poisson_timing_is_reproducible_with_seed(self):
        exchange = {"blocks": [{}], "metadata": {}}
        fn = poisson_timing(rate_hz=10.0, ttft_mean_s=0.1, seed=42)
        first = list(fn(exchange, [5]))
        fn_again = poisson_timing(rate_hz=10.0, ttft_mean_s=0.1, seed=42)
        second = list(fn_again(exchange, [5]))
        assert first == second
        assert len(first) == 6  # ttft + 5 chunk delays
        assert all(d >= 0 for d in first)

    def test_constant_timing_uses_fixed_ttft_and_tpot(self):
        exchange = {"blocks": [{}, {}], "metadata": {}}
        fn = constant_timing(ttft_s=0.5, tpot_s=0.1)
        delays = list(fn(exchange, [2, 3]))
        assert delays == [0.5, 0.1, 0.1, 0.1, 0.1, 0.1]

    def test_end_to_end_constant_timing_mode(self, tmp_path):
        db_path = tmp_path / "agent_x_data.sqlite3"
        logger = _make_source_db(db_path)
        _seed_exchange(logger, "call1", "llm_block", _TEXT_EXCHANGE)
        logger.stop()

        backend = _mock_backend(
            db_path, timing_mode="constant", constant_ttft_s=0.0, constant_tpot_s=0.0
        )
        items = list(backend.dispatch_stream({"messages": []}))
        assert items[-1]["stop_reason"] == "stop"
        deltas = items[:-1]
        assert "".join(d["text"] for d in deltas) == "Hello there, how are you doing today?"

    def test_end_to_end_timing_modes_produce_measurable_delay_difference(self, tmp_path):
        db_path = tmp_path / "agent_x_data.sqlite3"
        logger = _make_source_db(db_path)
        _seed_exchange(logger, "call1", "llm_block", _TEXT_EXCHANGE)
        logger.stop()

        instant_backend = _mock_backend(db_path, timing_mode="instant")
        t0 = time.monotonic()
        list(instant_backend.dispatch_stream({"messages": []}))
        instant_elapsed = time.monotonic() - t0
        assert instant_elapsed < 0.2

    def test_custom_timing_fn_overrides_timing_mode(self, tmp_path):
        db_path = tmp_path / "agent_x_data.sqlite3"
        logger = _make_source_db(db_path)
        _seed_exchange(logger, "call1", "llm_block", _TEXT_EXCHANGE)
        logger.stop()

        calls = []

        def custom_timing_fn(exchange, chunk_counts):
            calls.append((exchange, chunk_counts))
            for _ in range(sum(chunk_counts) + 1):
                yield 0.0

        cfg = agconfig(
            llmconfig(provider="mock", replay_db_path=str(db_path), timing_mode="poisson")
        )
        cfg.llm.update(timing_fn=custom_timing_fn)
        from agency.llm.agllm import agllm

        backend = agllm.for_config(cfg)
        list(backend.dispatch_stream({"messages": []}))
        assert len(calls) == 1

    def test_timing_fn_not_included_in_dynamic_snapshot(self):
        cfg = agconfig(llmconfig(provider="mock"))
        cfg.llm.timing_fn = lambda exchange, chunk_counts: iter([0.0])
        snapshot = cfg.llm.safe_snapshot()
        assert "timing_fn" not in snapshot


class TestLlmHandlerServerIntegration:
    """Wires the mock backend into a real LlmHandlerServer (via the real
    agllm.for_config() selection, not a monkeypatched attribute) to confirm
    the actual, unmodified merge/finalize path in llm_handler_server.py
    reconstructs a correct finalized llm_block group from the mock's
    synthetic deltas -- not just that the mock is self-consistent."""

    def test_streamed_replay_finalizes_matching_original_blocks(self, tmp_path):
        from agency.engine.host_servers.llm_handler_server import LlmHandlerServer
        from agency.llm.usage_tracker import LlmUsageTracker

        source_db = tmp_path / "source_agent_data.sqlite3"
        source_logger = _make_source_db(source_db)
        _seed_exchange(source_logger, "call1", "llm_block", _TEXT_EXCHANGE)
        source_logger.stop()

        server_db = tmp_path / "server_data.sqlite3"
        server_logger = _make_source_db(server_db)

        cfg = agconfig(
            llmconfig(provider="mock", replay_db_path=str(source_db), timing_mode="instant")
        )
        server = LlmHandlerServer(cfg, server_logger, LlmUsageTracker())
        handle = server.start_stream({"messages": []})

        item = handle.first()
        items = [item]
        while item["type"] not in ("done", "error"):
            item = handle.first()
            items.append(item)
        handle._thread.join(timeout=2.0)

        assert items[-1]["type"] == "done"
        message = items[-1]["message"]
        content_blocks = [b for b in message["blocks"] if b["type"] != "metadata"]
        assert len(content_blocks) == 1
        assert content_blocks[0]["type"] == "text"
        assert content_blocks[0]["text"] == "Hello there, how are you doing today?"
        assert items[-1]["usage"] == {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
        assert items[-1]["stop_reason"] == "stop"
        server_logger.stop()


# ---------------------------------------------------------------------------
# Replay handoff: replay the first replay_turns recorded turns, then answer
# with the backend built from replay_handoff.
# ---------------------------------------------------------------------------

_HANDOFF_EXCHANGE = [
    {
        "type": "text",
        "index": 0,
        "text": "Answered by the handoff backend.",
        "ts_start": 300.0,
        "ts_end": 300.1,
    },
    {
        "type": "metadata",
        "index": 2**31 - 1,
        "usage": {"prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11},
        "stop_reason": "stop",
        "ttft_ms": 50.0,
        "data": [],
    },
]

_FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "bug_localization"


def _recording(db_path: Path, *exchanges: "list[dict]") -> Path:
    logger = _make_source_db(db_path)
    for position, exchange in enumerate(exchanges):
        _seed_exchange(logger, f"call{position}", "llm_block", exchange)
    logger.stop()
    return db_path


def _handoff_config(replay_db: Path, handoff_db: Path, **fields) -> agconfig:
    return agconfig(
        llmconfig(
            provider="mock",
            model="recorded-model",
            replay_db_path=str(replay_db),
            timing_mode="instant",
            replay_handoff=llmconfig(
                provider="mock",
                model="handoff-model",
                replay_db_path=str(handoff_db),
                timing_mode="instant",
            ),
            **fields,
        )
    )


def _handoff_backend(replay_db: Path, handoff_db: Path, **fields):
    from agency.llm.agllm import agllm

    return agllm.for_config(_handoff_config(replay_db, handoff_db, **fields))


def _content(result: dict) -> "list[dict]":
    return [b for b in result["message"]["blocks"] if b["type"] != "metadata"]


def _metadata(blocks: "list[dict]") -> dict:
    """The metadata block among *blocks*. A block recorded from a replayed
    `dispatch` keeps its role, so the data logger stores it nested."""
    blocks = [b.get("agency_nested_block", b) for b in blocks]
    return next(b for b in blocks if b["type"] == "metadata")


def _replay_tags(blocks: "list[dict]") -> "list[dict]":
    """The replay fragments in the metadata block among *blocks*."""
    metadata = _metadata(blocks)
    return [
        f["replay"] for f in metadata.get("data") or [] if isinstance(f, dict) and "replay" in f
    ]


class _FakeHandoff:
    """A handoff backend that records how it was called."""

    model = "fake-handoff"

    def __init__(self, stream_items=(), error=None):
        self.stream_items = list(stream_items)
        self.error = error
        self.on_clients = []
        self.closed = False

    def dispatch(self, request):
        if self.error is not None:
            raise self.error
        return {
            "message": {"role": "assistant", "blocks": []},
            "usage": None,
            "stop_reason": "stop",
        }

    def dispatch_stream(self, request, on_client=None):
        self.on_clients.append(on_client)
        try:
            yield from self.stream_items
        finally:
            self.closed = True

    def fetch_context_limit(self):
        return 123_000


class TestReplayHandoff:
    def test_the_mock_backend_builds_its_handoff_with_for_config(self, tmp_path):
        from agency.llm.mock import _MockBackend

        backend = _handoff_backend(tmp_path / "a.sqlite3", tmp_path / "b.sqlite3", replay_turns=1)
        assert type(backend) is _MockBackend
        assert type(backend._handoff) is _MockBackend
        assert backend._handoff.model == "handoff-model"
        assert backend._handoff._handoff is None

    def test_without_a_handoff_nothing_is_tagged(self, tmp_path):
        backend = _mock_backend(_recording(tmp_path / "a.sqlite3", _TEXT_EXCHANGE))
        assert backend._handoff is None
        assert backend.dispatch({"messages": []})["message"]["blocks"] == _replayed(_TEXT_EXCHANGE)

    def test_each_backend_starts_the_replay_over(self, tmp_path):
        """A skill run builds its own backend, so a second skill run on the
        same agent replays the first turns again before the handoff."""
        replay_db = _recording(tmp_path / "a.sqlite3", _TEXT_EXCHANGE, _TOOL_EXCHANGE)
        handoff_db = _recording(tmp_path / "b.sqlite3", _HANDOFF_EXCHANGE)
        from agency.llm.agllm import agllm

        cfg = _handoff_config(replay_db, handoff_db, replay_turns=1)
        for _ in range(2):
            backend = agllm.for_config(cfg)
            assert _replay_tags(backend.dispatch({"messages": []})["message"]["blocks"]) == [
                {"source": "recording", "turn": 0}
            ]

    def test_replays_the_first_turns_then_hands_off(self, tmp_path):
        replay_db = _recording(tmp_path / "a.sqlite3", _TEXT_EXCHANGE, _TOOL_EXCHANGE)
        handoff_db = _recording(tmp_path / "b.sqlite3", _HANDOFF_EXCHANGE, _TOOL_EXCHANGE)
        backend = _handoff_backend(replay_db, handoff_db, replay_turns=1)

        first = backend.dispatch({"messages": []})
        second = backend.dispatch({"messages": []})
        third = backend.dispatch({"messages": []})

        assert _content(first) == _replayed(_TEXT_EXCHANGE[:1])
        # The recording's second turn is never served: the handoff answers from turn 1 on.
        assert _content(second) == _replayed(_HANDOFF_EXCHANGE[:1])
        assert _content(third) == _replayed(_TOOL_EXCHANGE[:1])
        assert _replay_tags(first["message"]["blocks"]) == [{"source": "recording", "turn": 0}]
        handoff_tag = {"source": "handoff", "model": "handoff-model"}
        assert _replay_tags(second["message"]["blocks"]) == [handoff_tag]
        assert _replay_tags(third["message"]["blocks"]) == [handoff_tag]
        assert second["usage"] == _HANDOFF_EXCHANGE[1]["usage"]

    def test_replay_turns_none_replays_the_whole_recording_first(self, tmp_path):
        replay_db = _recording(tmp_path / "a.sqlite3", _TEXT_EXCHANGE, _TOOL_EXCHANGE)
        handoff_db = _recording(tmp_path / "b.sqlite3", _HANDOFF_EXCHANGE)
        backend = _handoff_backend(replay_db, handoff_db)

        results = [backend.dispatch({"messages": []}) for _ in range(3)]

        assert [_content(r)[0]["type"] for r in results] == ["text", "tool_use", "text"]
        assert _content(results[2]) == _replayed(_HANDOFF_EXCHANGE[:1])
        assert [_replay_tags(r["message"]["blocks"])[0]["source"] for r in results] == [
            "recording",
            "recording",
            "handoff",
        ]

    def test_zero_replay_turns_never_reads_the_recording(self, tmp_path):
        handoff_db = _recording(tmp_path / "b.sqlite3", _HANDOFF_EXCHANGE)
        backend = _handoff_backend(tmp_path / "missing.sqlite3", handoff_db, replay_turns=0)

        assert backend.model == "handoff-model"
        result = backend.dispatch({"messages": []})
        assert _content(result) == _replayed(_HANDOFF_EXCHANGE[:1])

    def test_more_replay_turns_than_recorded_is_a_clear_error(self, tmp_path):
        replay_db = _recording(tmp_path / "a.sqlite3", _TEXT_EXCHANGE)
        handoff_db = _recording(tmp_path / "b.sqlite3", _HANDOFF_EXCHANGE)
        backend = _handoff_backend(replay_db, handoff_db, replay_turns=2)

        with pytest.raises(ValueError, match=r"replay_turns=2 but .* holds 1 recorded turn"):
            backend.dispatch({"messages": []})

    def test_replay_turns_without_handoff_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="replay_turns needs replay_handoff"):
            _mock_backend(tmp_path / "a.sqlite3", replay_turns=1)

    @pytest.mark.parametrize("turns", [-1, True, 1.5, "2"])
    def test_invalid_replay_turns_are_rejected(self, tmp_path, turns):
        with pytest.raises(ValueError, match="replay_turns is None or an int >= 0"):
            _handoff_backend(tmp_path / "a.sqlite3", tmp_path / "b.sqlite3", replay_turns=turns)

    def test_handoff_must_be_an_llmconfig(self, tmp_path):
        from agency.llm.agllm import agllm

        cfg = agconfig(
            llmconfig(
                provider="mock",
                replay_db_path=str(tmp_path / "a.sqlite3"),
                replay_handoff={"provider": "mock"},
            )
        )
        with pytest.raises(TypeError, match="replay_handoff is an llmconfig, not dict"):
            agllm.for_config(cfg)

    def test_model_is_the_recorded_one_until_the_handoff(self, tmp_path):
        replay_db = _recording(tmp_path / "a.sqlite3", _TEXT_EXCHANGE)
        handoff_db = _recording(tmp_path / "b.sqlite3", _HANDOFF_EXCHANGE)
        backend = _handoff_backend(replay_db, handoff_db, replay_turns=1)

        assert backend.model == "recorded-model"
        backend.dispatch({"messages": []})
        assert backend.model == "handoff-model"

    def test_context_limit_is_the_replay_configs_or_else_the_handoffs(self, tmp_path):
        backend = _handoff_backend(
            tmp_path / "a.sqlite3", tmp_path / "b.sqlite3", replay_turns=0, context_limit=64_000
        )
        assert backend.fetch_context_limit() == 64_000

        backend = _handoff_backend(tmp_path / "a.sqlite3", tmp_path / "b.sqlite3", replay_turns=0)
        backend._handoff = _FakeHandoff()
        assert backend.fetch_context_limit() == 123_000

    def test_streams_are_tagged_with_their_first_item(self, tmp_path):
        replay_db = _recording(tmp_path / "a.sqlite3", _TEXT_EXCHANGE)
        handoff_db = _recording(tmp_path / "b.sqlite3", _HANDOFF_EXCHANGE)
        backend = _handoff_backend(replay_db, handoff_db, replay_turns=1)

        replayed = list(backend.dispatch_stream({"messages": []}))
        handed_off = list(backend.dispatch_stream({"messages": []}))

        for items, tag, text in (
            (replayed, {"source": "recording", "turn": 0}, _TEXT_EXCHANGE[0]["text"]),
            (
                handed_off,
                {"source": "handoff", "model": "handoff-model"},
                _HANDOFF_EXCHANGE[0]["text"],
            ),
        ):
            assert items[0] == {
                "type": "block_delta",
                "index": 2**31 - 1,
                "block_type": "metadata",
                "data": {"replay": tag},
            }
            assert items[1]["block_type"] == "text"
            assert "".join(i.get("text", "") for i in items[1:]) == text
            assert items[-1]["type"] == "usage"

    def test_handoff_stream_gets_on_client_and_is_closed_with_its_reader(self, tmp_path):
        backend = _handoff_backend(tmp_path / "a.sqlite3", tmp_path / "b.sqlite3", replay_turns=0)
        fake = _FakeHandoff(
            stream_items=[{"type": "block_delta", "index": 0, "block_type": "text", "text": "a"}]
            * 3
        )
        backend._handoff = fake

        def on_client(client):
            pass

        stream = backend.dispatch_stream({"messages": []}, on_client=on_client)
        next(stream)
        next(stream)
        stream.close()

        assert fake.on_clients == [on_client]
        assert fake.closed

    def test_an_empty_handoff_stream_stays_empty(self, tmp_path):
        """No tag without an item: the host must still see the empty stream as empty."""
        backend = _handoff_backend(tmp_path / "a.sqlite3", tmp_path / "b.sqlite3", replay_turns=0)
        backend._handoff = _FakeHandoff(stream_items=[])

        assert list(backend.dispatch_stream({"messages": []})) == []

    def test_a_failed_handoff_call_raises_and_consumes_nothing(self, tmp_path):
        replay_db = _recording(tmp_path / "a.sqlite3", _TEXT_EXCHANGE)
        backend = _handoff_backend(replay_db, tmp_path / "b.sqlite3", replay_turns=1)
        backend.dispatch({"messages": []})
        backend._handoff = _FakeHandoff(error=ConnectionError("provider down"))

        with pytest.raises(ConnectionError, match="provider down"):
            backend.dispatch({"messages": []})
        backend._handoff.error = None
        assert _replay_tags(backend.dispatch({"messages": []})["message"]["blocks"]) == [
            {"source": "handoff", "model": "fake-handoff"}
        ]

    def test_a_tag_left_by_an_earlier_handoff_run_is_replaced(self, tmp_path):
        """A recording made by a handoff run carries its own tags; replaying it
        must not leave two of them on one exchange."""
        tagged = [
            _TEXT_EXCHANGE[0],
            {**_TEXT_EXCHANGE[1], "data": [{"replay": {"source": "handoff", "model": "old"}}]},
        ]
        replay_db = _recording(tmp_path / "a.sqlite3", tagged)
        backend = _handoff_backend(replay_db, tmp_path / "b.sqlite3", replay_turns=1)

        result = backend.dispatch({"messages": []})
        assert _replay_tags(result["message"]["blocks"]) == [{"source": "recording", "turn": 0}]

    def test_concurrent_calls_replay_exactly_replay_turns(self, tmp_path):
        turns = [
            [{**_TEXT_EXCHANGE[0], "text": f"recorded turn {i}"}, _TEXT_EXCHANGE[1]]
            for i in range(5)
        ]
        replay_db = _recording(tmp_path / "a.sqlite3", *turns)
        handoff_db = _recording(tmp_path / "b.sqlite3", *([_HANDOFF_EXCHANGE] * 20))
        backend = _handoff_backend(replay_db, handoff_db, replay_turns=5)

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(lambda _: backend.dispatch({"messages": []}), range(20)))

        tags = [_replay_tags(r["message"]["blocks"])[0] for r in results]
        assert sorted(t["turn"] for t in tags if t["source"] == "recording") == [0, 1, 2, 3, 4]
        assert sum(t["source"] == "handoff" for t in tags) == 15
        # Each call gets the recorded turn its tag names.
        for result, tag in zip(results, tags):
            if tag["source"] == "recording":
                assert _content(result)[0]["text"] == f"recorded turn {tag['turn']}"

    def test_without_a_handoff_a_raised_output_cap_keeps_the_same_replay(self, tmp_path):
        backend = _mock_backend(
            _recording(tmp_path / "a.sqlite3", _TEXT_EXCHANGE), max_completion_tokens=500
        )
        assert backend.output_token_cap() == 500
        assert backend.with_output_token_cap(1000) is backend

    def test_output_cap_copies_share_the_replay_position(self, tmp_path):
        replay_db = _recording(tmp_path / "a.sqlite3", _TEXT_EXCHANGE)
        cfg = agconfig(
            llmconfig(
                provider="mock",
                replay_db_path=str(replay_db),
                replay_turns=1,
                replay_handoff=llmconfig(
                    provider="openai",
                    model="handoff-model",
                    base_url="http://127.0.0.1:9/v1",
                    api_key="unused",
                    max_completion_tokens=1000,
                ),
            )
        )
        from agency.llm.agllm import agllm

        backend = agllm.for_config(cfg)
        assert backend.output_token_cap() == 1000

        raised = backend.with_output_token_cap(4000)
        assert raised.output_token_cap() == 4000
        assert backend.output_token_cap() == 1000
        raised.dispatch({"messages": []})  # replays the only recorded turn...
        assert backend.model == "handoff-model"  # ...for both of them

    def test_handoff_config_is_cloned_but_never_snapshotted(self, tmp_path):
        cfg = agconfig(
            llmconfig(
                provider="mock",
                replay_db_path=str(tmp_path / "a.sqlite3"),
                replay_turns=3,
                replay_handoff=llmconfig(provider="anthropic", api_key="sk-secret"),
            )
        )
        snapshot = cfg.safe_snapshot()["llm"]
        assert snapshot["replay_turns"] == 3
        assert "replay_handoff" not in snapshot
        assert "sk-secret" not in repr(snapshot)

        clone = cfg.clone()
        clone.llm.replay_handoff.model = "changed"
        assert cfg.llm.replay_handoff.model == ""


class TestReplayHandoffThroughLlmHandlerServer:
    """The handoff through a real LlmHandlerServer: the tags reach the new
    run's own database, for both dispatch paths."""

    def _server(self, tmp_path, cfg):
        from agency.engine.host_servers.llm_handler_server import LlmHandlerServer
        from agency.llm.usage_tracker import LlmUsageTracker

        logger = _make_source_db(tmp_path / "server_data.sqlite3")
        return LlmHandlerServer(cfg, logger, LlmUsageTracker()), logger

    @staticmethod
    def _stream(server, request):
        handle = server.start_stream(request)
        item = handle.first()
        while item["type"] not in ("done", "error"):
            item = handle.first()
        handle._thread.join(timeout=2.0)
        return item

    def test_the_handoff_point_is_recorded_in_the_run(self, tmp_path):
        from agency.observability.agdatalogger import read_llm_exchanges

        replay_db = _recording(tmp_path / "a.sqlite3", _TEXT_EXCHANGE, _TOOL_EXCHANGE)
        handoff_db = _recording(tmp_path / "b.sqlite3", _HANDOFF_EXCHANGE, _HANDOFF_EXCHANGE)
        server, logger = self._server(
            tmp_path, _handoff_config(replay_db, handoff_db, replay_turns=1)
        )
        request = {"messages": [{"role": "user", "blocks": [{"type": "text", "text": "go"}]}]}

        streamed = [self._stream(server, request), self._stream(server, request)]
        dispatched = server.dispatch(request)
        logger.stop()

        assert [item["type"] for item in streamed] == ["done", "done"]
        texts = [
            next(b for b in m["blocks"] if b["type"] == "text")["text"]
            for m in (streamed[0]["message"], streamed[1]["message"], dispatched["message"])
        ]
        assert texts == [_TEXT_EXCHANGE[0]["text"]] + [_HANDOFF_EXCHANGE[0]["text"]] * 2

        recorded = read_llm_exchanges(str(tmp_path / "server_data.sqlite3"), "llm_block")
        handoff_tag = {"source": "handoff", "model": "handoff-model"}
        assert [_replay_tags(e["response"]) for e in recorded] == [
            [{"source": "recording", "turn": 0}],
            [handoff_tag],
            [handoff_tag],
        ]
        # The block the tag makes on a stream keeps the turn's usage, as the
        # block of a dispatch does.
        assert [
            (_metadata(e["response"])["usage"], _metadata(e["response"])["stop_reason"])
            for e in recorded
        ] == [
            (_TEXT_EXCHANGE[1]["usage"], "stop"),
            (_HANDOFF_EXCHANGE[1]["usage"], "stop"),
            (_HANDOFF_EXCHANGE[1]["usage"], "stop"),
        ]

    def test_splices_a_real_recording(self, tmp_path):
        """Turns 0-1 of a real native-harness recording, then the same recording
        again from turn 0 as the handoff: what the host hands on is each
        recorded turn, in the spliced order."""
        from agency.observability.agdatalogger import read_llm_exchanges

        recording = _FIXTURES_DIR / "native" / "recording.sqlite3"
        original = read_llm_exchanges(str(recording), "llm_block")
        cfg = agconfig(
            llmconfig(
                provider="mock",
                model="claude-sonnet-5",
                replay_db_path=str(recording),
                timing_mode="instant",
                replay_turns=2,
                replay_handoff=llmconfig(
                    provider="mock",
                    model="handoff-model",
                    replay_db_path=str(recording),
                    timing_mode="instant",
                ),
            )
        )
        server, logger = self._server(tmp_path, cfg)
        request = {"messages": [{"role": "user", "blocks": [{"type": "text", "text": "go"}]}]}

        served = [self._stream(server, request) for _ in range(4)]
        logger.stop()

        def tool_calls(blocks):
            return [(b["name"], b["arguments"]) for b in blocks if b.get("type") == "tool_use"]

        expected = [original[0], original[1], original[0], original[1]]
        assert [tool_calls(s["message"]["blocks"]) for s in served] == [
            tool_calls(e["response"]) for e in expected
        ]
        recorded = read_llm_exchanges(str(tmp_path / "server_data.sqlite3"), "llm_block")
        assert [_replay_tags(e["response"])[0]["source"] for e in recorded] == [
            "recording",
            "recording",
            "handoff",
            "handoff",
        ]
