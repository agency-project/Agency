"""agMockBackend — replays a previously-recorded agent execution instead of
calling a real model.

Loads the `llm_block`-finalized exchanges from another agent's own
agDataLogger sqlite db (`agdatalogger.py`'s `exchanges`/`exchange_chain`/
`message_block_lookup` tables) and replays them back, one exchange per
`dispatch()`/`dispatch_stream()` call, in the order they were originally
recorded. Matching is purely positional -- the Nth call this backend
receives replays the Nth successful exchange in the source db -- since
`call_label` (a fresh uuid per HTTP attempt, see
`llm_handler_server.py`) has no stable meaning across two different runs and
can't be used to correlate "the same logical call".

Only `llm_block`-type exchanges (successful completions) are replayed;
`llm_stream_error`/`llm_stream_cancelled` groups in the source db are
skipped. Reproducing the original failure/retry sequence is out of scope.

Each exchange's *prompt* chain (its recorded request -- messages, resent
history, tool schemas, ...) is never read here at all: `_load_replay_exchanges`
only pulls each exchange's *response* chain, since that's the only thing this
backend needs to stand in for -- what the model actually said. There's no
role-based filtering to separate "what the model said" from "what was sent
to it" the way an earlier version of this file needed, because the data
logger already keeps those as two independent chains per exchange (see
`agdatalogger.reconstruct_llm_exchanges`).

Does not subclass `agllm` -- `LlmHandlerServer` only ever calls `.model`,
`.dispatch()`, `.dispatch_stream()`, and `.fetch_context_limit()` on a
backend (see the plain `_RecordingBackend` test double in
`test_llm_handler_server.py`), so there's no need for the real backends'
`_call_backend*`/`_format_*` machinery here.
"""

from __future__ import annotations

import copy
import math
import random
import threading
import time
from typing import TYPE_CHECKING, Callable, Iterator

from ..configs.agconfig import llmconfig
from ..observability.agdatalogger import read_llm_exchanges

if TYPE_CHECKING:
    from ..configs.agconfig import agconfig as agconfig_cls

_METADATA_BLOCK_INDEX = 2**31 - 1
_CHUNKS_PER_BLOCK = 4


def _load_replay_exchanges(db_path: str) -> "list[list[dict]]":
    """Read every finalized `llm_block` exchange's *response* chain from
    *db_path*, in the order they were recorded. The prompt chain each
    exchange also carries in the source db is never read -- this backend
    only ever needs to reproduce what the model said."""
    exchanges = read_llm_exchanges(db_path, exchange_type="llm_block")
    # A reply streams its content blocks in order, then its metadata block.
    for exchange in exchanges:
        content = [b for b in exchange["response"] if b.get("type") != "metadata"]
        for position, block in enumerate(content):
            block.setdefault("index", position)
        for block in exchange["response"]:
            block.setdefault("index", _METADATA_BLOCK_INDEX)
    return [exchange["response"] for exchange in exchanges]


def _split_text(text: str, chunk_count: int) -> "list[str]":
    """Split *text* into up to *chunk_count* pieces, re-concatenable
    verbatim (each piece after the first carries its own leading space)."""
    words = text.split(" ")
    if len(words) <= 1 or chunk_count <= 1:
        return [text]
    chunk_count = min(chunk_count, len(words))
    size = math.ceil(len(words) / chunk_count)
    pieces = []
    for i in range(0, len(words), size):
        piece = " ".join(words[i : i + size])
        pieces.append(piece if not pieces else " " + piece)
    return pieces


def _split_block_into_chunks(block: dict) -> "list[dict]":
    """Re-fragment one already-merged block back into synthetic
    `block_delta`-shaped pieces, so the real merge loop in
    `llm_handler_server.py`'s `_run_stream_producer` reconstructs it exactly
    the way it would a real backend's stream -- this mock never needs to
    duplicate that merge logic."""
    block_type = block.get("type")
    if block_type in ("text", "thinking"):
        text = block.get("text") or ""
        chunks = [{"text": piece} for piece in _split_text(text, _CHUNKS_PER_BLOCK)] or [
            {"text": ""}
        ]
        if block_type == "thinking" and block.get("signature"):
            chunks.append({"signature": block["signature"]})
        return chunks
    if block_type == "tool_use":
        chunks = [{"id": block.get("id", ""), "name": block.get("name", "")}]
        arguments = block.get("arguments") or ""
        if arguments:
            chunks.extend(
                {"arguments": piece} for piece in _split_text(arguments, _CHUNKS_PER_BLOCK)
            )
        return chunks
    # citations-only deltas, provider-native/unknown block types: replay
    # whole, rather than guess at a splitting scheme for a shape we don't
    # specifically understand.
    return [{k: v for k, v in block.items() if k not in ("type", "index", "ts_start", "ts_end")}]


def exact_replay_timing(exchange: dict, chunk_counts: "list[int]") -> "Iterator[float]":
    """First delay = the exchange's recorded TTFT; each block's own recorded
    duration (`ts_end - ts_start`, both persisted by `_tag_metadata_block`'s
    caller in `llm_handler_server.py`) is split evenly across that block's
    synthetic chunks. Exact at the aggregate (TTFT, per-block duration)
    level; intra-block per-chunk cadence is an even-split approximation,
    since true per-fragment arrival timestamps aren't persisted."""
    metadata = exchange["metadata"]
    ttft_s = (metadata.get("ttft_ms") or 0) / 1000
    yield ttft_s
    content_blocks = exchange["blocks"]
    for block, chunk_count in zip(content_blocks, chunk_counts):
        duration = max(0.0, (block.get("ts_end", 0) or 0) - (block.get("ts_start", 0) or 0))
        per_chunk = duration / chunk_count if chunk_count else 0.0
        for _ in range(chunk_count):
            yield per_chunk


def instant_timing(exchange: dict, chunk_counts: "list[int]") -> "Iterator[float]":
    del exchange
    for _ in range(sum(chunk_counts) + 1):
        yield 0.0


def constant_timing(ttft_s: float, tpot_s: float) -> "Callable[[dict, list[int]], Iterator[float]]":
    """Factory: a fixed TTFT before the first chunk, then a fixed delay
    before every chunk after ("time per output token" -- a chunk stands in
    for a token at this replay's re-fragmentation granularity, same
    approximation `poisson_timing`'s `rate_hz` already makes)."""

    def _timing_fn(exchange: dict, chunk_counts: "list[int]") -> "Iterator[float]":
        del exchange
        yield ttft_s
        for _ in range(sum(chunk_counts)):
            yield tpot_s

    return _timing_fn


def poisson_timing(
    rate_hz: float, ttft_mean_s: float = 0.3, seed: "int | None" = None
) -> "Callable[[dict, list[int]], Iterator[float]]":
    """Factory: returns a timing_fn sampling inter-chunk delays from an
    exponential distribution (Poisson arrival process) at *rate_hz*, with a
    separately-parameterized mean TTFT."""
    rng = random.Random(seed)

    def _timing_fn(exchange: dict, chunk_counts: "list[int]") -> "Iterator[float]":
        del exchange
        yield rng.expovariate(1 / ttft_mean_s) if ttft_mean_s > 0 else 0.0
        for _ in range(sum(chunk_counts)):
            yield rng.expovariate(rate_hz) if rate_hz > 0 else 0.0

    return _timing_fn


_BUILTIN_TIMING_MODES: "dict[str, Callable]" = {
    "exact": exact_replay_timing,
    "instant": instant_timing,
}


class _MockBackend:
    """Backend selected by `provider="mock"`. Holds the given agconfig
    directly (not a clone -- so `agconfig.llm.timing_fn = ...`/
    `agconfig.llm.timing_mode = ...` mutations made after construction take
    effect on the next call).

    Replay state (the loaded exchange list and the position within it) is
    per-instance: reconstructing the backend (e.g. a later `change_config()`
    call on the same `LlmHandlerServer`) starts replay over from the
    beginning. Not addressed here -- out of scope for the deterministic
    single-run-replay use case this backend targets. Each skill run builds
    its own backend, so each one starts the replay over.

    With `replay_handoff` set, only the first `replay_turns` recorded turns
    are replayed (all of them when `replay_turns` is None); every later call
    goes to the backend `agllm.for_config` builds from `replay_handoff`, any
    provider, `mock` included, which splices two recordings. Each response's
    metadata block then gets one `data` fragment saying where it came from
    -- `{"replay": {"source": "recording", "turn": i}}` for the i-th
    recorded turn (from 0), `{"replay": {"source": "handoff", "model":
    ...}}` after the handoff -- so the handoff point is in the new run's own
    data. Turns are counted one per call, in call order, and a call takes
    the turn it counted, also when calls are concurrent. A call the host
    re-asks (an unusable or cut-off response) replays the next recorded
    turn. The response policy (`unusable_response_retries`,
    `truncation_retries`, ...) is this config's; the handoff config chooses
    only the backend that answers. Without `context_limit` here, the window
    the harness is told is the handoff backend's."""

    def __init__(self, agconfig: "agconfig_cls") -> None:
        self.agconfig = agconfig
        self._exchanges: "list[list[dict]] | None" = None
        self._next_index = 0
        self._validate_config()
        self._start_handoff()

    def change_config(self, agconfig: "agconfig_cls") -> None:
        """Replace the held agconfig (not cloned -- see class docstring) and
        re-validate it, then restart replay from the beginning."""
        self.agconfig = agconfig
        self._exchanges = None
        self._next_index = 0
        self._validate_config()
        self._start_handoff()

    def _start_handoff(self) -> None:
        """Build the `replay_handoff` backend and a fresh replay position, or
        neither without `replay_handoff`."""
        self._handoff = None
        self._position: "_ReplayPosition | None" = None
        if self.agconfig.llm.replay_handoff is not None:
            from .agllm import agllm  # imported here: `.agllm` imports this module

            self._handoff = agllm.for_config(_handoff_agconfig(self.agconfig))
            self._position = _ReplayPosition()

    def _validate_config(self) -> None:
        if self.agconfig.llm.replay_turns is not None and self.agconfig.llm.replay_handoff is None:
            raise ValueError(
                "mock LLM backend: replay_turns needs replay_handoff, the llmconfig "
                "that answers after the replayed turns"
            )
        if not self.agconfig.llm.replay_db_path:
            raise ValueError(
                "mock LLM backend: replay_db_path is not set -- point it at the "
                "source agent's own <agname>_data.sqlite3 (agconfig(llmconfig("
                "provider='mock', replay_db_path=...)))"
            )
        handoff = self.agconfig.llm.replay_handoff
        if handoff is not None and not isinstance(handoff, llmconfig):
            raise TypeError(
                f"mock LLM backend: replay_handoff is an llmconfig, not {type(handoff).__name__}"
            )
        turns = self.agconfig.llm.replay_turns
        if turns is not None and (
            isinstance(turns, bool) or not isinstance(turns, int) or turns < 0
        ):
            raise ValueError(
                f"mock LLM backend: replay_turns is None or an int >= 0, not {turns!r}"
            )

    @property
    def model(self) -> str:
        if self._handed_off():
            return self._handoff.model
        return self.agconfig.llm.model

    def _ensure_loaded(self) -> "list[list[dict]]":
        if self._exchanges is None:
            self._exchanges = _load_replay_exchanges(self.agconfig.llm.replay_db_path)
        return self._exchanges

    def _next_exchange(self) -> "list[dict]":
        exchanges = self._ensure_loaded()
        if self._next_index >= len(exchanges):
            raise RuntimeError(
                f"mock LLM backend: replay exhausted after {self._next_index} exchange(s) "
                f"from {self.agconfig.llm.replay_db_path!r}"
            )
        blocks = exchanges[self._next_index]
        self._next_index += 1
        return blocks

    def _take_exchange(self, turn: "int | None") -> "list[dict]":
        """The recorded turn a handoff replay counted for this call, or the
        next one in call order without a handoff."""
        if turn is None:
            return self._next_exchange()
        return self._ensure_loaded()[turn]

    def _replay_limit(self) -> int:
        """The number of turns to replay before the handoff. Called with the
        position lock held."""
        position = self._position
        if position.limit is None:
            turns = self.agconfig.llm.replay_turns
            if turns == 0:
                position.limit = 0
            else:
                recorded = len(self._ensure_loaded())
                if turns is not None and turns > recorded:
                    raise ValueError(
                        f"mock LLM backend: replay_turns={turns} but "
                        f"{self.agconfig.llm.replay_db_path!r} holds {recorded} recorded "
                        "turn(s)"
                    )
                position.limit = recorded if turns is None else turns
        return position.limit

    def _claim_replay_turn(self) -> "int | None":
        """The recorded turn this call replays, or None once replay is over."""
        position = self._position
        with position.lock:
            if position.replayed >= self._replay_limit():
                return None
            position.replayed += 1
            return position.replayed - 1

    def _handed_off(self) -> bool:
        if self._handoff is None:
            return False
        if self.agconfig.llm.replay_turns == 0:
            return True
        position = self._position
        with position.lock:
            return position.limit is not None and position.replayed >= position.limit

    def _handoff_fragment(self) -> dict:
        return {"replay": {"source": "handoff", "model": self._handoff.model or ""}}

    def _resolve_timing_fn(self) -> "Callable[[dict, list[int]], Iterator[float]]":
        if self.agconfig.llm.timing_fn is not None:
            return self.agconfig.llm.timing_fn
        if self.agconfig.llm.timing_mode == "poisson":
            return poisson_timing(
                self.agconfig.llm.poisson_rate_hz,
                self.agconfig.llm.poisson_ttft_mean_s,
                self.agconfig.llm.poisson_seed,
            )
        if self.agconfig.llm.timing_mode == "constant":
            return constant_timing(
                self.agconfig.llm.constant_ttft_s, self.agconfig.llm.constant_tpot_s
            )
        return _BUILTIN_TIMING_MODES.get(self.agconfig.llm.timing_mode, exact_replay_timing)

    def fetch_context_limit(self) -> int:
        if self.agconfig.llm.context_limit is None and self._handoff is not None:
            return self._handoff.fetch_context_limit()
        return (
            int(self.agconfig.llm.context_limit)
            if self.agconfig.llm.context_limit is not None
            else 200_000
        )

    def output_token_cap(self) -> int:
        """The handoff backend's output limit; a replayed turn has none, so
        without a handoff it is this config's, as `agllm` computes it."""
        if self._handoff is not None:
            return self._handoff.output_token_cap()
        llm = self.agconfig.llm
        return int(llm.max_completion_tokens or llm.max_tokens or llm.default_max_tokens)

    def with_output_token_cap(self, tokens: int) -> "_MockBackend":
        """For a re-ask after a cut-off response. Replay ignores the limit, so
        without a handoff this is the same backend, and the re-ask is the
        next recorded turn. With one, a copy that shares the replay position
        and holds the handoff backend with the raised limit."""
        if self._handoff is None:
            return self
        output = copy.copy(self)
        output._handoff = self._handoff.with_output_token_cap(tokens)
        return output

    def dispatch(self, request: dict) -> dict:
        turn = None
        if self._handoff is not None:
            turn = self._claim_replay_turn()
            if turn is None:
                return _tag_response(self._handoff.dispatch(request), self._handoff_fragment())
        self._before_dispatch(request)
        blocks = copy.deepcopy(self._take_exchange(turn))
        metadata = next((b for b in blocks if b.get("type") == "metadata"), {})
        result = {
            "message": {"role": "assistant", "blocks": blocks},
            "usage": metadata.get("usage"),
            "stop_reason": metadata.get("stop_reason"),
        }
        return result if turn is None else _tag_response(result, _recording_fragment(turn))

    def dispatch_stream(self, request: dict, on_client=None) -> "Iterator[dict]":
        # A generator, so a turn is counted and taken at the first read.
        if self._handoff is None:
            yield from self._replay_stream(request, None)
            return
        turn = self._claim_replay_turn()
        if turn is None:
            yield from _tag_stream(
                self._handoff.dispatch_stream(request, on_client=on_client),
                self._handoff_fragment(),
            )
        else:
            yield from _tag_stream(self._replay_stream(request, turn), _recording_fragment(turn))

    def _replay_stream(self, request: dict, turn: "int | None") -> "Iterator[dict]":
        self._before_dispatch(request)
        blocks = copy.deepcopy(self._take_exchange(turn))
        metadata = next((b for b in blocks if b.get("type") == "metadata"), {})
        content_blocks = [b for b in blocks if b.get("type") != "metadata"]

        per_block_chunks = [_split_block_into_chunks(block) for block in content_blocks]
        chunk_counts = [len(chunks) for chunks in per_block_chunks]
        delays = self._resolve_timing_fn()(
            {"blocks": content_blocks, "metadata": metadata}, chunk_counts
        )

        for block, chunks in zip(content_blocks, per_block_chunks):
            for chunk in chunks:
                delay = next(delays, 0.0)
                if delay:
                    time.sleep(delay)
                yield {
                    "type": "block_delta",
                    "index": block.get("index", _METADATA_BLOCK_INDEX),
                    "block_type": block.get("type"),
                    **chunk,
                }
        yield {
            "type": "usage",
            "usage": metadata.get("usage"),
            "stop_reason": metadata.get("stop_reason"),
        }

    def _before_dispatch(self, request: dict) -> None:
        hook = self.agconfig.llm.replay_dispatch_hook
        if hook is not None:
            # Hooks control timing and inspect a snapshot, never rewrite the
            # request used by the execution stack or the positional replay.
            hook(copy.deepcopy(request))


def _handoff_agconfig(agconfig: "agconfig_cls") -> "agconfig_cls":
    """*agconfig* with its llm namespace replaced by its `replay_handoff`."""
    config = agconfig.clone()
    config.llm = agconfig.llm.replay_handoff.clone()
    return config


def _is_replay_fragment(fragment) -> bool:
    return isinstance(fragment, dict) and set(fragment) == {"replay"}


def _tag_response(result: dict, fragment: dict) -> dict:
    """Append *fragment* to the `data` fragments of *result*'s metadata block,
    adding the block if the response has none. A fragment left by an earlier
    handoff run (the recording being replayed was made by one) is replaced,
    so every exchange carries exactly one."""
    blocks = result["message"].setdefault("blocks", [])
    metadata = next((b for b in blocks if b.get("type") == "metadata"), None)
    if metadata is None:
        metadata = {"type": "metadata", "index": _METADATA_BLOCK_INDEX}
        blocks.append(metadata)
    data = metadata.get("data")
    fragments = data if isinstance(data, list) else ([] if data is None else [data])
    metadata["data"] = [f for f in fragments if not _is_replay_fragment(f)] + [fragment]
    return result


def _tag_stream(items: "Iterator[dict]", fragment: dict) -> "Iterator[dict]":
    """Yield *items* with *fragment* as a metadata fragment. It goes out with
    the first item, the way `agllm.dispatch_stream` sends response ids: never
    before an item exists, so time to first item keeps its meaning and an
    empty stream stays empty.

    A stream with no metadata of its own (`_MockBackend`'s) would have no
    metadata block without the tag, and the host takes a block's usage from
    the block itself. So the block the tag makes also gets the stream's
    usage and stop reason, as `_MockBackend.dispatch`'s block has them."""
    metadata = {"type": "block_delta", "index": _METADATA_BLOCK_INDEX, "block_type": "metadata"}
    has_own_metadata = False
    try:
        for item in items:
            if fragment is not None:
                yield {**metadata, "data": fragment}
                fragment = None
            if item.get("block_type") == "metadata":
                has_own_metadata = True
            elif item.get("type") == "usage" and not has_own_metadata:
                yield {
                    **metadata,
                    "usage": item.get("usage"),
                    "stop_reason": item.get("stop_reason"),
                }
            yield item
    finally:
        close = getattr(items, "close", None)
        if close is not None:
            close()


class _ReplayPosition:
    """How far a handoff replay has got, shared by a `_MockBackend` and the
    copies `with_output_token_cap` makes of it."""

    __slots__ = ("lock", "replayed", "limit")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.replayed = 0
        self.limit: "int | None" = None


def _recording_fragment(turn: int) -> dict:
    return {"replay": {"source": "recording", "turn": turn}}
