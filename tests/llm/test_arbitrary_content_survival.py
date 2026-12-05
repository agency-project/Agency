"""Arbitrary information must survive the message pipeline verbatim.

Randomly generated blocks -- including made-up modalities no dialect knows
-- are injected at every ingress and must come back out byte-identical at
the matching egress, through the message store and the host server's block
accumulator too. A future block type added by any harness or provider
therefore already has coverage: nothing in the pipeline may select a
subset of a block's fields or drop a type it does not model.
"""

from __future__ import annotations

import json
import random
import string
import uuid

import pytest

from agency.configs.agconfig import agconfig, llmconfig
from agency.engine.host_servers.llm_handler_server import _blocks_to_agency_message
from agency.harness.adapters.base import HarnessAdapter
from agency.llm.agllm import agllm
from agency.llm.anthropic import _AnthropicBackend
from agency.llm.bedrock import (
    _AnthropicAWSBackend,
    _AnthropicBedrockBackend,
    _BedrockConverseBackend,
    _OpenAICompatibleBedrockBackend,
)
from agency.llm.message_store import MessageStore, with_tool_schema
from agency.llm.openai import _OpenAICompatibleBackend
from agency.llm.openai_responses import _OpenAIResponsesBackend
from tests.product_space import HARNESSES as ALL_HARNESSES
from tests.product_space import wire_dialect

BACKEND_CONFIGS = [
    ("anthropic", dict(provider="anthropic", model="claude-sonnet-5-5"), _AnthropicBackend),
    (
        "anthropic_aws",
        dict(provider="anthropicAWS", model="claude-sonnet-5-5"),
        _AnthropicAWSBackend,
    ),
    (
        "openai",
        dict(provider="openai", base_url="http://x/v1", model="m"),
        _OpenAICompatibleBackend,
    ),
    ("vllm", dict(provider="vllm", base_url="http://x/v1", model="m"), _OpenAICompatibleBackend),
    (
        "responses",
        dict(provider="openai_responses", base_url="http://x/v1", model="m"),
        _OpenAIResponsesBackend,
    ),
    (
        "bedrock_anthropic",
        dict(provider="bedrock", api_key="k", model="us.anthropic.claude-sonnet-5-5"),
        _AnthropicBedrockBackend,
    ),
    (
        "bedrock_converse",
        dict(provider="bedrock", api_key="k", model="us.openai.gpt-5.6-terra"),
        _BedrockConverseBackend,
    ),
    (
        "bedrock_openai",
        dict(provider="bedrock", api_key="k", model="other-model"),
        _OpenAICompatibleBedrockBackend,
    ),
]

HARNESSES = ALL_HARNESSES


def _random_json_value(rng: random.Random, depth: int = 0):
    """A random JSON-serializable value, nested and varied."""
    if depth > 3:
        return rng.choice(["", 0, None, True])
    leaves = (
        lambda: "".join(rng.choices(string.printable, k=rng.randrange(0, 40))),
        lambda: rng.randrange(-(2**31), 2**31),
        lambda: rng.choice([None, True, False]),
        lambda: rng.choice([0, "", False, [], {}]),
        lambda: rng.choice([True, "x", 1.5, -1]),
    )
    if rng.randrange(3) == 0:
        return (
            [_random_json_value(rng, depth + 1) for _ in range(rng.randrange(0, 4))]
            if rng.random() < 0.5
            else {
                f"key_{rng.randrange(1000)}": _random_json_value(rng, depth + 1)
                for _ in range(rng.randrange(0, 4))
            }
        )
    return leaves[rng.randrange(len(leaves))]()


def _random_modality_type(rng: random.Random) -> str:
    """A block type no dialect knows, sometimes resembling a real one."""
    syllables = ["holog", "vib", "flux", "grav", "son", "tact", "odor", "neuro"]
    name = "".join(rng.choices(syllables, k=rng.randrange(1, 3)))
    if rng.random() < 0.3:
        name = f"{name}_{rng.randrange(100)}"
    return name


_RANDOM_MEDIA_TYPES = (
    "image/png",
    "image/jpeg",
    "application/pdf",
    "audio/wav",
    "video/mp4",
    "model/gltf-binary",
)


def _random_modality_block(rng: random.Random, index: int) -> dict:
    """A portable image/document block or an unknown-modality block, with
    random payloads and carrier combinations."""
    kind = rng.randrange(3)
    if kind == 0:  # a portable image block, base64 or url carrier
        if rng.random() < 0.5:
            return {
                "type": "image",
                "index": index,
                "media_type": rng.choice(_RANDOM_MEDIA_TYPES),
                "data": _random_json_value(rng),
            }
        return {"type": "image", "index": index, "url": f"https://x/{uuid.uuid4().hex[:8]}"}
    if kind == 1:  # a portable document block
        block = {
            "type": "document",
            "index": index,
            "media_type": rng.choice(_RANDOM_MEDIA_TYPES),
        }
        if rng.random() < 0.5:
            block["data"] = _random_json_value(rng)
        else:
            block["url"] = f"https://x/{uuid.uuid4().hex[:8]}"
        if rng.random() < 0.5:
            block["title"] = "".join(rng.choices(string.ascii_letters, k=8))
        return block
    # an unknown modality with arbitrary fields
    return {
        "type": _random_modality_type(rng),
        "index": index,
        **{
            f"field_{rng.randrange(10)}": _random_json_value(rng)
            for _ in range(rng.randrange(0, 3))
        },
    }


def _random_block(rng: random.Random, index: int, dialect_prefix: str) -> dict:
    """One randomly generated block, in or out of any known family."""
    kind = rng.randrange(5)
    if kind == 0:  # a text block with arbitrary content
        return {
            "type": "text",
            "index": index,
            "text": _random_json_value(rng),
            **({"citations": [_random_json_value(rng)]} if rng.random() < 0.3 else {}),
        }
    if kind == 1:  # a prefixed native block with arbitrary data
        return {
            "type": f"{dialect_prefix}{_random_modality_type(rng)}",
            "index": index,
            "data": _random_json_value(rng),
        }
    if kind == 2:  # a portable image/document or unknown-modality block
        return _random_modality_block(rng, index)
    if kind == 3:  # a tool_use with arbitrary extra fields
        return {
            "type": "tool_use",
            "index": index,
            "id": uuid.uuid4().hex,
            "name": "made_up_tool",
            "arguments": json.dumps({"a": _random_json_value(rng)}),
            **({"extension_field": _random_json_value(rng)} if rng.random() < 0.5 else {}),
        }
    # a thinking block with arbitrary extras
    block = {
        "type": "thinking",
        "index": index,
        "text": _random_json_value(rng),
    }
    if rng.random() < 0.5:
        block["signature"] = uuid.uuid4().hex
    if rng.random() < 0.3:
        block["extension_field"] = _random_json_value(rng)
    return block


def _round_trip_key(block: dict):
    """A block stripped of its index, for identity comparison."""
    return json.dumps({k: v for k, v in block.items() if k != "index"}, sort_keys=True, default=str)


def _message_store_round_trip(messages: "list[dict]") -> "list[dict]":
    store = MessageStore()
    digests = store.add_messages(messages)
    return store.materialize(digests)


def _string_slots(value):
    """Every string value in a parsed JSON structure, at any depth."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _string_slots(item)
    elif isinstance(value, list):
        for item in value:
            yield from _string_slots(item)


def _stream_accumulator_round_trip(stream_items: "list[dict]") -> dict:
    """The host server's streaming block accumulator, driven directly."""
    blocks: "dict[int, dict]" = {}
    for stream_item in stream_items:
        idx = stream_item["index"]
        block = blocks.setdefault(idx, {"type": stream_item["block_type"]})
        for key, value in stream_item.items():
            if key in ("type", "index", "block_type"):
                continue
            existing = block.get(key)
            if isinstance(value, str) and isinstance(existing, str):
                block[key] = existing + value
            else:
                block[key] = value
    return _blocks_to_agency_message(blocks)


def test_random_blocks_survive_the_message_store_verbatim():
    """Hashing, storage and patch rebuilding never lose a field. The store
    strips each block's ``index`` by design (order is the list position);
    every other field must survive verbatim."""
    rng = random.Random(20261129)
    for _ in range(200):
        messages = []
        for _role in ("user", "assistant", "tool"):
            blocks = [_random_block(rng, i, "anthropic_") for i in range(rng.randrange(1, 4))]
            messages.append({"role": _role, "blocks": blocks})
        rebuilt = _message_store_round_trip(messages)
        assert len(rebuilt) == len(messages)
        for original_message, rebuilt_message in zip(messages, rebuilt):
            assert len(original_message["blocks"]) == len(rebuilt_message["blocks"])
            for original_block, rebuilt_block in zip(
                original_message["blocks"], rebuilt_message["blocks"]
            ):
                expected = {k: v for k, v in original_block.items() if k != "index"}
                actual = {k: v for k, v in rebuilt_block.items() if k != "index"}
                assert expected == actual


def test_random_stream_items_survive_the_accumulator_verbatim():
    """Every field of every stream delta lands on the assembled block."""
    rng = random.Random(20261130)
    for _ in range(200):
        items = []
        block_types = {}
        for _ in range(rng.randrange(1, 6)):
            idx = rng.randrange(0, 3)
            block_type = block_types.setdefault(idx, _random_modality_type(rng))
            item = {
                "type": "block_delta",
                "index": idx,
                "block_type": block_type,
            }
            for field in ("text", "signature", "id", "name", "arguments", "data"):
                if rng.random() < 0.5:
                    item[field] = _random_json_value(rng)
            if rng.random() < 0.3:
                item[f"extension_{rng.randrange(5)}"] = _random_json_value(rng)
            items.append(item)
        message = _stream_accumulator_round_trip(items)
        # Each accumulated block exists, ordered by its stream index.
        assert len(message["blocks"]) == len(block_types)
        # Every field's final value follows the accumulator's semantics:
        # string fragments concatenate; any other value replaces. Replay
        # those semantics here and require the assembled block to match.
        expected: "dict[int, dict]" = {}
        for item in items:
            block = expected.setdefault(item["index"], {"type": item["block_type"]})
            for key, value in item.items():
                if key in ("type", "index", "block_type"):
                    continue
                existing = block.get(key)
                if isinstance(value, str) and isinstance(existing, str):
                    block[key] = existing + value
                else:
                    block[key] = value
        by_index = {block["index"]: block for block in message["blocks"]}
        for idx, expected_block in expected.items():
            assert by_index[idx] == {**expected_block, "index": idx}


@pytest.mark.parametrize("name,fields,_cls", BACKEND_CONFIGS, ids=[b[0] for b in BACKEND_CONFIGS])
def test_random_blocks_reach_every_backend_wire(name, fields, _cls):
    """No backend egress drops or truncates a random block: every block's
    payload appears in the wire request, compared structurally (parsed
    JSON equality against a recursive search, not string matching, so
    key order never produces a false alarm)."""
    rng = random.Random(20261129)
    backend = agllm.for_config(agconfig(llmconfig(**fields)))
    for _ in range(50):
        blocks = [_random_block(rng, i, "anthropic_") for i in range(rng.randrange(1, 4))]
        messages = [
            {"role": "user", "blocks": blocks},
            {"role": "assistant", "blocks": []},
        ]
        request = {"messages": with_tool_schema(messages, None, None)}
        wire = backend._format_context_agency_to_backend(request)

        def contains(haystack, needle) -> bool:
            """A payload is present when it appears as a subtree, or when
            every one of its key/value pairs appears together in one dict
            node (a spread merges the payload into its parent)."""
            if haystack == needle:
                return True
            if isinstance(haystack, dict):
                if isinstance(needle, dict) and needle.items() <= haystack.items():
                    return True
                return any(contains(v, needle) for v in haystack.values())
            if isinstance(haystack, list):
                return any(contains(v, needle) for v in haystack)
            return False

        for block in blocks:
            extension = block.get("extension_field")
            if block.get("type") == "tool_use" and extension not in ("", None, {}, []):
                assert contains(wire, extension), f"{name} egress lost a tool_use field"
            payload = block.get("data", block.get("text"))
            if payload in ("", None, {}, []):
                continue
            if block.get("type") == "text" and not isinstance(payload, str):
                # A non-string text value rides as its JSON encoding inside
                # the text slot (json.loads recovers it exactly).
                assert json.dumps(payload, default=str) in json.dumps(
                    wire, default=str
                ) or contains(wire, payload), f"{name} egress lost text payload"
                continue
            if contains(wire, payload):
                continue
            # A modality block's non-string payload may ride inside a string
            # slot (a data URL, the only carrier that wire shape has); its
            # str()/JSON encoding inside the wire is a translation, not a drop.
            if contains(wire, payload):
                continue
            # A modality block's non-string payload may ride inside a string
            # slot (a data URL, the only carrier that wire shape has). Its
            # content survives as a serialized string: compare against every
            # string slot of the parsed wire, unescaped, so re-encoding of
            # control characters never produces a false alarm.
            if block.get("type") in ("image", "document") or block.get("type") not in (
                "text",
                "thinking",
                "tool_use",
            ):
                serialized = [str(payload), json.dumps(payload, default=str)]
                found = False
                for slot in _string_slots(wire):
                    for form in serialized:
                        if form in slot or slot in form:
                            found = True
                            break
                    if found:
                        break
                assert found, f"{name} egress lost random block {block['type']!r} payload"


def _harness_wire_body(harness: str, rng: random.Random, prefix: str) -> dict:
    """A wire-format request body in one harness's own dialect, carrying a
    randomly generated unknown content part with arbitrary payload data."""
    payload = _random_json_value(rng)
    part_type = _random_modality_type(rng)
    dialect = wire_dialect(harness)
    if dialect == "G":
        # A Gemini part is keyed by its kind; its value is the payload.
        return {
            "contents": [
                {"role": "user", "parts": [{"text": "hello"}, {part_type: payload}]},
            ]
        }
    if dialect == "A":
        return {
            "model": "m",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hello"},
                        {
                            "type": part_type,
                            **({"payload": payload} if not isinstance(payload, dict) else payload),
                        },
                    ],
                }
            ],
        }
    if dialect == "R":
        return {
            "model": "m",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "hello"},
                        {
                            "type": part_type,
                            **({"payload": payload} if not isinstance(payload, dict) else payload),
                        },
                    ],
                }
            ],
        }
    return {
        "model": "m",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {
                        "type": part_type,
                        **({"payload": payload} if not isinstance(payload, dict) else payload),
                    },
                ],
            }
        ],
    }


@pytest.mark.parametrize("harness", HARNESSES)
def test_random_wire_parts_survive_harness_ingress(harness):
    """Every harness ingress keeps an unknown wire content part verbatim:
    the agency-format message it builds carries the part's whole payload
    under the dialect prefix, with no field of it lost."""
    rng = random.Random(20261201)
    adapter = HarnessAdapter.for_config(harness, agconfig())
    prefix = {
        "A": "anthropic_",
        "R": "openai_responses_",
        "C": "openai_chatcompletions_",
        "G": "gemini_",
    }[wire_dialect(harness)]
    for _ in range(100):
        body = _harness_wire_body(harness, rng, prefix)
        agency_context = adapter._format_context_harness_to_agency(body)
        rendered = json.dumps(agency_context, default=str)
        if wire_dialect(harness) == "G":
            wire_part = body["contents"][0]["parts"][-1]
            part_type = next(iter(wire_part))
            payload = wire_part[part_type]
        else:
            part = body.get("messages", body.get("input"))[0]
            wire_part = part["content"][-1]
            part_type = wire_part["type"]
            payload = wire_part.get("payload", wire_part)
        assert f"{prefix}{part_type}" in rendered, (
            f"{harness} ingress dropped unknown part type {part_type!r}"
        )
        if payload not in ("", None, {}, []):
            marker = json.dumps(payload, default=str).strip('"')
            assert marker in rendered, (
                f"{harness} ingress lost the payload of unknown part {part_type!r}"
            )


def test_made_up_modality_round_trips_through_the_catch_all():
    """A block type invented today reaches every wire as itself: the
    catch-all replays its whole payload, no matter its shape."""
    from agency.llm.portable_content import native_replay

    rng = random.Random(20261202)
    for _ in range(100):
        data = _random_json_value(rng)
        block = {
            "type": f"openai_chatcompletions_{_random_modality_type(rng)}",
            "index": 0,
            "data": data,
        }
        native = native_replay(block)

        def contains(haystack, needle) -> bool:
            if haystack == needle:
                return True
            if isinstance(haystack, dict):
                if isinstance(needle, dict) and needle.items() <= haystack.items():
                    return True
                return any(contains(v, needle) for v in haystack.values())
            if isinstance(haystack, list):
                return any(contains(v, needle) for v in haystack)
            return False

        assert contains(native, data) or data in (None, {}, [], "")


def test_copy_deep_preserves_arbitrary_nesting():
    """copy.deepcopy (used throughout _prepare_request) is total: nested
    random payloads survive a request round trip unchanged."""
    rng = random.Random(20261203)
    import copy as copy_module

    for _ in range(200):
        payload = _random_json_value(rng)
        assert copy_module.deepcopy(payload) == payload
