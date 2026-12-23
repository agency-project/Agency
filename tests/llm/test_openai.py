"""Tests for the OpenAI(-compatible) LLM backend (agency.llm.openai)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from agency.llm.message_store import with_tool_schema
from agency.configs.agconfig import agconfig, llmconfig
from agency.llm.openai import _OpenAICompatibleBackend


def _cfg(**fields) -> agconfig:
    """Test helper: build an agconfig with the given llmconfig fields.
    Defaults base_url since _OpenAICompatibleBackend now requires one
    explicitly -- most tests here exercise formatting logic that doesn't
    care about its actual value."""
    fields.setdefault("base_url", "http://x/v1")
    return agconfig(llmconfig(**fields))


def _ev(**kwargs):
    return SimpleNamespace(**kwargs)


class _SdkObj(SimpleNamespace):
    def model_dump(self):
        return dict(self.__dict__)


def _metadata_block(raw, *, index, stop_reason, usage=None):
    # The metadata block's data is the fully serialized raw result: plain
    # objects (test namespaces, older SDK shapes) convert to dicts too, so
    # the payload always survives JSON transport.
    from agency.llm.openai import _serialize_sdk_object

    return {
        "type": "metadata",
        "index": index,
        "usage": usage,
        "stop_reason": stop_reason,
        "data": _serialize_sdk_object(raw),
    }


class TestOpenAICompatibleBackend:
    def test_make_client_passes_config_through(self):
        backend = _OpenAICompatibleBackend(_cfg(api_key="k", base_url="http://x/v1"))
        with patch("agency.llm.openai.openai.OpenAI") as MockCls:
            backend.make_client(httpx.Timeout(5.0))
        MockCls.assert_called_once_with(
            api_key="k", base_url="http://x/v1", timeout=httpx.Timeout(5.0), max_retries=2
        )

    def test_make_client_defaults_api_key_to_empty(self):
        backend = _OpenAICompatibleBackend(_cfg(base_url="http://x/v1"))
        with patch("agency.llm.openai.openai.OpenAI") as MockCls:
            backend.make_client(httpx.Timeout(5.0))
        MockCls.assert_called_once_with(
            api_key="EMPTY", base_url="http://x/v1", timeout=httpx.Timeout(5.0), max_retries=2
        )

    def test_tokenize_url_strips_v1_suffix(self):
        backend = _OpenAICompatibleBackend(_cfg(base_url="http://x:8000/v1"))
        assert backend.tokenize_url() == "http://x:8000"

    def test_tokenize_url_strips_trailing_slash(self):
        backend = _OpenAICompatibleBackend(_cfg(base_url="http://x:8000/v1/"))
        assert backend.tokenize_url() == "http://x:8000"

    def test_construction_without_base_url_raises_value_error(self):
        with pytest.raises(ValueError, match="requires an explicit base_url"):
            _OpenAICompatibleBackend(agconfig(llmconfig(model="m")))

    def test_tokenize_url_preserves_non_v1_path(self):
        backend = _OpenAICompatibleBackend(_cfg(base_url="http://x:8000/custom"))
        assert backend.tokenize_url() == "http://x:8000/custom"


class TestFormatContextAgencyToBackend:
    def test_metadata_only_assistant_message_uses_empty_string_content(self):
        backend = _OpenAICompatibleBackend(_cfg(model="m"))
        kwargs = backend._format_context_agency_to_backend(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "blocks": [{"type": "metadata", "data": {"source": "responses"}}],
                    }
                ]
            }
        )
        assert kwargs["messages"] == [{"role": "assistant", "content": ""}]

    def test_recognized_string_tool_choice_passed_through(self):
        backend = _OpenAICompatibleBackend(_cfg(model="m"))
        kwargs = backend._format_context_agency_to_backend(
            {
                "messages": with_tool_schema(
                    [],
                    [{"type": "function", "function": {"name": "get_weather"}}],
                    "required",
                )
            }
        )
        assert kwargs["tool_choice"] == "required"

    def test_recognized_function_tool_choice_passed_through(self):
        backend = _OpenAICompatibleBackend(_cfg(model="m"))
        tool_choice = {"type": "function", "function": {"name": "get_weather"}}
        kwargs = backend._format_context_agency_to_backend(
            {
                "messages": with_tool_schema(
                    [],
                    [{"type": "function", "function": {"name": "get_weather"}}],
                    tool_choice,
                )
            }
        )
        assert kwargs["tool_choice"] == tool_choice

    def test_tool_choice_without_tools_is_dropped(self):
        backend = _OpenAICompatibleBackend(_cfg(model="m"))
        kwargs = backend._format_context_agency_to_backend(
            {"messages": with_tool_schema([], tool_choice="auto")}
        )
        assert "tool_choice" not in kwargs

    def test_foreign_origin_tool_choice_dropped(self):
        backend = _OpenAICompatibleBackend(_cfg(model="m"))
        tool_choice = {"type": "openai_responses_file_search", "data": {"type": "file_search"}}
        kwargs = backend._format_context_agency_to_backend(
            {"messages": with_tool_schema([], tool_choice=tool_choice)}
        )
        assert "tool_choice" not in kwargs

    def test_no_tool_choice_omits_kwarg(self):
        backend = _OpenAICompatibleBackend(_cfg(model="m"))
        kwargs = backend._format_context_agency_to_backend({"messages": []})
        assert "tool_choice" not in kwargs


class TestFormatContextBackendToAgency:
    def _raw(self, message, finish_reason="stop"):
        choice = _ev(message=message, finish_reason=finish_reason)
        return _ev(choices=[choice], usage=None)

    def test_extracts_text_block(self):
        raw = self._raw(_SdkObj(content="hello"))
        result = _OpenAICompatibleBackend(_cfg())._format_context_backend_to_agency(raw)
        assert result["message"]["blocks"] == [
            {"type": "text", "index": 0, "text": "hello"},
            _metadata_block(raw, index=1, stop_reason="stop"),
        ]

    def test_legacy_function_call_becomes_tool_use(self):
        raw = self._raw(
            _SdkObj(content=None, function_call=_ev(name="get_weather", arguments="{}"))
        )
        result = _OpenAICompatibleBackend(_cfg())._format_context_backend_to_agency(raw)
        assert result["message"]["blocks"] == [
            {"type": "tool_use", "index": 0, "id": "", "name": "get_weather", "arguments": "{}"},
            _metadata_block(raw, index=1, stop_reason="stop"),
        ]

    def test_refusal_field_preserved_with_named_type(self):
        raw = self._raw(_SdkObj(content=None, refusal="I can't help with that"))
        result = _OpenAICompatibleBackend(_cfg())._format_context_backend_to_agency(raw)
        assert result["message"]["blocks"] == [
            {
                "type": "openai_chatcompletions_refusal",
                "index": 0,
                "data": "I can't help with that",
            },
            _metadata_block(raw, index=1, stop_reason="stop"),
        ]

    def test_annotations_and_audio_both_preserved(self):
        raw = self._raw(
            _SdkObj(
                content="see sources",
                annotations=[{"type": "url_citation", "url": "http://x"}],
                audio={"id": "a1", "data": "base64..."},
            )
        )
        result = _OpenAICompatibleBackend(_cfg())._format_context_backend_to_agency(raw)
        types = {
            b["type"]
            for b in result["message"]["blocks"]
            if b["type"].startswith("openai_chatcompletions_")
        }
        assert types == {"openai_chatcompletions_annotations", "openai_chatcompletions_audio"}

    def test_message_without_model_dump_only_gets_known_fields(self):
        raw = self._raw(_ev(content="hi", tool_calls=None, reasoning_content=None))
        result = _OpenAICompatibleBackend(_cfg())._format_context_backend_to_agency(raw)
        assert result["message"]["blocks"] == [
            {"type": "text", "index": 0, "text": "hi"},
            _metadata_block(raw, index=1, stop_reason="stop"),
        ]


class TestFormatStreamToAgency:
    def test_unrecognized_delta_field_streamed_with_named_type(self):
        chunk = _ev(
            usage=None,
            choices=[_ev(delta=_SdkObj(content=None, refusal="no"), finish_reason="stop")],
        )
        items = list(_OpenAICompatibleBackend(_cfg())._format_stream_to_agency(iter([chunk])))
        unknown_items = [
            i for i in items if i.get("block_type") == "openai_chatcompletions_refusal"
        ]
        assert len(unknown_items) == 1
        assert unknown_items[0]["data"] == "no"

    def test_repeated_unrecognized_field_reuses_same_index(self):
        chunks = [
            _ev(
                usage=None,
                choices=[_ev(delta=_SdkObj(content=None, refusal="a"), finish_reason=None)],
            ),
            _ev(
                usage=None,
                choices=[_ev(delta=_SdkObj(content=None, refusal="b"), finish_reason="stop")],
            ),
        ]
        items = list(_OpenAICompatibleBackend(_cfg())._format_stream_to_agency(iter(chunks)))
        unknown_items = [
            i for i in items if i.get("block_type") == "openai_chatcompletions_refusal"
        ]
        assert len(unknown_items) == 2
        assert unknown_items[0]["index"] == unknown_items[1]["index"]


def _tool_call_chunk(
    *, index, id, name="write_file", arguments="{}", finish_reason=None, **extra_fields
):
    function = _ev(name=name, arguments=arguments)
    tool_call = _ev(index=index, id=id, function=function, **extra_fields)
    delta = _SdkObj(content=None, tool_calls=[tool_call])
    return _ev(usage=None, choices=[_ev(delta=delta, finish_reason=finish_reason)])


class TestStreamedToolCallsWithoutAnIndex:
    @staticmethod
    def _tool_items(chunks):
        items = list(_OpenAICompatibleBackend(_cfg())._format_stream_to_agency(iter(chunks)))
        return [i for i in items if i.get("block_type") == "tool_use"]

    def test_a_call_with_no_index_gets_an_integer_index(self):
        items = self._tool_items([_tool_call_chunk(index=None, id="call_a", finish_reason="stop")])
        assert [i["index"] for i in items] == [0]

    def test_whole_calls_each_with_an_id_and_no_index_get_separate_blocks(self):
        items = self._tool_items(
            [
                _tool_call_chunk(index=None, id="call_a"),
                _tool_call_chunk(index=None, id="call_b", finish_reason="stop"),
            ]
        )
        assert [i["id"] for i in items] == ["call_a", "call_b"]
        assert [i["index"] for i in items] == [0, 1]

    def test_a_fragment_with_no_id_and_no_index_continues_the_previous_call(self):
        items = self._tool_items(
            [
                _tool_call_chunk(index=None, id="call_a", arguments='{"path"'),
                _tool_call_chunk(
                    index=None, id=None, name=None, arguments=': "/a"}', finish_reason="stop"
                ),
            ]
        )
        assert items[0]["index"] == items[1]["index"]

    def test_a_call_with_an_index_keeps_it(self):
        items = self._tool_items([_tool_call_chunk(index=3, id="call_a", finish_reason="stop")])
        assert [i["index"] for i in items] == [3]


_SIGNATURE_FIELDS = {"google": {"thought_signature": "c2lnbmVk"}}


class TestToolCallFieldsBeyondTheBlockSlotsAreKept:
    """A provider may attach state to a tool call that must come back with it
    (Gemini's thought signature): every tool call field rides on the block."""

    def test_a_streamed_tool_call_keeps_its_extra_fields(self):
        chunk = _tool_call_chunk(
            index=0, id="call_a", finish_reason="stop", extra_content=_SIGNATURE_FIELDS
        )
        items = list(_OpenAICompatibleBackend(_cfg())._format_stream_to_agency(iter([chunk])))
        (item,) = [i for i in items if i.get("block_type") == "tool_use"]
        assert item["extra_content"] == _SIGNATURE_FIELDS

    def test_a_null_tool_call_field_is_not_carried(self):
        chunk = _tool_call_chunk(index=0, id="call_a", finish_reason="stop", extra_content=None)
        items = list(_OpenAICompatibleBackend(_cfg())._format_stream_to_agency(iter([chunk])))
        (item,) = [i for i in items if i.get("block_type") == "tool_use"]
        assert "extra_content" not in item

    def test_a_whole_response_tool_call_keeps_its_extra_fields(self):
        function = _ev(name="write_file", arguments="{}")
        tool_call = _ev(id="call_a", function=function, extra_content=_SIGNATURE_FIELDS)
        message = _SdkObj(content=None, tool_calls=[tool_call])
        raw = _ev(usage=None, choices=[_ev(message=message, finish_reason="tool_calls")])
        result = _OpenAICompatibleBackend(_cfg())._format_context_backend_to_agency(raw)
        (block,) = [b for b in result["message"]["blocks"] if b["type"] == "tool_use"]
        assert block["extra_content"] == _SIGNATURE_FIELDS

    def test_the_extra_fields_are_sent_back_on_the_tool_call(self):
        backend = _OpenAICompatibleBackend(_cfg())
        tool_use = {
            "type": "tool_use",
            "index": 0,
            "id": "call_a",
            "name": "write_file",
            "arguments": "{}",
            "extra_content": _SIGNATURE_FIELDS,
        }
        kwargs = backend.build_kwargs([{"role": "assistant", "blocks": [tool_use]}])
        (sent,) = kwargs["messages"][0]["tool_calls"]
        assert sent["extra_content"] == _SIGNATURE_FIELDS

    def test_a_signature_from_a_g_dialect_harness_crosses_into_extra_content(self):
        """gemini_api.py (the antigravity harness's own native dialect)
        stores Gemini's per-call continuity marker under the same decoded
        "signature" slot a thinking block uses, not under extra_content.
        Dispatched here, it must still reach the real Gemini model in the
        shape this endpoint reads it in, or the model later 400s with a
        missing thought_signature."""
        backend = _OpenAICompatibleBackend(_cfg())
        tool_use = {
            "type": "tool_use",
            "index": 0,
            "id": "call_a",
            "name": "write_file",
            "arguments": "{}",
            "signature": "signed",
        }
        kwargs = backend.build_kwargs([{"role": "assistant", "blocks": [tool_use]}])
        (sent,) = kwargs["messages"][0]["tool_calls"]
        assert sent["extra_content"] == {"google": {"thought_signature": "c2lnbmVk"}}
        assert "signature" not in sent

    def test_a_real_g_dialect_signature_is_not_double_encoded(self):
        """A real Gemini signature's base64 does not decode as UTF-8 text
        (unlike a human-readable test fixture): gemini_api.py's own ingress
        keeps it exactly as received under the "signature" slot, so it must
        reach the wire here unchanged too, not re-encoded a second time --
        Google rejects a double-encoded one as corrupted."""
        backend = _OpenAICompatibleBackend(_cfg())
        real_signature = "CrYB/wASNP6a"
        tool_use = {
            "type": "tool_use",
            "index": 0,
            "id": "call_a",
            "name": "write_file",
            "arguments": "{}",
            "signature": real_signature,
        }
        kwargs = backend.build_kwargs([{"role": "assistant", "blocks": [tool_use]}])
        (sent,) = kwargs["messages"][0]["tool_calls"]
        assert sent["extra_content"] == {"google": {"thought_signature": real_signature}}

    def test_an_own_extra_content_signature_wins_over_the_g_dialect_slot(self):
        backend = _OpenAICompatibleBackend(_cfg())
        tool_use = {
            "type": "tool_use",
            "index": 0,
            "id": "call_a",
            "name": "write_file",
            "arguments": "{}",
            "signature": "stale",
            "extra_content": _SIGNATURE_FIELDS,
        }
        kwargs = backend.build_kwargs([{"role": "assistant", "blocks": [tool_use]}])
        (sent,) = kwargs["messages"][0]["tool_calls"]
        assert sent["extra_content"] == _SIGNATURE_FIELDS


class TestToolCallExtrasSurviveAHarnessThatDropsThem:
    """OpenCode and Antigravity rebuild the conversation in plain Chat
    Completions form and send earlier tool calls back without extra_content;
    Gemini then 400s on the missing thought signature. The backend restores
    the extras it saw for that tool call id."""

    def _sent_back_bare(self, backend, call_id):
        tool_use = {
            "type": "tool_use",
            "index": 0,
            "id": call_id,
            "name": "write_file",
            "arguments": "{}",
        }
        kwargs = backend.build_kwargs([{"role": "assistant", "blocks": [tool_use]}])
        (sent,) = kwargs["messages"][0]["tool_calls"]
        return sent

    def test_restored_after_a_whole_response(self):
        function = _ev(name="write_file", arguments="{}")
        tool_call = _ev(id="call_whole", function=function, extra_content=_SIGNATURE_FIELDS)
        raw = _ev(
            usage=None,
            choices=[
                _ev(
                    message=_SdkObj(content=None, tool_calls=[tool_call]),
                    finish_reason="tool_calls",
                )
            ],
        )
        backend = _OpenAICompatibleBackend(_cfg())
        backend._format_context_backend_to_agency(raw)
        assert self._sent_back_bare(backend, "call_whole")["extra_content"] == _SIGNATURE_FIELDS

    def test_restored_after_a_stream_whose_extra_arrives_without_the_id(self):
        first = _tool_call_chunk(index=0, id="call_stream")
        later = _tool_call_chunk(
            index=0, id=None, finish_reason="stop", extra_content=_SIGNATURE_FIELDS
        )
        backend = _OpenAICompatibleBackend(_cfg())
        list(backend._format_stream_to_agency(iter([first, later])))
        assert self._sent_back_bare(backend, "call_stream")["extra_content"] == _SIGNATURE_FIELDS

    def test_an_unknown_id_gets_no_extra(self):
        assert "extra_content" not in self._sent_back_bare(
            _OpenAICompatibleBackend(_cfg()), "call_never_seen"
        )


class TestSignedThinking:
    def test_message_thinking_blocks_signature_lands_on_thinking_block(self):
        message = _SdkObj(
            content="391",
            reasoning_content="17*23",
            thinking_blocks=[{"type": "thinking", "thinking": "17*23", "signature": "sig"}],
        )
        raw = _ev(choices=[_ev(message=message, finish_reason="stop")], usage=None)
        blocks = _OpenAICompatibleBackend(_cfg())._format_context_backend_to_agency(raw)["message"][
            "blocks"
        ]
        thinking = [b for b in blocks if b["type"] == "thinking"]
        assert thinking == [{"type": "thinking", "index": 1, "text": "17*23", "signature": "sig"}]

    def test_signature_only_thinking_blocks_still_make_a_thinking_block(self):
        message = _SdkObj(
            content="ok",
            thinking_blocks=[{"type": "thinking", "thinking": "", "signature": "sig"}],
        )
        raw = _ev(choices=[_ev(message=message, finish_reason="stop")], usage=None)
        blocks = _OpenAICompatibleBackend(_cfg())._format_context_backend_to_agency(raw)["message"][
            "blocks"
        ]
        assert [b for b in blocks if b["type"] == "thinking"] == [
            {"type": "thinking", "index": 1, "text": "", "signature": "sig"}
        ]

    def test_stream_thinking_blocks_signature_becomes_thinking_signature_delta(self):
        chunks = [
            _ev(
                usage=None,
                choices=[
                    _ev(
                        delta=_SdkObj(
                            content=None,
                            reasoning_content="Bre",
                            thinking_blocks=[{"type": "thinking", "thinking": "Bre"}],
                        ),
                        finish_reason=None,
                    )
                ],
            ),
            _ev(
                usage=None,
                choices=[
                    _ev(
                        delta=_SdkObj(
                            content=None,
                            thinking_blocks=[{"type": "thinking", "signature": "sig"}],
                        ),
                        finish_reason=None,
                    )
                ],
            ),
        ]
        chunks.append(_ev(usage=None, choices=[_ev(delta=_SdkObj(), finish_reason="stop")]))
        items = list(_OpenAICompatibleBackend(_cfg())._format_stream_to_agency(iter(chunks)))
        thinking = [i for i in items if i.get("block_type") == "thinking"]
        assert [(i["index"], i.get("text"), i.get("signature")) for i in thinking] == [
            (-2, "Bre", None),
            (-2, None, "sig"),
        ]
