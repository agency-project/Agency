"""Unit tests for the rebuilt initial stack that carries environment overrides."""

from __future__ import annotations

import struct

import pytest

from agency.harness.ptrace._exec_environment import rebuild_initial_stack

_OLD_STACK_POINTER = 0x7FFC_0000_8000
_OLD_STRINGS_BASE = 0x7FFC_0000_9000
_AUXILIARY_VECTOR = struct.pack("<6Q", 33, 0x7FFC_0001_0000, 6, 4096, 0, 0)


def _old_pointer(index: int) -> int:
    return _OLD_STRINGS_BASE + 0x40 * index


def _decode(new_stack_pointer: int, image: bytes) -> dict:
    """The argument block as a new process would read it from its stack pointer."""
    words = struct.unpack(f"<{len(image) // 8}Q", image[: len(image) // 8 * 8])
    argument_count = words[0]
    cursor = 1
    argv = list(words[cursor : cursor + argument_count])
    cursor += argument_count + 1
    environment = []
    while words[cursor] != 0:
        environment.append(words[cursor])
        cursor += 1
    cursor += 1
    auxiliary_start = cursor
    while words[cursor] != 0:
        cursor += 2
    cursor += 2
    auxiliary = struct.pack(f"<{cursor - auxiliary_start}Q", *words[auxiliary_start:cursor])
    return {"argv": argv, "environment": environment, "auxiliary": auxiliary}


def _string_at(new_stack_pointer: int, image: bytes, address: int) -> "str | None":
    offset = address - new_stack_pointer
    if not 0 <= offset < len(image):
        return None
    return image[offset : image.index(b"\x00", offset)].decode()


def _rebuild(environment_names, overrides, argv_count=2):
    argv_pointers = [_old_pointer(100 + index) for index in range(argv_count)]
    environment_pointers = [_old_pointer(index) for index in range(len(environment_names))]
    new_stack_pointer, image = rebuild_initial_stack(
        _OLD_STACK_POINTER,
        argv_pointers,
        environment_pointers,
        environment_names,
        _AUXILIARY_VECTOR,
        overrides,
    )
    return new_stack_pointer, image, argv_pointers, environment_pointers


def test_an_existing_variable_is_replaced_and_the_others_keep_their_order_and_pointers():
    new_stack_pointer, image, argv, environment = _rebuild(
        ["PATH", "SCOPED", "HOME"], {"SCOPED": "7"}
    )
    decoded = _decode(new_stack_pointer, image)
    assert decoded["argv"] == argv
    assert decoded["environment"][:2] == [environment[0], environment[2]]
    assert _string_at(new_stack_pointer, image, decoded["environment"][2]) == "SCOPED=7"
    assert len(decoded["environment"]) == 3


def test_a_missing_variable_is_added():
    new_stack_pointer, image, _, environment = _rebuild([], {"SCOPED": "7"})
    decoded = _decode(new_stack_pointer, image)
    assert len(decoded["environment"]) == 1
    assert _string_at(new_stack_pointer, image, decoded["environment"][0]) == "SCOPED=7"
    assert environment == []


def test_every_duplicate_of_an_overridden_variable_is_dropped():
    new_stack_pointer, image, _, environment = _rebuild(
        ["SCOPED", "PATH", "SCOPED"], {"SCOPED": "7"}
    )
    decoded = _decode(new_stack_pointer, image)
    assert decoded["environment"][0] == environment[1]
    assert _string_at(new_stack_pointer, image, decoded["environment"][1]) == "SCOPED=7"
    assert len(decoded["environment"]) == 2


def test_entries_without_an_equals_sign_are_kept():
    new_stack_pointer, image, _, environment = _rebuild([None, "SCOPED"], {"SCOPED": "7"})
    decoded = _decode(new_stack_pointer, image)
    assert decoded["environment"][0] == environment[0]


def test_several_overrides_are_each_present_once():
    new_stack_pointer, image, _, _ = _rebuild(["A", "B"], {"A": "1", "C": "3"})
    decoded = _decode(new_stack_pointer, image)
    strings = [_string_at(new_stack_pointer, image, p) for p in decoded["environment"]]
    assert strings[1:] == ["A=1", "C=3"]


def test_a_value_longer_than_the_original_needs_no_room_in_the_old_strings():
    long_value = ",".join(str(index) for index in range(200))
    new_stack_pointer, image, _, _ = _rebuild(["SCOPED"], {"SCOPED": long_value})
    decoded = _decode(new_stack_pointer, image)
    assert _string_at(new_stack_pointer, image, decoded["environment"][0]) == f"SCOPED={long_value}"


def test_the_auxiliary_vector_is_copied_verbatim():
    new_stack_pointer, image, _, _ = _rebuild(["A"], {"A": "1"})
    assert _decode(new_stack_pointer, image)["auxiliary"] == _AUXILIARY_VECTOR


@pytest.mark.parametrize("environment_count", [0, 1, 37])
def test_the_new_stack_pointer_is_aligned_and_the_whole_image_sits_below_the_old_block(
    environment_count,
):
    names = [f"V{index}" for index in range(environment_count)]
    new_stack_pointer, image, _, _ = _rebuild(names, {"SCOPED": "7"})
    assert new_stack_pointer % 16 == 0
    assert new_stack_pointer + len(image) <= _OLD_STACK_POINTER


def test_a_corrupt_stack_that_would_need_a_huge_block_is_refused():
    with pytest.raises(ValueError):
        rebuild_initial_stack(
            _OLD_STACK_POINTER,
            [],
            [],
            [],
            _AUXILIARY_VECTOR,
            {"SCOPED": "x" * (2 << 20)},
        )
