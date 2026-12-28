"""Environment overrides for a freshly exec'd image, applied before its first instruction.

At PTRACE_EVENT_EXEC the kernel has already built the new image's initial stack (argc,
argv, envp, auxv) in an address space that belongs to that process alone, and the image
has not run a user instruction. The override is applied by writing a rebuilt argument
block lower on that same stack and pointing the stack pointer at it; the strings the
old block refers to stay where they are.
"""

from __future__ import annotations

import struct

from . import _ctypes_defs as pt

_WORD_BYTES = 8
_AUXILIARY_ENTRY_WORDS = 2
_STACK_ALIGNMENT = 16
_READ_CHUNK_WORDS = 32
# Bounds that stop a corrupt stack from looping or allocating without limit.
_MAX_ENVIRONMENT_ENTRIES = 1 << 16
_MAX_AUXILIARY_ENTRIES = 1 << 10
_MAX_REBUILT_BYTES = 1 << 20


def rebuild_initial_stack(
    old_stack_pointer: int,
    argv_pointers: "list[int]",
    environment_pointers: "list[int]",
    environment_names: "list[str | None]",
    auxiliary_vector: bytes,
    overrides: "dict[str, str]",
) -> "tuple[int, bytes]":
    """The argument block with *overrides* applied, placed below *old_stack_pointer*.

    *environment_names* holds the variable name of each entry in
    *environment_pointers* (None for an entry without an equals sign). Every entry
    named in *overrides* is dropped and each override is appended once. Returns the new
    stack pointer and the bytes to write there: the block, then the new strings."""
    kept_pointers = [
        pointer
        for pointer, name in zip(environment_pointers, environment_names, strict=True)
        if name not in overrides
    ]
    strings = bytearray()
    string_offsets = []
    for name, value in overrides.items():
        string_offsets.append(len(strings))
        strings += f"{name}={value}".encode() + b"\x00"
    pointer_count = 1 + len(argv_pointers) + 1 + len(kept_pointers) + len(overrides) + 1
    block_length = pointer_count * _WORD_BYTES + len(auxiliary_vector)
    total_length = block_length + len(strings)
    if total_length > _MAX_REBUILT_BYTES:
        raise ValueError("rebuilt initial stack is too large")
    new_stack_pointer = (old_stack_pointer - total_length) & ~(_STACK_ALIGNMENT - 1)
    strings_address = new_stack_pointer + block_length
    words = [
        len(argv_pointers),
        *argv_pointers,
        0,
        *kept_pointers,
        *(strings_address + offset for offset in string_offsets),
        0,
    ]
    block = struct.pack(f"<{len(words)}Q", *words)
    return new_stack_pointer, block + auxiliary_vector + bytes(strings)


def apply_environment_overrides(pid: int, overrides: "dict[str, str]") -> None:
    """Rewrite the initial stack of *pid*, stopped at its exec event, to carry *overrides*."""
    if not overrides:
        return
    registers = pt.get_regs(pid)
    old_stack_pointer = pt.stack_pointer(registers)
    argument_count = _read_words(pid, old_stack_pointer, 1)[0]
    if argument_count > _MAX_ENVIRONMENT_ENTRIES:
        raise ValueError("implausible argument count on the initial stack")
    argv_pointers = _read_words(pid, old_stack_pointer + _WORD_BYTES, argument_count)
    environment_address = old_stack_pointer + _WORD_BYTES * (argument_count + 2)
    environment_pointers = _read_pointers_until_null(pid, environment_address)
    auxiliary_address = environment_address + _WORD_BYTES * (len(environment_pointers) + 1)
    auxiliary_vector = _read_auxiliary_vector(pid, auxiliary_address)
    prefix_length = max(len(name) for name in overrides) + 1
    environment_names = []
    for pointer in environment_pointers:
        name, separator, _ = pt.read_cstring(pid, pointer, prefix_length).partition("=")
        environment_names.append(name if separator else None)
    new_stack_pointer, image = rebuild_initial_stack(
        old_stack_pointer,
        argv_pointers,
        environment_pointers,
        environment_names,
        auxiliary_vector,
        overrides,
    )
    pt.write_bytes(pid, new_stack_pointer, image)
    pt.set_stack_pointer(registers, new_stack_pointer)
    pt.set_regs(pid, registers)


def _read_available_words(pid: int, address: int, count: int) -> "list[int]":
    data = pt.read_bytes(pid, address, count * _WORD_BYTES)
    available = len(data) // _WORD_BYTES
    if available == 0:
        raise OSError(f"unreadable initial stack of pid {pid} at {address:#x}")
    return list(struct.unpack(f"<{available}Q", data[: available * _WORD_BYTES]))


def _read_words(pid: int, address: int, count: int) -> "list[int]":
    words: "list[int]" = []
    while len(words) < count:
        words += _read_available_words(pid, address + _WORD_BYTES * len(words), count - len(words))
    return words[:count]


def _read_pointers_until_null(pid: int, address: int) -> "list[int]":
    pointers: "list[int]" = []
    while True:
        chunk = _read_available_words(pid, address + _WORD_BYTES * len(pointers), _READ_CHUNK_WORDS)
        for word in chunk:
            if word == 0:
                return pointers
            pointers.append(word)
            if len(pointers) > _MAX_ENVIRONMENT_ENTRIES:
                raise ValueError("unterminated environment on the initial stack")


def _read_auxiliary_vector(pid: int, address: int) -> bytes:
    """The auxiliary vector from *address* through its terminating null entry."""
    words: "list[int]" = []
    while True:
        chunk = _read_available_words(pid, address + _WORD_BYTES * len(words), _READ_CHUNK_WORDS)
        chunk = chunk[: len(chunk) - len(chunk) % _AUXILIARY_ENTRY_WORDS]
        if not chunk:
            raise OSError(f"truncated auxiliary vector of pid {pid}")
        for index in range(0, len(chunk), _AUXILIARY_ENTRY_WORDS):
            words += chunk[index : index + _AUXILIARY_ENTRY_WORDS]
            if chunk[index] == 0:
                return struct.pack(f"<{len(words)}Q", *words)
            if len(words) > _MAX_AUXILIARY_ENTRIES * _AUXILIARY_ENTRY_WORDS:
                raise ValueError("unterminated auxiliary vector on the initial stack")
