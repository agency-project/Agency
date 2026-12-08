"""The swarm board: ownership, incremental views, waiting reads, notices and file publications."""

from __future__ import annotations

import threading
import time

import pytest

from plugins.cost_optimization._swarm_board import (
    AttachedFile,
    BoardError,
    SwarmBoard,
    check_paths,
    FileLimits,
    sha256,
)


def board(*actors, **options):
    made = SwarmBoard(**options)
    for actor in actors or ("a", "b"):
        made.join(actor)
    return made


def attached(path, content, original=None, known=True):
    return AttachedFile(
        path=path,
        content=content,
        sha256=sha256(content.encode()),
        original=original,
        original_sha256=None if original is None else sha256(original.encode()),
        original_known=known,
    )


# -- peers ------------------------------------------------------------------------------------


def test_peers_join_in_order_and_the_first_one_splits_the_work():
    made = board("a", "b", "c")
    assert made.actors == ["a", "b", "c"]
    assert made.role_of("a") == 0 and made.role_of("c") == 2
    assert made.session_states() == {"a": "running", "b": "running", "c": "running"}


def test_a_fixed_roster_admits_only_its_own_names():
    made = SwarmBoard(roster=["a", "b"])
    made.join("a")
    with pytest.raises(BoardError, match="roster"):
        made.join("intruder")


def test_an_unknown_actor_cannot_write():
    with pytest.raises(BoardError, match="not a peer"):
        board().publish("stranger", [{"subject": "x", "detail": "y"}])


def test_a_peer_that_left_may_run_again():
    made = board()
    made.leave("a")
    assert made.session_states()["a"] == "ended"
    made.join("a")
    assert made.session_states()["a"] == "running"


# -- ownership --------------------------------------------------------------------------------


def test_the_first_claim_wins_and_the_loser_sees_the_owner():
    made = board()
    item = made.publish("a", [{"subject": "parser", "detail": "write it"}])["items"][0]["id"]
    assert made.claim("b", item)["won"] is True
    lost = made.claim("a", item)
    assert lost["won"] is False and lost["owner"] == "b" and lost["state"] == "claimed"


def test_a_peer_holds_at_most_one_unfinished_item():
    made = board()
    first, second = (
        i["id"]
        for i in made.publish(
            "a", [{"subject": "one", "detail": "d"}, {"subject": "two", "detail": "d"}]
        )["items"]
    )
    made.claim("a", first)
    with pytest.raises(BoardError, match="already hold"):
        made.claim("a", second)


def test_publishing_a_subject_again_keeps_its_state_whatever_its_case_and_spacing():
    made = board()
    item = made.publish("a", [{"subject": "The Parser", "detail": "d"}])["items"][0]["id"]
    made.claim("a", item)
    again = made.publish("b", [{"subject": "  the   parser ", "detail": "other"}])["items"][0]
    assert again == {"id": item, "state": "claimed", "created": False, "owner": "a"}


def test_reserve_creates_and_claims_and_reports_work_already_done():
    made = board()
    reserved = made.reserve("a", "lexer", "tokens")
    assert reserved["won"] and reserved["created"]
    made.done("a", reserved["item"], "lexer works")
    again = made.reserve("b", "Lexer", "tokens")
    assert again["won"] is False and again["state"] == "done"
    assert again["summary"] == "lexer works" and again["publication_id"]


def test_only_the_holder_completes_an_item():
    made = board()
    item = made.reserve("a", "lexer", "d")["item"]
    with pytest.raises(BoardError, match="only the peer holding"):
        made.done("b", item, "mine now")


def test_a_note_is_a_fact_or_a_fail_with_scope_and_basis():
    made = board()
    with pytest.raises(BoardError, match="FACT or FAIL"):
        made.note("a", "HUNCH", "t", "s", "b")
    with pytest.raises(BoardError, match="basis"):
        made.note("a", "FACT", "t", "s", "")
    assert made.note("a", "fail", "tests fail on py3.12", "tests/", "ran pytest")["publication_id"]


def test_a_retried_publication_with_its_request_id_is_published_once():
    made = board()
    first = made.note("a", "FACT", "t", "s", "b", request_id="k1")
    again = made.note("a", "FACT", "t", "s", "b", request_id="k1")
    assert first["publication_id"] == again["publication_id"]
    assert sum(1 for e in made.export() if e["kind"] == "note") == 1
    with pytest.raises(BoardError, match="different publication"):
        made.note("a", "FACT", "other", "s", "b", request_id="k1")


# -- views ------------------------------------------------------------------------------------


def test_the_first_view_is_full_and_later_ones_show_only_changes_in_full():
    made = board()
    made.publish("a", [{"subject": "one", "detail": "long detail"}])
    first = made.read("b")
    assert first["full"] is True and first["queue"][0]["detail"] == "long detail"
    second = made.read("b")
    assert second["full"] is False
    assert second["queue"] == [{"id": first["queue"][0]["id"], "subject": "one", "state": "open"}]
    made.note("a", "FACT", "api is v2", "api", "read docs")
    third = made.read("b")
    assert [n["text"] for n in third["notes"]] == ["api is v2"]
    assert made.read("b")["notes"] == []


def test_every_view_lists_the_peers_and_their_sessions():
    made = board()
    made.status("a", "writing the parser")
    view = made.read("b")
    assert view["peers"] == [
        {"actor": "a", "session": "running", "status": "writing the parser"},
        {"actor": "b", "session": "running"},
    ]


# -- waiting reads ----------------------------------------------------------------------------


def test_a_waiting_read_wakes_when_a_peer_publishes():
    made = board()
    made.read("b")

    def publish_soon():
        time.sleep(0.1)
        made.note("a", "FACT", "ready", "api", "built it")

    threading.Thread(target=publish_soon).start()
    started = time.monotonic()
    view = made.read("b", wait_seconds=5)
    assert time.monotonic() - started < 2
    assert view["woke_by"] == "update" and [n["text"] for n in view["notes"]] == ["ready"]


def test_a_waiting_read_times_out_without_moving_the_read_cursor():
    made = board(wait_cap_s=0.2)
    made.read("b")
    made.status("a", "busy")  # a status never wakes a wait
    view = made.read("b", wait_seconds=60)
    assert view["woke_by"] == "timeout" and view["waited"] < 1
    assert made.read("b")["peers"][0]["status"] == "busy"


def test_a_waiting_read_wakes_when_every_peer_has_ended():
    made = board()
    made.read("b")
    threading.Timer(0.1, made.leave, args=("a",)).start()
    assert made.read("b", wait_seconds=5)["woke_by"] == "peer-ended"


def test_a_wait_for_a_target_already_published_returns_at_once():
    made = board()
    item = made.reserve("a", "lexer", "d")["item"]
    made.done("a", item, "done")
    made.read("b")
    assert made.read("b", wait_seconds=5, target=item)["woke_by"] == "already"


def test_stop_releases_a_waiting_read():
    made = board()
    made.read("b")
    threading.Timer(0.1, made.stop).start()
    assert made.read("b", wait_seconds=5)["woke_by"] == "timeout"


# -- notices ----------------------------------------------------------------------------------


def test_a_notice_names_unseen_peer_activity_once_and_leaves_the_view_full():
    made = board()
    made.read("b")
    made.reserve("a", "lexer", "tokens")
    notice = made.take_peer_notice("b")
    assert notice == [
        {"actor": "a", "kind": "item", "about": "lexer"},
        {"actor": "a", "kind": "claim", "about": "lexer"},
    ]
    assert made.take_peer_notice("b") == []
    # The notice recorded no read: the item still comes in full in the next view.
    assert made.read("b")["queue"][0]["detail"] == "tokens"


def test_a_peers_own_activity_is_not_noticed_to_itself():
    made = board()
    made.read("a")
    made.reserve("a", "lexer", "tokens")
    assert made.take_peer_notice("a") == []


# -- files ------------------------------------------------------------------------------------


def test_paths_are_relative_to_the_workspace_and_within_limits():
    limits = FileLimits(files=2)
    with pytest.raises(BoardError, match="relative"):
        check_paths(["/etc/passwd"], limits)
    with pytest.raises(BoardError, match=r"\.\."):
        check_paths(["src/../../x"], limits)
    with pytest.raises(BoardError, match="at most 2"):
        check_paths(["a", "b", "c"], limits)
    assert check_paths(["src/a.py"], limits) == ["src/a.py"]


def test_expand_shows_a_diff_against_the_original_or_named_files_in_full():
    made = board()
    item = made.reserve("a", "fix", "d")["item"]
    made.done("a", item, "fixed", [attached("m.py", "x = 2\n", original="x = 1\n")])
    diff = made.expand("b", item)["files"][0]
    assert diff["shown"] == "diff" and "-x = 1" in diff["text"] and "+x = 2" in diff["text"]
    full = made.expand("b", item, ["m.py"])["files"][0]
    assert full["shown"] == "full" and full["text"] == "x = 2\n"


def test_apply_writes_over_the_original_or_a_missing_file_and_refuses_own_work():
    made = board()
    item = made.reserve("a", "fix", "d")["item"]
    made.done(
        "a",
        item,
        "fixed",
        [attached("m.py", "x = 2\n", original="x = 1\n"), attached("new.py", "y\n")],
    )
    plan = made.plan_apply("b", item, {"m.py": sha256(b"x = 1\n"), "new.py": None})
    assert plan["applied"] and plan["decisions"] == {"m.py": "write", "new.py": "write"}
    assert [f.path for f in plan["files"]] == ["m.py", "new.py"]

    conflict = made.plan_apply("b", item, {"m.py": sha256(b"my own edit\n"), "new.py": None})
    assert conflict["applied"] is False and conflict["decisions"]["m.py"] == "conflict"
    assert conflict["files"] == []

    same = made.plan_apply("b", item, {"m.py": sha256(b"x = 2\n"), "new.py": sha256(b"y\n")})
    assert same["decisions"] == {"m.py": "unchanged", "new.py": "unchanged"}


def test_apply_replaces_an_older_peer_version_but_keeps_a_newer_one():
    made = board("a", "b", "c")
    old = made.reserve("a", "v1", "d")["item"]
    made.done("a", old, "v1", [attached("m.py", "v1\n", known=False)])
    new = made.reserve("c", "v2", "d")["item"]
    made.done("c", new, "v2", [attached("m.py", "v2\n", known=False)])
    assert made.plan_apply("b", new, {"m.py": sha256(b"v1\n")})["decisions"] == {"m.py": "write"}
    assert made.plan_apply("b", old, {"m.py": sha256(b"v2\n")})["decisions"] == {"m.py": "kept"}


def test_with_no_known_original_only_peer_versions_or_absent_files_are_overwritten():
    made = board()
    item = made.reserve("a", "fix", "d")["item"]
    made.done("a", item, "fixed", [attached("m.py", "x = 2\n", known=False)])
    assert made.expand("b", item)["files"][0]["change"] == "unknown"
    plan = made.plan_apply("b", item, {"m.py": sha256(b"x = 1\n")})
    assert plan["decisions"] == {"m.py": "conflict"}


def test_publications_over_the_total_size_limit_are_refused():
    made = board(limits=FileLimits(total_bytes=10))
    item = made.reserve("a", "big", "d")["item"]
    with pytest.raises(BoardError, match="total"):
        made.done("a", item, "s", [attached("a.txt", "x" * 11)])
    assert made.queue_state()[0]["state"] == "claimed"
