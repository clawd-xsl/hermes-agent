"""One Claude tool call reaches Hermes on several paths: the model's streamed input,
the MCP request Claude Code sends after coercing that input against the tool's schema,
and Claude Code's transcript. A number the model wrote as a string ("485") arrives as
485 on the coerced paths; the call must still read as one intent, while a call whose
values really differ keeps failing closed."""

from __future__ import annotations

import pytest

from plugins.claude_cli.journal import ClaudeCliToolJournal, ClaudeCliToolJournalError, ToolIntent
from plugins.claude_cli.loopback import ClaudeToolLoopback

from tests.plugins.claude_cli.test_loopback import _Agent

_READ_FILE_SCHEMA = {
    "name": "read_file",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "offset": {"type": "integer"},
            "limit": {"type": "integer"},
        },
    },
}


@pytest.fixture
def read_file_schema(monkeypatch):
    monkeypatch.setattr(
        "tools.arg_coercion.registry.get_schema",
        lambda name: _READ_FILE_SCHEMA if name == "read_file" else None,
    )


def _intent(**arguments) -> ToolIntent:
    return ToolIntent(tool_use_id="toolu_x", name="read_file", arguments=arguments, batch_id="b", ordinal=0)


def test_a_numeric_string_and_its_number_are_one_intent(tmp_path, read_file_schema):
    journal = ClaudeCliToolJournal("owner", root=tmp_path)
    journal.prepare_batch([_intent(path="/a", offset=485, limit=75)])

    journal.prepare_batch([_intent(path="/a", offset="485", limit="75")])

    with pytest.raises(ClaudeCliToolJournalError, match="different tool intent"):
        journal.prepare_batch([_intent(path="/a", offset="486", limit="75")])


def test_a_record_signed_before_canonical_signatures_still_matches(tmp_path, monkeypatch):
    # Written while no schema resolved (the pre-canonical signature of the raw strings).
    monkeypatch.setattr("tools.arg_coercion.registry.get_schema", lambda _name: None)
    journal = ClaudeCliToolJournal("owner", root=tmp_path)
    journal.prepare_batch([_intent(path="/a", offset="485")])

    monkeypatch.setattr(
        "tools.arg_coercion.registry.get_schema",
        lambda name: _READ_FILE_SCHEMA if name == "read_file" else None,
    )
    ClaudeCliToolJournal("owner", root=tmp_path).prepare_batch([_intent(path="/a", offset=485)])


def _stream(loopback: ClaudeToolLoopback, *, claude_id: str, partial_json: str, name: str = "read_file") -> None:
    for event in (
        {"type": "message_start", "message": {"id": "msg-1"}},
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "tool_use", "id": claude_id, "name": f"mcp__hermes__{name}", "input": {}}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": partial_json}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_stop"},
    ):
        loopback.observe_stream_event(event)


def test_a_streamed_string_number_joins_the_coerced_mcp_call(tmp_path, read_file_schema, caplog):
    loopback = ClaudeToolLoopback(
        _Agent(), serve=False, owner_key="identity",
        journal=ClaudeCliToolJournal("identity", root=tmp_path),
    )
    try:
        loopback.begin_turn(task_id="t", user_task="read", messages=[], projection_callback=lambda _rows: None)
        # Claude Code coerced the model's "485" before calling the MCP tool.
        loopback.register_tool_request(
            name="read_file", arguments={"path": "/a", "offset": 485, "limit": 75}, claude_id="toolu_x",
        )
        _stream(loopback, claude_id="toolu_x", partial_json='{"path": "/a", "offset": "485", "limit": "75"}')

        assert [entry.local_id for entry in loopback._tool_projections] == ["toolu_x"]
        assert "reused tool call id" not in caplog.text
    finally:
        loopback.end_turn()
        loopback.close()


def _loopback(tmp_path) -> ClaudeToolLoopback:
    loopback = ClaudeToolLoopback(
        _Agent(), serve=False, owner_key="identity",
        journal=ClaudeCliToolJournal("identity", root=tmp_path),
    )
    loopback.begin_turn(task_id="t", user_task="steer", messages=[], projection_callback=lambda _rows: None)
    return loopback


def test_a_stream_copy_with_an_extra_property_joins_the_known_call(tmp_path, read_file_schema, caplog):
    loopback = _loopback(tmp_path)
    try:
        loopback.register_tool_request(
            name="delegate_task", arguments={"action": "steer", "message": "a — b"}, claude_id="toolu_y",
        )
        _stream(loopback, claude_id="toolu_y", name="delegate_task",
                partial_json='{"action": "steer", "message": "a — b", "context": ""}')

        assert [entry.local_id for entry in loopback._tool_projections] == ["toolu_y"]
        assert loopback._tool_projections[0].arguments == {"action": "steer", "message": "a — b"}
        assert "differs from the call Claude Code ran (context:str->NoneType)" in caplog.text
    finally:
        loopback.end_turn()
        loopback.close()


def test_a_late_stream_copy_of_an_executed_call_does_not_fail_the_turn(tmp_path, read_file_schema, caplog):
    """The MCP call ran under its request id and the authoritative row bound the native
    id in the journal; a stream copy arriving after that is the same call."""
    loopback = _loopback(tmp_path)
    journal = loopback._journal
    journal.prepare_batch([ToolIntent(
        tool_use_id="mcp_req", name="delegate_task",
        arguments={"action": "steer", "message": "a — b"}, batch_id="mcp:req", ordinal=0,
    )])
    journal.bind_native_id("mcp_req", "toolu_z")
    try:
        _stream(loopback, claude_id="toolu_z", name="delegate_task",
                partial_json='{"action": "steer", "message": "a — b", "context": ""}')

        assert loopback._tool_projections == []
        assert "keeping the executed call" in caplog.text
    finally:
        loopback.end_turn()
        loopback.close()
