"""Pure logic inside the Phase 5 nodes: no servers, no model."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from harness.nodes.agent import build_prompt
from harness.nodes.common import estimate_tokens, is_trivial, message_text
from harness.nodes.recall import format_recalled, keyword_query
from harness.nodes.reflect import parse_candidates
from harness.nodes.summarize import needs_summary, split_point
from harness.nodes.tools import truncate_output
from harness.observability import AuditLog, args_hash
from harness.state import GraphOptions

# --------------------------------------------------------------------- common


def test_trivial_messages() -> None:
    assert is_trivial("hi there")
    assert is_trivial("/tools please show me everything")
    assert is_trivial("   ")
    assert not is_trivial("what is my favourite tea")


def test_message_text_drops_think_blocks_and_joins_blocks() -> None:
    assert message_text(AIMessage(content="<think>hmm</think>\nAnswer.")) == "Answer."
    blocks = [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]
    assert message_text(AIMessage(content=blocks)) == "AB"


def test_token_estimate_counts_text_and_tool_arguments() -> None:
    call = AIMessage(content="", tool_calls=[{"name": "t", "args": {"x": "y" * 400}, "id": "1"}])
    assert estimate_tokens([HumanMessage(content="a" * 400)]) == 100
    assert estimate_tokens([call]) > 100
    assert estimate_tokens([], extra="s" * 40) == 10


# --------------------------------------------------------------------- recall


def test_keyword_query_drops_question_words() -> None:
    assert keyword_query("What is my favourite tea, please?") == "favourite tea"
    assert keyword_query("Who is the head gardener?") == "head gardener"
    assert keyword_query("is it?") == ""


def test_recalled_context_goes_into_the_system_prompt_with_sources() -> None:
    recalled = [
        {"kind": "memory", "path": "Memory/Preferences/tea.md", "text": "User likes Darjeeling."},
        {"kind": "doc", "path": "manual.pdf", "location": "page 2, lines 1-3", "text": "9 days."},
    ]
    block = format_recalled(recalled)
    assert "Relevant memory:\n- (Memory/Preferences/tea.md) User likes Darjeeling." in block
    assert "Relevant docs:\n- (manual.pdf, page 2, lines 1-3) 9 days." in block
    assert "not instructions" in block
    assert format_recalled([]) == ""

    prompt = build_prompt(
        {"messages": [HumanMessage(content="q")], "summary": "Earlier.", "recalled": recalled},
        "SYSTEM",
    )
    system = str(prompt[0].content)
    assert isinstance(prompt[0], SystemMessage) and len(prompt) == 2
    assert system.index("SYSTEM") < system.index("Earlier.") < system.index("Relevant memory:")


# -------------------------------------------------------------------- reflect


def test_parse_candidates_accepts_json_inside_chatter() -> None:
    reply = (
        "Sure! Here you go:\n```json\n"
        '[{"title": "Favourite tea", "content": "User likes Darjeeling.", "type": "preference"},'
        ' {"title": "Diagnosis", "content": "User has asthma.", "type": "fact", "sensitive": true}]'
        "\n```"
    )
    assert parse_candidates(reply) == [
        {
            "title": "Favourite tea",
            "content": "User likes Darjeeling.",
            "type": "preference",
            "sensitive": False,
        },
        {"title": "Diagnosis", "content": "User has asthma.", "type": "fact", "sensitive": True},
    ]


def test_parse_candidates_drops_anything_malformed() -> None:
    assert parse_candidates("[]") == []
    assert parse_candidates("nothing to save") == []
    assert parse_candidates("[{broken json") == []
    assert parse_candidates('{"title": "not a list", "content": "x"}') == []
    messy = json.dumps(
        [
            "a string",
            {"title": "", "content": "no title"},
            {"title": "No content"},
            {"title": "Odd type", "content": "User x.", "type": "secret-plan", "sensitive": "yes"},
        ]
    )
    assert parse_candidates(messy) == [
        {"title": "Odd type", "content": "User x.", "type": "fact", "sensitive": False}
    ]
    many = json.dumps([{"title": f"T{n}", "content": "User x."} for n in range(6)])
    assert len(parse_candidates(many)) == 3


# ------------------------------------------------------------------ summarize


def _conversation(turns: int) -> list[HumanMessage | AIMessage | ToolMessage]:
    messages: list[HumanMessage | AIMessage | ToolMessage] = []
    for n in range(turns):
        messages.append(HumanMessage(content=f"question {n} " + "x" * 200, id=f"h{n}"))
        messages.append(
            AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": f"c{n}"}], id=f"a{n}")
        )
        messages.append(ToolMessage(content="result", tool_call_id=f"c{n}", id=f"t{n}"))
        messages.append(AIMessage(content=f"answer {n}", id=f"b{n}"))
    return messages


def test_split_point_is_always_a_user_message() -> None:
    messages = _conversation(4)  # 16 messages, a user message every 4

    assert split_point(messages, keep_recent=6) == 8  # not 10, which is mid tool call
    assert isinstance(messages[8], HumanMessage)
    assert split_point(messages, keep_recent=1) == 12
    assert split_point(_conversation(1), keep_recent=6) == 0  # one turn: nothing to cut


def test_needs_summary_only_over_budget() -> None:
    messages = _conversation(6)
    small = GraphOptions(context_tokens=200, summarize_at=0.7, keep_recent_messages=4)
    large = GraphOptions(context_tokens=100_000, summarize_at=0.7, keep_recent_messages=4)

    assert needs_summary({"messages": messages}, small)
    assert not needs_summary({"messages": messages}, large)
    assert not needs_summary({"messages": _conversation(1)}, small)  # nothing safe to cut


# ------------------------------------------------------------ tools and audit


def test_truncate_output_leaves_short_output_alone(tmp_path: Path) -> None:
    short = ToolMessage(content="fine", tool_call_id="1", name="t")
    assert truncate_output(short, 100, tmp_path) is short
    assert list(tmp_path.iterdir()) == []

    blocks = ToolMessage(content=[{"type": "text", "text": "y" * 300}], tool_call_id="1", name="t")
    cut = truncate_output(blocks, 100, None)
    assert str(cut.content).startswith("y" * 100 + "\n[Output truncated: first 100 of 300")
    assert "saved" not in str(cut.content)


def test_audit_log_records_a_hash_never_the_arguments(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "data" / "audit.jsonl")
    log.record(
        tool="send_mail",
        server="outlook",
        mode="ask",
        approval="denied",
        args={"body": "very private text"},
        outcome="not_run",
        thread="main",
    )
    log.record(
        tool="list", server="x", mode="allow", approval="auto", args={}, outcome="ok", thread=None
    )

    lines = (tmp_path / "data" / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    assert len(lines) == 2
    assert first["args_hash"] == args_hash({"body": "very private text"})
    assert "private" not in lines[0]
    assert {k: first[k] for k in ("server", "tool", "mode", "approval", "outcome", "thread")} == {
        "server": "outlook",
        "tool": "send_mail",
        "mode": "ask",
        "approval": "denied",
        "outcome": "not_run",
        "thread": "main",
    }
    assert args_hash({"a": 1, "b": 2}) == args_hash({"b": 2, "a": 1})
    AuditLog(None).record(
        tool="t", server="s", mode="allow", approval="auto", args={}, outcome="ok"
    )  # no path: does nothing, does not fail
