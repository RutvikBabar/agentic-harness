from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from harness.graph import build_graph
from harness.nodes.agent import build_prompt
from tests.fixtures.fake_model import make_fake_model

SYSTEM = "You are a test assistant."


def _config(thread: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}}


async def test_one_turn_returns_the_model_reply() -> None:
    model = make_fake_model(["hello there"])
    graph = build_graph(model, SYSTEM)

    result = await graph.ainvoke({"messages": [HumanMessage(content="hi")]})

    assert [type(m) for m in result["messages"]] == [HumanMessage, AIMessage]
    assert result["messages"][-1].content == "hello there"


async def test_system_prompt_is_sent_first_and_not_stored() -> None:
    model = make_fake_model()
    graph = build_graph(model, SYSTEM)

    result = await graph.ainvoke({"messages": [HumanMessage(content="hi")]})

    sent = model.calls[0]
    assert isinstance(sent[0], SystemMessage)
    assert sent[0].content == SYSTEM
    assert sent[1].content == "hi"
    # The system prompt is rebuilt each turn; it must not pile up in the saved history.
    assert not any(isinstance(m, SystemMessage) for m in result["messages"])


async def test_same_thread_remembers_earlier_turns() -> None:
    model = make_fake_model()
    graph = build_graph(model, SYSTEM, InMemorySaver())

    await graph.ainvoke({"messages": [HumanMessage(content="my name is Rutvik")]}, _config("t1"))
    await graph.ainvoke({"messages": [HumanMessage(content="what is my name?")]}, _config("t1"))

    second_prompt = [m.content for m in model.calls[1]]
    assert second_prompt == [SYSTEM, "my name is Rutvik", "reply 1", "what is my name?"]


async def test_threads_are_isolated() -> None:
    model = make_fake_model()
    graph = build_graph(model, SYSTEM, InMemorySaver())

    await graph.ainvoke({"messages": [HumanMessage(content="secret for t1")]}, _config("t1"))
    await graph.ainvoke({"messages": [HumanMessage(content="hello")]}, _config("t2"))

    assert [m.content for m in model.calls[1]] == [SYSTEM, "hello"]


def test_summary_is_appended_to_the_system_prompt() -> None:
    prompt = build_prompt(
        {"messages": [HumanMessage(content="hi")], "summary": "User likes tea."}, SYSTEM
    )
    assert "User likes tea." in str(prompt[0].content)
    assert str(prompt[0].content).startswith(SYSTEM)
