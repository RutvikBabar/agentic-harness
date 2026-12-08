from __future__ import annotations

from pathlib import Path

import pytest

from harness.policy import PolicyConfig, load_policy, resolve_mode
from harness.settings import ConfigError, get_settings

# The policy from PLAN.md section 5.2
PLAN_POLICY = PolicyConfig.model_validate(
    {
        "default_mode": "read_only",
        "servers": {
            "outlook": {
                "allow": ["*list*", "*read*", "*search*", "*get*"],
                "ask": ["*send*", "*reply*", "*draft*", "*create_event*", "*delete*", "*move*"],
            },
            "github": {
                "allow": ["*get*", "*list*", "*search*"],
                "ask": ["*create*", "*update*", "*comment*", "*merge*", "*push*"],
            },
            "memory": {"allow": ["*"]},
            "docs": {"allow": ["*"]},
        },
        "max_tools_exposed": 25,
    }
)


def _mode(server: str, tool: str, policy: PolicyConfig = PLAN_POLICY) -> str:
    return resolve_mode(policy, server, tool)[0]


@pytest.mark.parametrize(
    ("server", "tool", "expected"),
    [
        # github: reads are allowed, writes need approval
        ("github", "get_issue", "allow"),
        ("github", "list_pull_requests", "allow"),
        ("github", "search_code", "allow"),
        ("github", "create_issue", "ask"),
        ("github", "update_pull_request", "ask"),
        ("github", "add_issue_comment", "ask"),
        ("github", "merge_pull_request", "ask"),
        ("github", "push_files", "ask"),
        # outlook
        ("outlook", "list_messages", "allow"),
        ("outlook", "read_message", "allow"),
        ("outlook", "send_mail", "ask"),
        ("outlook", "reply_to_message", "ask"),
        ("outlook", "create_event", "ask"),
        ("outlook", "delete_message", "ask"),
        ("outlook", "move_message", "ask"),
        # memory and docs allow everything
        ("memory", "write_memory", "allow"),
        ("memory", "archive_note", "allow"),
        ("docs", "reindex", "allow"),
    ],
)
def test_plan_policy_resolves_as_intended(server: str, tool: str, expected: str) -> None:
    assert _mode(server, tool) == expected


@pytest.mark.parametrize(
    ("server", "tool"),
    [
        ("outlook", "list_drafts"),  # *list* (allow) and *draft* (ask)
        ("github", "create_or_update_file"),  # no allow match, two ask matches
        ("github", "get_or_create_label"),  # *get* (allow) and *create* (ask)
        ("outlook", "search_and_delete"),  # *search* (allow) and *delete* (ask)
    ],
)
def test_ask_wins_when_a_tool_matches_both_lists(server: str, tool: str) -> None:
    assert _mode(server, tool) == "ask"


@pytest.mark.parametrize(
    ("server", "tool"),
    [
        ("github", "fork_repository"),
        ("github", "delete_file"),
        ("github", "issue_write"),
        ("outlook", "forward_message"),
    ],
)
def test_unmatched_tools_are_hidden_under_read_only(server: str, tool: str) -> None:
    mode, reason = resolve_mode(PLAN_POLICY, server, tool)
    assert mode == "hidden"
    assert "no pattern matches" in reason


def test_server_without_a_policy_entry_gets_the_default() -> None:
    mode, reason = resolve_mode(PLAN_POLICY, "brand_new_server", "get_anything")
    assert mode == "hidden"
    assert "no policy entry" in reason


@pytest.mark.parametrize(
    ("default_mode", "expected"), [("read_only", "hidden"), ("ask", "ask"), ("allow", "allow")]
)
def test_default_mode_applies_to_unmatched_tools(default_mode: str, expected: str) -> None:
    policy = PolicyConfig.model_validate(
        {"default_mode": default_mode, "servers": {"github": {"allow": ["get_*"]}}}
    )
    assert _mode("github", "something_else", policy) == expected
    assert _mode("github", "get_issue", policy) == "allow"  # explicit rules still apply


def test_matching_is_case_insensitive_and_on_the_whole_name() -> None:
    policy = PolicyConfig.model_validate({"servers": {"s": {"allow": ["Get_*"], "ask": ["SEND"]}}})
    assert _mode("s", "GET_ISSUE", policy) == "allow"
    assert _mode("s", "send", policy) == "ask"
    assert _mode("s", "resend_all", policy) == "hidden"  # "SEND" has no wildcards
    assert _mode("s", "forget_issue", policy) == "hidden"  # "Get_*" must match from the start


def test_reason_names_the_pattern_that_matched() -> None:
    assert resolve_mode(PLAN_POLICY, "github", "merge_pull_request") == (
        "ask",
        "matches ask pattern *merge*",
    )
    assert resolve_mode(PLAN_POLICY, "github", "get_issue") == (
        "allow",
        "matches allow pattern *get*",
    )


def test_policy_file_loads(project: Path) -> None:
    (project / "config" / "policy.yaml").write_text(
        "default_mode: ask\nservers:\n  github:\n    allow: ['*get*']\nmax_tools_exposed: 3\n",
        encoding="utf-8",
    )
    policy = load_policy(get_settings())

    assert policy.default_mode == "ask"
    assert policy.max_tools_exposed == 3
    assert policy.servers["github"].allow == ["*get*"]
    assert policy.servers["github"].ask == []


def test_minimal_policy_file_uses_safe_defaults(project: Path) -> None:
    (project / "config" / "policy.yaml").write_text("servers: {}\n", encoding="utf-8")
    policy = load_policy(get_settings())

    assert (policy.default_mode, policy.max_tools_exposed) == ("read_only", 25)


@pytest.mark.parametrize(
    "bad",
    ["default_mode: yolo\n", "max_tools_exposed: 0\n", "servers:\n  github:\n    allow: get\n"],
)
def test_invalid_policy_is_a_clear_error(project: Path, bad: str) -> None:
    (project / "config" / "policy.yaml").write_text(bad, encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid policy"):
        load_policy(get_settings())
