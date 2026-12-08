from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from typer.testing import CliRunner

from harness import cli
from tests.fixtures.fake_model import RecordingFakeModel, make_fake_model

runner = CliRunner()


@pytest.fixture
def fake(project: Path, monkeypatch: pytest.MonkeyPatch) -> RecordingFakeModel:
    """Route every model the CLI builds to one fake, and note which profile was asked for."""
    model = make_fake_model()
    requested: list[str | None] = []

    def fake_get_model(profile_name: str | None = None, settings: Any = None) -> RecordingFakeModel:
        requested.append(profile_name)
        return model

    monkeypatch.setattr(cli, "get_model", fake_get_model)
    model.__dict__["requested"] = requested
    return model


def test_chat_answers_and_quits(fake: RecordingFakeModel) -> None:
    result = runner.invoke(cli.app, ["chat"], input="hello\n/quit\n")

    assert result.exit_code == 0, result.output
    assert "profile: local_default" in result.output
    assert "reply 1" in result.output
    assert len(fake.calls) == 1


def test_chat_keeps_history_within_a_thread(fake: RecordingFakeModel) -> None:
    result = runner.invoke(cli.app, ["chat"], input="first\nsecond\n/quit\n")

    assert result.exit_code == 0, result.output
    assert [m.content for m in fake.calls[1]][1:] == ["first", "reply 1", "second"]


def test_thread_command_starts_a_clean_history(fake: RecordingFakeModel) -> None:
    result = runner.invoke(cli.app, ["chat"], input="first\n/thread other\nsecond\n/quit\n")

    assert result.exit_code == 0, result.output
    assert "switched to thread: other" in result.output
    assert [m.content for m in fake.calls[1]][1:] == ["second"]


def test_profile_option_selects_the_profile(fake: RecordingFakeModel) -> None:
    result = runner.invoke(cli.app, ["chat", "--profile", "local_openai_compat"], input="/quit\n")

    assert result.exit_code == 0, result.output
    assert "profile: local_openai_compat" in result.output
    assert fake.__dict__["requested"] == ["local_openai_compat"]


def test_env_var_selects_the_profile(
    fake: RecordingFakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HARNESS_MODEL_PROFILE", "local_openai_compat")
    result = runner.invoke(cli.app, ["chat"], input="/quit\n")

    assert "profile: local_openai_compat" in result.output


def test_model_command_switches_profile_mid_chat(fake: RecordingFakeModel) -> None:
    result = runner.invoke(
        cli.app, ["chat"], input="/model local_openai_compat\n/model nope\n/quit\n"
    )

    assert result.exit_code == 0, result.output
    assert "switched to profile: local_openai_compat" in result.output
    assert "Unknown model profile 'nope'" in result.output


def test_unknown_profile_exits_with_an_error(fake: RecordingFakeModel) -> None:
    result = runner.invoke(cli.app, ["chat", "--profile", "nope"])

    assert result.exit_code == 1
    assert "Unknown model profile 'nope'" in result.output


def test_end_of_input_ends_the_chat(fake: RecordingFakeModel) -> None:
    result = runner.invoke(cli.app, ["chat"], input="hello\n")

    assert result.exit_code == 0, result.output


def test_model_failure_does_not_kill_the_chat(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken(RecordingFakeModel):
        def _generate(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("connection refused")

    monkeypatch.setattr(cli, "get_model", lambda *a, **k: Broken(replies=[], calls=[]))
    result = runner.invoke(cli.app, ["chat"], input="hello\n/quit\n")

    assert result.exit_code == 0, result.output
    assert "Model call failed" in result.output
    assert "connection refused" in result.output


def test_doctor_passes_with_a_reachable_model(fake: RecordingFakeModel) -> None:
    result = runner.invoke(cli.app, ["doctor"])

    assert result.exit_code == 0, result.output
    assert "model reachable" in result.output
    assert "FAIL" not in result.output


def test_doctor_fails_when_the_model_is_unreachable(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreachable(*args: Any, **kwargs: Any) -> Any:
        raise ConnectionError("cannot reach model server")

    monkeypatch.setattr(cli, "get_model", unreachable)
    result = runner.invoke(cli.app, ["doctor"])

    assert result.exit_code == 1
    assert "FAIL" in result.output
    assert "cannot reach model server" in result.output


def test_doctor_fails_on_a_missing_config_file(fake: RecordingFakeModel, project: Path) -> None:
    (project / "config" / "policy.yaml").unlink()
    result = runner.invoke(cli.app, ["doctor"])

    assert result.exit_code == 1
    assert "FAIL" in result.output


def test_later_phase_commands_say_so(fake: RecordingFakeModel) -> None:
    result = runner.invoke(cli.app, ["eval"])

    assert result.exit_code == 1
    assert "not built yet" in result.output


def test_doctor_skips_docs_when_the_server_is_not_enabled(fake: RecordingFakeModel) -> None:
    result = runner.invoke(cli.app, ["doctor"])

    assert "docs indexed" in result.output
    assert "docs server is not enabled" in result.output.replace("\n", " ")


def test_visible_text_strips_think_blocks_and_joins_content_blocks() -> None:
    assert cli.visible_text(AIMessage(content="<think>hmm\nlong</think>\n\nThe answer.")) == (
        "The answer."
    )
    blocks = [{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "Hi"}]
    assert cli.visible_text(AIMessage(content=blocks)) == "Hi"
