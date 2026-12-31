"""Unit tests for configured inference profiles."""

from __future__ import annotations

from app.profiles import PROFILES, get_profile


def test_final_uses_prompt_v2_configuration() -> None:
    final = get_profile("final")
    prompt_v2 = get_profile("prompt_v2")
    assert final.prompt_version == prompt_v2.prompt_version == "v2"
    assert final.temperature == prompt_v2.temperature == 0.6
    assert final.top_p == prompt_v2.top_p == 0.95
    assert final.max_tool_rounds == prompt_v2.max_tool_rounds == 4
    assert final.num_ctx == prompt_v2.num_ctx
    assert final.max_output_tokens == prompt_v2.max_output_tokens
    assert final.think == prompt_v2.think


def test_previous_final_configuration_is_prompt_v2_temp0() -> None:
    profile = get_profile("prompt_v2_temp0")
    assert profile.prompt_version == "v2"
    assert profile.temperature == 0.0
    assert profile.top_p == 0.9
    assert profile.max_tool_rounds == 6
    assert set(PROFILES) == {"baseline", "prompt_v2", "prompt_v2_temp0", "final"}
