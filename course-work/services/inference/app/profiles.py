"""Named inference profiles used by the UI and by evaluation runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Profile:
    """A fixed combination of prompt and generation parameters."""

    name: str
    description: str
    prompt_version: str
    temperature: float
    top_p: float
    max_tool_rounds: int
    num_ctx: int
    max_output_tokens: int
    think: bool


PROFILES: dict[str, Profile] = {
    "baseline": Profile(
        name="baseline",
        description="Short prompt v1, sampling enabled, four SQL tool rounds.",
        prompt_version="v1",
        temperature=0.6,
        top_p=0.95,
        max_tool_rounds=4,
        num_ctx=4096,
        max_output_tokens=512,
        think=False,
    ),
    "prompt_v2": Profile(
        name="prompt_v2",
        description="Prompt v2 with definitions, rules, answer format, and query patterns; sampling enabled, four SQL tool rounds.",
        prompt_version="v2",
        temperature=0.6,
        top_p=0.95,
        max_tool_rounds=4,
        num_ctx=4096,
        max_output_tokens=512,
        think=False,
    ),
    "prompt_v2_temp0": Profile(
        name="prompt_v2_temp0",
        description="Prompt v2 with deterministic decoding and a larger SQL tool budget (previous final configuration).",
        prompt_version="v2",
        temperature=0.0,
        top_p=0.9,
        max_tool_rounds=6,
        num_ctx=4096,
        max_output_tokens=512,
        think=False,
    ),
    "final": Profile(
        name="final",
        description="Final profile: prompt v2 with sampling enabled and four SQL tool rounds (same configuration as prompt_v2).",
        prompt_version="v2",
        temperature=0.6,
        top_p=0.95,
        max_tool_rounds=4,
        num_ctx=4096,
        max_output_tokens=512,
        think=False,
    ),
}


class UnknownProfileError(KeyError):
    """Raised when a client asks for a profile that is not configured."""


def get_profile(name: str) -> Profile:
    """Return a configured profile by name or raise :class:`UnknownProfileError`."""
    try:
        return PROFILES[name]
    except KeyError as exc:
        raise UnknownProfileError(name) from exc


def describe_profiles(model: str) -> list[dict[str, object]]:
    """Return JSON-serializable profile metadata including the active model."""
    return [{**asdict(profile), "model": model} for profile in PROFILES.values()]
