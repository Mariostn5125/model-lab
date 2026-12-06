"""Load synthetic hardware profile examples or user-supplied TOML profiles.

Budgets are explicit configuration, not measured hardware capacity. CUDA targets
and architecture constraints express requirements, not verified compatibility.
"""

from pathlib import Path
import tomllib

from modellab.domain import HardwareProfile, ValidationError

MAX_PROFILE_BYTES = 1024**2


def load_profile(path: str | Path) -> HardwareProfile:
    """Load one strict versioned profile; filesystem errors propagate normally."""
    source = Path(path)
    try:
        with source.open("rb") as stream:
            raw = stream.read(MAX_PROFILE_BYTES + 1)
        if len(raw) > MAX_PROFILE_BYTES:
            raise ValidationError("profile exceeds size limit")
        data = tomllib.loads(raw.decode("utf-8"))
        return HardwareProfile.from_dict(data)
    except (tomllib.TOMLDecodeError, ValidationError) as error:
        raise ValidationError(f"{source.name}: {error}") from error
    except (ValueError, RecursionError):
        raise ValidationError(f"{source.name}: invalid TOML encoding, number or nesting") from None


def load_profiles(directory: str | Path) -> list[HardwareProfile]:
    """Load *.toml in filename order, rejecting ambiguous profile IDs."""
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(root)
    profiles = [load_profile(path) for path in sorted(root.glob("*.toml"))]
    seen: set[str] = set()
    for profile in profiles:
        if profile.id in seen:
            raise ValidationError(f"duplicate hardware profile id: {profile.id}")
        seen.add(profile.id)
    return profiles
