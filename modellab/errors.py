"""Diagnostics that are safe to show without exposing inputs or runtime data."""


class UserError(ValueError):
    """An expected failure with a message authored by modellab."""
