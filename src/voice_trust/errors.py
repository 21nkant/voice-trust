"""Exceptions that map to documented exit codes.

Messages must never contain raw trace values: they are printed to CI logs.
"""


class VoiceTrustError(Exception):
    """Base class for expected failures (exit code 2)."""


class InputError(VoiceTrustError):
    """The trace input is unreadable, malformed, or of an unsupported version."""


class ConfigError(VoiceTrustError):
    """The trusted evaluator configuration is invalid."""


class IncomparableError(VoiceTrustError):
    """Two runs cannot be meaningfully compared."""


class EgressBlocked(VoiceTrustError):
    """Code running inside the process attempted network or subprocess access."""
