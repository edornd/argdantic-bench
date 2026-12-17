"""The error that backend operations raise."""


class BackendError(Exception):
    """
    An operation cannot complete because of its input or the backend state.

    The message is one line. Each CLI variant shows it as its own "failed" output.
    """
