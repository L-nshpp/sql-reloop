"""Admission is retryable infrastructure state, never model/SQL feedback."""


class QueuePending(TimeoutError):
    def __init__(self, resource, message):
        super().__init__(message)
        self.resource = resource
