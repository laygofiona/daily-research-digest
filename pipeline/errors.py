"""Possible errors that can occur during the pipeline execution."""


# error that occurs when a stage of the pipeline fails
class StageError(Exception):
    """Raised when a pipeline stage fails; carries the stage name and the reason."""

    def __init__(self, stage, reason):
        self.stage = stage
        self.reason = reason
        super().__init__(f"Stage '{stage}' failed: {reason}.")
