# Possible errors that can occur during the pipeline execution

# error that occurs when a stage of the pipeline fails
class StageError(Exception):
    def __init__(self, stage, reason):
        self.stage = stage
        self.reason = reason
        super().__init__(f"Stage '{stage}' failed: {reason}.")