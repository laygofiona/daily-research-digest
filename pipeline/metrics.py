"""Metrics for the pipeline execution.

Each run has one runMetrics object, printed to the console when the run ends (it could
later be exported, e.g. with OpenTelemetry to Grafana Cloud). It holds:
- paper counts: fetched (before any filtering), selected (after filtering), summarized
- llm_metrics: one llmMetrics per function that calls an LLM, keyed by function name
- stage_metrics: one stageMetrics per pipeline stage, in the order they ran
- error_metrics: every errorMetrics from every stage
- total time taken and total cost (sum of all LLM calls)

Error messages follow the log policy in pipeline.logging_config: they never include an
exception's own message.
"""

# pylint: disable=invalid-name  # class names are camelCase

import logging
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from pipeline.errors import StageError
from pipeline.logging_config import RedactingFilter, describe_error, http_status


@dataclass
class errorMetrics:
    """An error encountered during the pipeline execution."""

    error_message: str
    function_name: str
    stage_name: str
    status_code: int | None = None


@dataclass
class stageMetrics:
    """Time taken by, and errors encountered in, one stage of the pipeline."""

    stage_name: str
    time_taken: float = 0.0
    errors: list[errorMetrics] = field(default_factory=list)

    def add_error_metric(self, error_metric: errorMetrics):
        """Add an error to the stage."""
        self.errors.append(error_metric)

    @contextmanager
    def timer(self):
        """Measure the time taken by the stage."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.time_taken = time.perf_counter() - start


@dataclass
class llmMetrics:  # pylint: disable=too-many-instance-attributes
    """Usage of one function that calls an LLM, summed over all of its calls."""

    function_name: str
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    total_requests: int = 0
    time_taken: float = 0.0
    total_cost: float = 0.0  # USD
    # calls with no known price, which total_cost therefore leaves out
    unpriced_calls: int = 0

    @contextmanager
    def timer(self):
        """Add the time taken by one LLM call (including its retries)."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.time_taken += time.perf_counter() - start

    def record_usage(self, usage, model):
        """Add the usage (a pydantic-ai RunUsage) of one successful LLM call."""
        self.model = model or ""
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.total_tokens += usage.total_tokens
        self.total_requests += usage.requests
        # pydantic-ai prices the call itself; None means it doesn't know the model's price
        if usage.cost is None:
            self.unpriced_calls += 1
        else:
            self.total_cost += float(usage.cost)


class _StageErrorCollector(logging.Handler):
    """Adds every error the pipeline logs during a stage to that stage's metrics.

    Most steps log a failure and carry on, so listening to the log catches them all
    without each except block having to report its error separately.
    """

    def __init__(self, stage: stageMetrics):
        super().__init__(level=logging.ERROR)
        self.stage = stage
        self.seen: list[BaseException] = []
        self.addFilter(RedactingFilter())

    def emit(self, record):
        # logging calls this automatically for each error
        # pipeline code logs through the root logger; skip third-party libraries
        if record.name != "root":
            return
        # the exception being handled by the except block that is logging, if any
        exc = sys.exc_info()[1]
        self.add(exc, record.getMessage(), record.funcName)

    def add(self, exc, message, function_name):
        """Record an error, unless it only repeats one that is already recorded."""
        # builds the error metrics object and stores it
        if exc is not None:
            if self._already_recorded(exc):
                return
            self.seen.append(exc)
        self.stage.add_error_metric(
            errorMetrics(
                error_message=message,
                function_name=function_name,
                stage_name=self.stage.stage_name,
                status_code=http_status(exc),
            )
        )

    def _already_recorded(self, exc):
        # a StageError with no cause sums up failures that were logged before it
        if isinstance(exc, StageError) and exc.__cause__ is None and self.stage.errors:
            return True
        while exc is not None:
            if any(exc is seen for seen in self.seen):
                return True
            exc = exc.__cause__
        return False


@dataclass
class runMetrics:  # pylint: disable=too-many-instance-attributes
    """Metrics for the entire pipeline execution."""

    papers_fetched: int = 0
    papers_selected: int = 0
    papers_summarized: int = 0
    llm_metrics: dict[str, llmMetrics] = field(default_factory=dict)
    stage_metrics: list[stageMetrics] = field(default_factory=list)
    error_metrics: list[errorMetrics] = field(default_factory=list)
    total_time_taken: float = 0.0
    total_cost: float = 0.0

    @contextmanager
    def timer(self):
        """Measure the time taken by the entire run."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.total_time_taken = time.perf_counter() - start

    @contextmanager
    def stage(self, stage_name: str):
        """Time a stage and collect its errors, including one that ends it."""
        stage = stageMetrics(stage_name)
        self.stage_metrics.append(stage)
        collector = _StageErrorCollector(stage)
        root_logger = logging.getLogger()
        root_logger.addHandler(collector)
        try:
            with stage.timer():
                yield stage
        except Exception as e:
            collector.add(e, describe_error(e), stage_name)
            raise
        finally:
            root_logger.removeHandler(collector)
            self.error_metrics.extend(stage.errors)

    def populate_llm_metrics(self, functions: list[str]):
        """Create an empty llmMetrics for each function that calls an LLM."""
        for function_name in functions:
            self.llm_metrics.setdefault(function_name, llmMetrics(function_name))

    def compute_total_cost(self):
        """Set total_cost to the sum of all LLM calls."""
        self.total_cost = sum(m.total_cost for m in self.llm_metrics.values())

    def print_summary(self):
        """Print the metrics to the console."""
        self.compute_total_cost()
        lines = [
            "",
            "========== Run metrics ==========",
            f"Papers: {self.papers_fetched} fetched, {self.papers_selected} selected, "
            f"{self.papers_summarized} summarized",
            f"Total time: {self.total_time_taken:.1f}s",
            f"Total LLM cost: ${self.total_cost:.6f}",
        ]
        unpriced = sum(m.unpriced_calls for m in self.llm_metrics.values())
        if unpriced:
            lines.append(f"  (excludes {unpriced} LLM calls with no known price)")

        lines += [
            "",
            f"{'LLM function':<30}{'requests':>9}{'input':>10}{'output':>10}"
            f"{'total':>10}{'time':>9}{'cost':>12}",
        ]
        for m in self.llm_metrics.values():
            lines.append(
                f"{m.function_name:<30}{m.total_requests:>9}{m.input_tokens:>10}"
                f"{m.output_tokens:>10}{m.total_tokens:>10}{m.time_taken:>8.1f}s"
                f"{f'${m.total_cost:.6f}':>12}"
            )

        lines += ["", f"{'Stage':<30}{'time':>9}{'errors':>9}"]
        for s in self.stage_metrics:
            lines.append(f"{s.stage_name:<30}{s.time_taken:>8.1f}s{len(s.errors):>9}")

        lines += ["", f"Errors: {len(self.error_metrics)}"]
        for e in self.error_metrics:
            status = f" (status {e.status_code})" if e.status_code is not None else ""
            lines.append(
                f"  [{e.stage_name}] {e.function_name}{status}: {e.error_message}"
            )
        lines.append("=================================")
        print("\n".join(lines), flush=True)
