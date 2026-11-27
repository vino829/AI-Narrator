"""Automatic quality checks for generated segments (P3).

Metric definitions and limitations: docs/reference/qa_metrics.md.
"""

from .evaluator import QA_VERSION, Evaluator, badness, failures

__all__ = ["QA_VERSION", "Evaluator", "badness", "failures"]
