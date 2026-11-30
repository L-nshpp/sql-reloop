"""Opt-in actor feedback for unchanged base SQL; preserve evaluator decisions."""

from __future__ import annotations

VERSION = "explicit_base_sql_feedback_v1"
BASE_PASS_SUMMARY = (
    "The results match because this candidate is the original base SQL after SQL normalization. "
    "This is not a rewrite and does not establish any performance improvement. "
    "Do not submit the original base SQL. Propose a different, semantics-preserving rewrite "
    "and call compare_sql on the complete rewritten SQL. Changes only to whitespace, "
    "capitalization or comments do not count. After a rewritten candidate passes, "
    "submit that exact checked rewrite."
)
BASE_REJECTION_SUMMARY = (
    "Submission rejected: this SQL is the original base SQL after SQL normalization, "
    "and you have not checked a different rewrite. The earlier PASS only confirmed "
    "result consistency; it did not mean the original SQL was an acceptable rewrite. "
    "Do not submit the original SQL again or repeatedly request the same schema. "
    "Use the available schema and plan to propose a different, semantics-preserving rewrite, "
    "call compare_sql, and submit the exact rewritten SQL only after it passes. "
    "If you cannot find a rewrite within the remaining budget, the controller will handle fallback."
)


def install(benchmark, sql_identity):
    """Wrap this evaluator instance without altering global tools or acceptance rules."""
    if getattr(benchmark, "_base_sql_feedback_version", None) == VERSION:
        return benchmark
    original = benchmark.EpisodeTools

    class ExplicitBaseFeedbackTools(original):
        def call(self, name, arguments):
            result, done = super().call(name, arguments)
            if name == "submit_sql" and result.get("status") == "EXPLORATION_REQUIRED":
                result = {
                    **result,
                    "summary": BASE_REJECTION_SUMMARY,
                    "reason": "UNCHANGED_BASE_SQL",
                    "feedback_version": VERSION,
                }
            elif name == "compare_sql" and result.get("status") == "PASS":
                try:
                    unchanged = sql_identity(arguments["sql"]) == self.base_identity
                except Exception:
                    unchanged = False
                if unchanged:
                    result = {
                        **result,
                        "summary": BASE_PASS_SUMMARY,
                        "candidate_is_base_sql": True,
                        "feedback_version": VERSION,
                    }
            return result, done

    benchmark.EpisodeTools = ExplicitBaseFeedbackTools
    benchmark._base_sql_feedback_version = VERSION
    return benchmark
