"""Reproducible multi-domain, leakage-TPR/FPR, streaming scale, and comparative VeriPattern benchmarks."""

from veripattern.benchmarks.challenge_suite import run_leakage_challenge_suite
from veripattern.benchmarks.external_suite import run_external_leakage_benchmark
from veripattern.benchmarks.scientific_suite import (
    run_feature_engineering_and_mixed_benchmark,
    run_leakage_auditor_benchmark,
    run_streaming_and_scale_benchmark,
)
from veripattern.benchmarks.suite import run_all_benchmarks

__all__ = [
    "run_all_benchmarks",
    "run_external_leakage_benchmark",
    "run_feature_engineering_and_mixed_benchmark",
    "run_leakage_auditor_benchmark",
    "run_leakage_challenge_suite",
    "run_streaming_and_scale_benchmark",
]
