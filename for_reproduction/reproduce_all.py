"""Produce all offline tables and figures or select one experiment."""
import argparse
from importlib import import_module

TASKS = {
    "main_results": "main_results.get_main_results",
    "category_results": "category_results.results",
    "sub_dimensions": "sub_dimensions.results",
    "dq_inference": "sub_dimensions.check_dq",
    "human_alignment": "human_alignment.get_correlations",
    "figure_04_recalculated": "human_alignment.figure_04",
    "dimension_correlations": "dimension_correlations.results",
    "benchmark_comparison": "benchmark_comparison.results",
    "temporal_complexity": "temporal_complexity.results",
    "prompt_statistics": "prompt_statistics.results",
    "complexity_analysis": "complexity_analysis.results",
    "case_study": "case_study.results",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=TASKS)
    parser_inputs = parser.parse_args().only
    for task in parser_inputs or TASKS:
        print(f"Running {task}", flush=True)
        import_module("experiments." + TASKS[task]).run()

    if not parser_inputs:
        from verify_results import main as verify

        verify()


if __name__ == "__main__":
    main()
