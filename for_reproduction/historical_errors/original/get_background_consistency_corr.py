#!/usr/bin/env python3
"""
Calculate correlation between VBench background consistency scores and human overall alignment scores.

This script computes SRCC (Spearman Rank Correlation Coefficient),
PLCC (Pearson Linear Correlation Coefficient), and KRCC (Kendall Rank Correlation Coefficient)
to evaluate how well VBench background consistency metric aligns with human annotations.

Correlation Metrics:
- SRCC: Measures monotonic relationship based on ranks
- PLCC: Measures linear relationship between variables
- KRCC: Measures ordinal association based on concordant/discordant pairs
"""

import json
import numpy as np
from scipy import stats
from typing import Dict, List, Tuple


def load_json(filepath: str) -> dict:
    """Load JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_vbench_scores(vbench_data: dict) -> Dict[str, float]:
    """Extract sample scores from VBench evaluation results.
    
    Args:
        vbench_data: VBench evaluation JSON data
        
    Returns:
        Dictionary with keys as 'model/video_id' format and values as scores
    """
    return vbench_data.get('sample_scores', {})


def extract_human_scores(human_data: dict, metric: str = 'background_consistency') -> Dict[str, float]:
    """Extract human scores for a specific metric.
    
    Args:
        human_data: Human scores JSON data
        metric: Metric name to extract (default: 'background consistency')
        
    Returns:
        Dictionary with keys as 'model/video_id' format and values as human scores
    """
    scores = {}
    for model, videos in human_data.items():
        for video_id, metrics in videos.items():
            key = f"{model}/{video_id}"
            if metric in metrics:
                scores[key] = metrics[metric]
    return scores


def compute_correlations(vbench_scores: Dict[str, float], 
                         human_scores: Dict[str, float]) -> Tuple[float, float, float]:
    """Compute SRCC, PLCC, and KRCC between VBench and human scores.
    
    Args:
        vbench_scores: VBench evaluation scores
        human_scores: Human annotation scores
        
    Returns:
        Tuple of (SRCC, PLCC, KRCC) correlation coefficients
    """
    # Find common keys (model/video_id pairs)
    common_keys = sorted(set(vbench_scores.keys()) & set(human_scores.keys()))
    
    if not common_keys:
        print("Warning: No matching keys found between VBench and human scores!")
        return None, None, None
    
    # Extract paired scores
    vbench_values = np.array([vbench_scores[k] for k in common_keys])
    human_values = np.array([human_scores[k] for k in common_keys])
    
    print(f"\nMatched {len(common_keys)} samples for correlation analysis")
    print(f"Sample keys (first 5): {common_keys[:5]}")
    
    # Compute correlations
    # SRCC: Spearman Rank Correlation (rank-based, measures monotonic relationship)
    srcc, srcc_pvalue = stats.spearmanr(vbench_values, human_values)
    
    # PLCC: Pearson Linear Correlation (measures linear relationship)
    plcc, plcc_pvalue = stats.pearsonr(vbench_values, human_values)
    
    # KRCC: Kendall Rank Correlation (ordinal association)
    krcc, krcc_pvalue = stats.kendalltau(vbench_values, human_values)
    
    return srcc, plcc, krcc


def main():
    """Main function to compute background consistency correlations."""
    # File paths
    vbench_file = "../locot2v_bench/results/vbench_eval/eval_background_consistency.json"
    human_file = "../data/human_scores.json"
    
    print("=" * 70)
    print("VBench Background consistency vs Human Overall Alignment Correlation Analysis")
    print("=" * 70)
    
    # Load data
    print(f"\nLoading VBench data from: {vbench_file}")
    vbench_data = load_json(vbench_file)
    vbench_scores = extract_vbench_scores(vbench_data)
    print(f"Loaded {len(vbench_scores)} VBench background consistency scores")
    
    print(f"\nLoading human data from: {human_file}")
    human_data = load_json(human_file)
    human_scores = extract_human_scores(human_data, metric='background_consistency')
    print(f"Loaded {len(human_scores)} human background consistency scores")
    
    # Compute correlations
    srcc, plcc, krcc = compute_correlations(vbench_scores, human_scores)
    
    # Display results
    print("\n" + "=" * 70)
    print("Correlation Results (Background consistency)")
    print("=" * 70)
    print(f"\n{'Metric':<25} {'Coefficient':<15} {'Interpretation'}")
    print("-" * 70)
    print(f"{'SRCC (Spearman):':<25} {srcc:<15.4f} Rank correlation (monotonic)")
    print(f"{'PLCC (Pearson):':<25} {plcc:<15.4f} Linear correlation")
    print(f"{'KRCC (Kendall):':<25} {krcc:<15.4f} Ordinal association")
    print("-" * 70)
    
    # Summary
    print("\nSummary:")
    print(f"- SRCC = {srcc:.4f}: {'Strong' if abs(srcc) > 0.7 else 'Moderate' if abs(srcc) > 0.4 else 'Weak'} {'positive' if srcc > 0 else 'negative'} correlation")
    print(f"- PLCC = {plcc:.4f}: {'Strong' if abs(plcc) > 0.7 else 'Moderate' if abs(plcc) > 0.4 else 'Weak'} {'positive' if plcc > 0 else 'negative'} correlation")
    print(f"- KRCC = {krcc:.4f}: {'Strong' if abs(krcc) > 0.7 else 'Moderate' if abs(krcc) > 0.4 else 'Weak'} {'positive' if krcc > 0 else 'negative'} correlation")
    print("=" * 70)


if __name__ == "__main__":
    main()
