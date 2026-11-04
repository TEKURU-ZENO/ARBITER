"""Fleiss' Kappa for inter-rater agreement across multiple judges."""

from typing import Dict, List, Sequence, Union
import numpy as np


def compute_fleiss_kappa(
    ratings_matrix: Union[np.ndarray, List[List[Union[int, str]]]]
) -> float:
    """Compute Fleiss' Kappa for multi-judge ensemble agreement.

    Args:
        ratings_matrix: Array-like of shape (N_items, N_judges) where each entry
            is a categorical judgment (e.g. 'pass', 'fail', 1, 2, 3), OR
            a contingency count table of shape (N_items, K_categories) where entry (i, j)
            is the count of raters who assigned item i to category j.

    Returns:
        float: Fleiss' Kappa score in [-1.0, 1.0].
    """
    matrix = np.asarray(ratings_matrix)
    if matrix.ndim != 2:
        raise ValueError("ratings_matrix must be a 2D array or list of lists.")

    n_rows, n_cols = matrix.shape
    if n_rows == 0 or n_cols == 0:
        return 1.0

    # Check if input is raw categorical ratings (N_items, N_judges)
    # or already category count contingency table (integers summing to n_judges)
    if matrix.dtype.kind in ["U", "S", "O"] or not np.issubdtype(matrix.dtype, np.integer):
        # Build contingency table from raw judgments
        unique_categories = sorted(list(np.unique(matrix)))
        k_categories = len(unique_categories)
        if k_categories <= 1:
            return 1.0

        cat_to_idx = {cat: idx for idx, cat in enumerate(unique_categories)}
        table = np.zeros((n_rows, k_categories), dtype=np.int64)
        for i in range(n_rows):
            for j in range(n_cols):
                table[i, cat_to_idx[matrix[i, j]]] += 1
    else:
        # Check if rows sum to a constant (contingency table) or if it's raw numeric categories
        row_sums = np.sum(matrix, axis=1)
        if np.all(row_sums == row_sums[0]) and np.all(matrix >= 0) and n_cols > 2 and row_sums[0] > 1:
            table = matrix.astype(np.int64)
        else:
            # Raw numerical category IDs
            unique_categories = sorted(list(np.unique(matrix)))
            k_categories = len(unique_categories)
            if k_categories <= 1:
                return 1.0

            cat_to_idx = {cat: idx for idx, cat in enumerate(unique_categories)}
            table = np.zeros((n_rows, k_categories), dtype=np.int64)
            for i in range(n_rows):
                for j in range(n_cols):
                    table[i, cat_to_idx[matrix[i, j]]] += 1

    N, k = table.shape
    n = np.sum(table[0, :])  # number of judges per item
    if n <= 1:
        raise ValueError(f"Fleiss' Kappa requires at least 2 judges per item (got {n}).")

    # p_j: proportion of all assignments to the j-th category
    p_j = np.sum(table, axis=0) / (N * n)
    p_e_bar = np.sum(p_j ** 2)

    # P_i: extent of agreement among raters on the i-th subject
    p_i = (np.sum(table ** 2, axis=1) - n) / (n * (n - 1))
    p_bar = np.mean(p_i)

    if np.isclose(p_e_bar, 1.0):
        return 1.0

    kappa = (p_bar - p_e_bar) / (1.0 - p_e_bar)
    return float(np.clip(kappa, -1.0, 1.0))
