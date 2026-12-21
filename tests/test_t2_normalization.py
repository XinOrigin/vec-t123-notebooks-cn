'''Tests for T2 raw-count detection and consistent log1p normalization.'''

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np

from vec_nb_helpers import (
    detect_expression_scale,
    load_task_pair,
    normalize_t2_expression_pair,
)


def _raw_counts_adata(counts: np.ndarray) -> ad.AnnData:
    counts = np.asarray(counts, dtype=np.float32)
    a = ad.AnnData(X=counts.copy())
    a.var_names = [f'Gene_{i}' for i in range(counts.shape[1])]
    return a


def _expected_log1p(counts: np.ndarray, target_sum: float = 10_000.0) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    totals = counts.sum(axis=1, keepdims=True)
    scaled = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    return np.log1p(scaled * target_sum)


def test_t2_raw_count_pair_is_normalized_consistently():
    ref_counts = np.array(
        [[10, 0, 2], [0, 0, 0], [5, 8, 1]], dtype=np.float32
    )
    tgt_counts = np.array(
        [[3, 12, 1], [7, 2, 9], [0, 4, 6]], dtype=np.float32
    )
    ref = _raw_counts_adata(ref_counts)
    tgt = _raw_counts_adata(tgt_counts)

    ref_norm, tgt_norm, meta = normalize_t2_expression_pair(ref, tgt)

    assert meta['reference_scale'] == 'raw_counts'
    assert meta['target_scale'] == 'raw_counts'
    assert meta['normalization_applied'] is True
    assert meta['reference_normalized'] is True
    assert meta['target_normalized'] is True
    assert meta['target_sum'] == 10_000.0

    np.testing.assert_allclose(
        ref_norm.X, _expected_log1p(ref_counts), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        tgt_norm.X, _expected_log1p(tgt_counts), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_array_equal(ref.X, ref_counts)
    np.testing.assert_array_equal(tgt.X, tgt_counts)
    assert detect_expression_scale(ref_norm) == 'log1p'
    assert detect_expression_scale(tgt_norm) == 'log1p'


def test_t2_log1p_pair_is_not_double_transformed():
    ref_counts = np.array([[10, 0, 2], [5, 8, 1]], dtype=np.float32)
    tgt_counts = np.array([[3, 12, 1], [7, 2, 9]], dtype=np.float32)
    ref_log = _expected_log1p(ref_counts).astype(np.float32)
    tgt_log = _expected_log1p(tgt_counts).astype(np.float32)
    ref = ad.AnnData(X=ref_log.copy())
    tgt = ad.AnnData(X=tgt_log.copy())

    ref_norm, tgt_norm, meta = normalize_t2_expression_pair(ref, tgt)

    assert meta['reference_scale'] == 'log1p'
    assert meta['target_scale'] == 'log1p'
    assert meta['normalization_applied'] is False
    np.testing.assert_allclose(ref_norm.X, ref_log, rtol=0, atol=0)
    np.testing.assert_allclose(tgt_norm.X, tgt_log, rtol=0, atol=0)


def test_load_task_pair_normalizes_raw_t2_samples_before_scoring(tmp_path: Path):
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    ref_counts = np.array([[10, 0, 2], [5, 8, 1]], dtype=np.float32)
    tgt_counts = np.array([[3, 12, 1], [7, 2, 9]], dtype=np.float32)
    _raw_counts_adata(ref_counts).write_h5ad(data_dir / 'sample_heart_9.25.h5ad')
    _raw_counts_adata(tgt_counts).write_h5ad(data_dir / 'sample_heart_9.5.h5ad')

    ref, tgt, source_tag = load_task_pair('T2', veckit_dir=tmp_path)

    assert source_tag.startswith('veckit_sample:')
    np.testing.assert_allclose(
        ref.X, _expected_log1p(ref_counts), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        tgt.X, _expected_log1p(tgt_counts), rtol=1e-6, atol=1e-6
    )
    assert detect_expression_scale(ref) == 'log1p'
    assert detect_expression_scale(tgt) == 'log1p'
