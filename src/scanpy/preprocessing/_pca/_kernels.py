from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from fast_array_utils.numba import njit

if TYPE_CHECKING:
    from numpy.typing import DTypeLike, NDArray


@njit
def _csr_gram(
    data: NDArray,
    indices: NDArray,
    indptr: NDArray,
    out: NDArray,
) -> None:
    """Accumulate upper triangle of ``X.T @ X`` into ``out``.

    Single-threaded; releases the GIL so dask's threaded scheduler can run
    multiple blocks concurrently. Requires CSR ``indices`` sorted within each
    row (the CSR convention).
    """
    n_rows = indptr.shape[0] - 1
    for i in range(n_rows):
        row_start = indptr[i]
        row_end = indptr[i + 1]
        for k in range(row_start, row_end):
            jk = indices[k]
            vk = data[k]
            for l in range(k, row_end):
                out[jk, indices[l]] += vk * data[l]
    for i in range(out.shape[0]):
        for j in range(i):
            out[i, j] = out[j, i]


def csr_gram_dense(
    data: NDArray,
    indices: NDArray,
    indptr: NDArray,
    n_features: int,
    dtype: DTypeLike,
) -> NDArray:
    """Compute the full dense gram matrix ``X.T @ X`` for a CSR ``X``."""
    out = np.zeros((n_features, n_features), dtype=dtype)
    _csr_gram(data, indices, indptr, out)
    return out
