import os
import sys
import time

import numpy as np
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.synthetic_dataset import transform_dataset
from utils.seeds import set_seed

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@st.composite
def edge_case_matrices(draw):
    rows = draw(st.integers(min_value=8, max_value=128))
    cols = draw(st.integers(min_value=4, max_value=64))

    base = np.array(
        draw(
            st.lists(
                st.lists(
                    st.floats(min_value=-1e9, max_value=1e9, allow_nan=False, allow_infinity=False),
                    min_size=cols,
                    max_size=cols,
                ),
                min_size=rows,
                max_size=rows,
            )
        ),
        dtype=float,
    )

    scenario = draw(st.sampled_from(["all_nan", "constant_cols", "outliers", "high_skew"]))

    if scenario == "all_nan":
        base[:] = np.nan
    elif scenario == "constant_cols":
        for c in range(cols):
            base[:, c] = float(c % 3)
    elif scenario == "outliers":
        idx_r = draw(st.integers(min_value=0, max_value=rows - 1))
        idx_c = draw(st.integers(min_value=0, max_value=cols - 1))
        base[idx_r, idx_c] = 1e12
        base[(idx_r + 1) % rows, idx_c] = -1e12
    elif scenario == "high_skew":
        rng = np.random.default_rng(draw(st.integers(min_value=0, max_value=10_000)))
        base = rng.lognormal(mean=0.0, sigma=4.0, size=(rows, cols))

    return base


@given(edge_case_matrices())
@settings(max_examples=25, suppress_health_check=[HealthCheck.too_slow])
def test_property_transform_handles_randomized_edge_cases(data):
    transformed = transform_dataset(data)

    assert transformed.shape == data.shape
    assert np.isfinite(transformed).all(), "Transform produced non-finite values"
    assert np.max(np.abs(transformed)) <= 5.0 + 1e-9, "Clipping bound violated"



def _pipeline_once(seed, data, clip=5.0):
    set_seed(seed)
    return transform_dataset(data, clip=clip)



def test_deterministic_reproducibility_same_seed_same_input_same_config():
    rng = np.random.default_rng(123)
    data = rng.normal(size=(128, 32))

    out1 = _pipeline_once(seed=777, data=data, clip=4.0)
    out2 = _pipeline_once(seed=777, data=data, clip=4.0)

    assert np.array_equal(out1, out2), "Pipeline is non-deterministic under identical conditions"



def test_statistical_drift_guard_preserves_nontrivial_variance():
    rng = np.random.default_rng(321)
    data = rng.lognormal(mean=0.5, sigma=2.5, size=(256, 24))

    before_var = np.var(data, axis=0)
    transformed = transform_dataset(data)
    after_var = np.var(transformed, axis=0)

    nonconstant = before_var > 1e-12
    assert nonconstant.any(), "Synthetic test data unexpectedly constant"

    assert float(np.mean(after_var)) > 0.05, "Variance collapsed after transform"
    assert np.all(after_var[nonconstant] > 0.05), "Per-feature variance collapsed"



def test_performance_budget_medium_dataset_runtime():
    rng = np.random.default_rng(999)
    data = rng.normal(size=(2000, 256))

    start = time.perf_counter()
    transformed = transform_dataset(data)
    elapsed = time.perf_counter() - start

    assert transformed.shape == data.shape
    assert elapsed < 1.5, f"Performance budget exceeded: {elapsed:.4f}s"
