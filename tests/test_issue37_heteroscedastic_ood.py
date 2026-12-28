"""Regression tests for heteroscedastic OOD calibration (openevidence/meridian#37)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score

from meridian import MERIDIAN
from meridian._incremental import _merge_ood_state_append
from meridian.ood import fit_ood_state


def _heteroscedastic_fixture(
    seed: int,
    *,
    ratio: float = 5.0,
    p_tight: float = 0.70,
    dim: int = 30,
    metric: str = "euclidean",
    ood_sigma: float = 15.0,
):
    rng = np.random.default_rng(seed)
    n_ref = 1000
    n_t = int(round(n_ref * p_tight))
    n_d = n_ref - n_t
    if metric == "euclidean":
        sig_t = 0.5
        sig_d = sig_t * ratio
        c_t = np.zeros(dim, dtype=np.float32)
        c_d = np.zeros(dim, dtype=np.float32)
        c_d[0] = 30.0 * max(1.0, ratio / 5.0)
        X_ref = np.vstack([
            c_t + rng.normal(0.0, sig_t, (n_t, dim)),
            c_d + rng.normal(0.0, sig_d, (n_d, dim)),
        ]).astype(np.float32)
        X_id_diff = (c_d + rng.normal(0.0, sig_d, (200, dim))).astype(np.float32)
        X_id_tight = (c_t + rng.normal(0.0, sig_t, (200, dim))).astype(np.float32)
        shift = np.zeros(dim, dtype=np.float32)
        shift[1] = ood_sigma * sig_t
        X_ood = (c_t + shift + rng.normal(0.0, sig_t, (200, dim))).astype(np.float32)
    else:
        c_t = np.zeros(dim, dtype=np.float32)
        c_t[0] = 10.0
        c_d = np.zeros(dim, dtype=np.float32)
        c_d[1] = 10.0
        X_ref = np.vstack([
            c_t + rng.normal(0.0, 0.15, (n_t, dim)),
            c_d + rng.normal(0.0, 0.15 * ratio, (n_d, dim)),
        ]).astype(np.float32)
        X_id_diff = (c_d + rng.normal(0.0, 0.15 * ratio, (200, dim))).astype(np.float32)
        X_id_tight = (c_t + rng.normal(0.0, 0.15, (200, dim))).astype(np.float32)
        c_o = np.zeros(dim, dtype=np.float32)
        c_o[0] = 10.0
        c_o[2] = 2.0
        X_ood = (c_o + rng.normal(0.0, 0.15, (200, dim))).astype(np.float32)
    return X_ref, X_id_tight, X_id_diff, X_ood


def test_issue37_verbatim_heteroscedastic_ood():
    """Diffuse in-distribution queries must stay supported while 15-sigma OOD near tight cluster scores OOD."""
    for seed in (0, 1, 2):
        X_ref, X_tight, X_diff, X_ood = _heteroscedastic_fixture(seed, ratio=5.0, p_tight=0.70, dim=30)
        m = MERIDIAN(device="cpu", n_epochs=60, seed=seed).fit(X_ref)
        assert "st_s" not in m._ood_state
        r_diff = m.transform_with_diagnostics(X_diff, compute_ift=False)
        r_tight = m.transform_with_diagnostics(X_tight, compute_ift=False)
        r_ood = m.transform_with_diagnostics(X_ood, compute_ift=False)

        y = np.concatenate([np.zeros(len(X_diff)), np.ones(len(X_ood))])
        auc_nov = float(roc_auc_score(y, np.concatenate([r_diff["novelty"], r_ood["novelty"]])))
        auc_sup = float(roc_auc_score(y, -np.concatenate([r_diff["in_dist_support"], r_ood["in_dist_support"]])))
        assert auc_nov >= 0.999, f"seed={seed} diffuse-vs-OOD AUROC={auc_nov:.4f}"
        assert auc_sup >= 0.995, f"seed={seed} support AUROC={auc_sup:.4f}"
        assert float(r_diff["in_dist_support"].mean()) >= 0.88
        assert float(r_tight["in_dist_support"].mean()) >= 0.88
        assert float(r_ood["in_dist_support"].mean()) <= 0.05


@pytest.mark.parametrize(
    "ratio,p_tight,metric",
    [
        (2.0, 0.70, "euclidean"),
        (2.5, 0.70, "euclidean"),
        (5.0, 0.30, "euclidean"),
        (5.0, 0.70, "cosine"),
    ],
)
def test_heteroscedastic_swept_ratios_splits_and_cosine(ratio, p_tight, metric):
    X_ref, X_tight, X_diff, X_ood = _heteroscedastic_fixture(
        7, ratio=ratio, p_tight=p_tight, dim=30, metric=metric, ood_sigma=10.0,
    )
    m = MERIDIAN(metric=metric, device="cpu", n_epochs=60, seed=7).fit(X_ref)
    X_id = np.vstack([X_tight, X_diff])
    r_id = m.transform_with_diagnostics(X_id, compute_ift=False)
    r_ood = m.transform_with_diagnostics(X_ood, compute_ift=False)
    y = np.concatenate([np.zeros(len(X_id)), np.ones(len(X_ood))])
    auc = float(roc_auc_score(y, np.concatenate([r_id["novelty"], r_ood["novelty"]])))
    assert auc >= 0.99, f"ratio={ratio} p={p_tight} metric={metric} AUROC={auc:.4f}"
    assert float(r_id["in_dist_support"].mean()) >= 0.88
    assert float(r_ood["in_dist_support"].mean()) <= 0.05


def test_rare_reference_subpopulation_keeps_high_support():
    """A 5% diffuse reference cluster stays supported while an unseen cluster gets near-zero support."""
    rng = np.random.default_rng(13)
    D = 30
    c_main = np.zeros(D, dtype=np.float32)
    c_rare = np.zeros(D, dtype=np.float32)
    c_rare[0] = 25.0
    c_ood = np.zeros(D, dtype=np.float32)
    c_ood[1] = 25.0
    X_ref = np.vstack([
        c_main + rng.normal(0.0, 0.5, (950, D)),
        c_rare + rng.normal(0.0, 1.5, (50, D)),
    ]).astype(np.float32)
    X_id_rare = (c_rare + rng.normal(0.0, 1.5, (150, D))).astype(np.float32)
    X_ood = (c_ood + rng.normal(0.0, 0.5, (150, D))).astype(np.float32)

    m = MERIDIAN(device="cpu", n_epochs=60, seed=13).fit(X_ref)
    r_rare = m.transform_with_diagnostics(X_id_rare, compute_ift=False)
    r_ood = m.transform_with_diagnostics(X_ood, compute_ift=False)
    y = np.concatenate([np.zeros(len(X_id_rare)), np.ones(len(X_ood))])
    auc = float(roc_auc_score(y, np.concatenate([r_rare["novelty"], r_ood["novelty"]])))
    assert auc >= 0.995
    assert float(r_rare["in_dist_support"].mean()) >= 0.88
    assert float(r_ood["in_dist_support"].mean()) <= 0.05


def test_heteroscedastic_partial_fit_preserves_ood_calibration():
    """Incremental partial_fit appends must preserve scale-invariant local-isolation OOD calibration."""
    X_ref, _, X_diff, X_ood = _heteroscedastic_fixture(21, ratio=5.0, p_tight=0.70, dim=30)
    m = MERIDIAN(device="cpu", n_epochs=60, seed=21).fit(X_ref)
    X_more = X_diff[:100]
    m.partial_fit(X_more, freeze_reference=True)
    assert "st_s" not in m._ood_state
    r_diff = m.transform_with_diagnostics(X_diff[100:], compute_ift=False)
    r_ood = m.transform_with_diagnostics(X_ood, compute_ift=False)
    y = np.concatenate([np.zeros(len(X_diff[100:])), np.ones(len(X_ood))])
    auc = float(roc_auc_score(y, np.concatenate([r_diff["novelty"], r_ood["novelty"]])))
    assert auc >= 0.999
    assert float(r_diff["in_dist_support"].mean()) >= 0.88
    assert float(r_ood["in_dist_support"].mean()) <= 0.05


def test_legacy_v0270_ood_state_compatibility(tmp_path):
    """Saved pre-0.27.1 checkpoints containing st_s still load, score, and append cleanly."""
    import meridian._arrays as xp

    rng = np.random.default_rng(5)
    X_ref = rng.normal(0.0, 1.0, (120, 8)).astype(np.float32)
    X_q = rng.normal(0.0, 1.0, (20, 8)).astype(np.float32)
    m = MERIDIAN(device="cpu", n_epochs=30, seed=5).fit(X_ref)
    m._ood_state["st_s"] = (0.0, 1.0)
    ckpt = tmp_path / "legacy_v0270.meridian"
    m.save(str(ckpt))
    m_loaded = MERIDIAN.load(str(ckpt))
    assert "st_s" in m_loaded._ood_state
    res = m_loaded.transform_with_diagnostics(X_q, compute_ift=False)
    assert np.all(np.isfinite(res["novelty"])) and np.all(np.isfinite(res["in_dist_support"]))

    idx = xp.as_tensor(rng.integers(0, 120, (10, 15)), dtype=xp.long)
    d = xp.as_tensor(rng.uniform(0.5, 2.0, (10, 15)), dtype=xp.float32)
    merged_legacy = _merge_ood_state_append(m_loaded._ood_state, idx, d)
    assert "st_s" in merged_legacy and len(merged_legacy["null"]) == 130
    fresh = fit_ood_state(
        xp.as_tensor(rng.integers(0, 50, (50, 10)), dtype=xp.long),
        xp.as_tensor(rng.uniform(0.5, 2.0, (50, 10)), dtype=xp.float32),
    )
    assert "st_s" not in fresh
    merged_fresh = _merge_ood_state_append(
        fresh,
        xp.as_tensor(rng.integers(0, 50, (8, 10)), dtype=xp.long),
        xp.as_tensor(rng.uniform(0.5, 2.0, (8, 10)), dtype=xp.float32),
    )
    assert "st_s" not in merged_fresh and len(merged_fresh["null"]) == 58


def test_precomputed_edgeless_and_valid_mask_ood():
    """Precomputed graphs with valid mask and zero-edge query rows still mark edgeless rows OOD."""
    rng = np.random.default_rng(9)
    n = 60
    X = rng.normal(0.0, 1.0, (n, 6)).astype(np.float32)
    D = np.linalg.norm(X[:, None] - X[None, :], axis=2).astype(np.float32)
    np.fill_diagonal(D, 0.0)
    m = MERIDIAN(metric="precomputed", device="cpu", n_epochs=30, seed=9).fit(csr_matrix(D))
    Q = csr_matrix(np.vstack([D[0], np.zeros(n, dtype=np.float32)]))
    res = m.transform_with_diagnostics(Q, compute_ift=False)
    assert float(res["in_dist_support"][1]) == 0.0
    assert float(res["novelty"][1]) > float(m._ood_state["null"][-1].item())
    assert float(res["in_dist_support"][0]) > 0.5


def test_duplicate_majority_zero_distance_graph_does_not_collapse_mad():
    """Direct/precomputed graphs with >=50% exact-zero rows must not collapse MAD to 1e-6."""
    import meridian._arrays as xp
    from meridian.ood import score_ood

    rng = np.random.default_rng(0)
    n, k = 400, 15
    idx = np.zeros((n, k), dtype=np.int64)
    d = np.zeros((n, k), dtype=np.float32)
    for i in range(300):
        idx[i] = (np.arange(1, k + 1) + i) % 300
        d[i] = 0.0
    for i in range(300, 400):
        idx[i] = 300 + ((np.arange(1, k + 1) + i) % 100)
        d[i] = rng.uniform(0.9, 1.1, k)
    st = fit_ood_state(xp.as_tensor(idx, dtype=xp.long), xp.as_tensor(d, dtype=xp.float32))
    assert st["st_i"][1] > 1e-3, f"MAD collapsed under 75% zero-distance ties: {st['st_i']}"
    qi = xp.as_tensor(np.tile(np.arange(300, 300 + k), (40, 1)), dtype=xp.long)
    qd_id = xp.as_tensor(rng.uniform(0.9, 1.1, (20, k)).astype(np.float32))
    qd_oo = xp.as_tensor(np.full((20, k), 10.0, dtype=np.float32))
    nov, sup = score_ood(qi, xp.cat([qd_id, qd_oo], dim=0), st)
    nov_np, sup_np = nov.numpy(), sup.numpy()
    auc = float(roc_auc_score(np.concatenate([np.zeros(20), np.ones(20)]), nov_np))
    assert auc == 1.0
    assert float(sup_np[:20].mean()) > 0.85
    assert float(sup_np[20:].mean()) < 0.05


def test_extreme_float32_scale_ratio_stays_finite_in_fit_score_and_append():
    """Extreme 1e35 / 1e-5 float32 distance ratios must not overflow log_iso to +inf."""
    import meridian._arrays as xp
    from meridian.ood import score_ood

    n, k = 60, 10
    idx = np.tile(np.arange(k, dtype=np.int64), (n, 1))
    for i in range(k):
        idx[i, i] = k + i
    d = np.full((n, k), 1e-5, dtype=np.float32)
    d[30:] = 1e35
    st = fit_ood_state(xp.as_tensor(idx, dtype=xp.long), xp.as_tensor(d, dtype=xp.float32))
    assert np.all(np.isfinite(st["null"].numpy()))
    d_new = np.full((5, k), 1e35, dtype=np.float32)
    idx_new = np.tile(np.arange(k, dtype=np.int64), (5, 1))
    st2 = _merge_ood_state_append(st, xp.as_tensor(idx_new, dtype=xp.long), xp.as_tensor(d_new, dtype=xp.float32))
    assert np.all(np.isfinite(st2["null"].numpy()))
    nov, sup = score_ood(xp.as_tensor(idx_new, dtype=xp.long), xp.as_tensor(d_new, dtype=xp.float32), st)
    assert np.all(np.isfinite(nov.numpy())) and np.all(np.isfinite(sup.numpy()))
