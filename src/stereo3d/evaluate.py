"""Metrics on a fixed reference mask. Rejected pixels count against coverage, never silently dropped."""
import numpy as np


def evaluate(pred, gt, mask):
    """mask = reference-valid evaluation region. Accepted = finite prediction inside mask.
    MAE and bad-2 are computed over accepted pixels; bad2_all treats rejected pixels as errors."""
    n = int(mask.sum())
    acc = mask & np.isfinite(pred)
    err = np.abs(pred[acc] - gt[acc])
    return dict(n_ref=n, n_accepted=int(acc.sum()),
                coverage_pct=100.0 * acc.sum() / n,
                mae_px=float(err.mean()) if err.size else float("nan"),
                bad2_pct=float(100.0 * (err > 2).mean()) if err.size else float("nan"),
                bad2_all_pct=float(100.0 * ((err > 2).sum() + (n - acc.sum())) / n))
