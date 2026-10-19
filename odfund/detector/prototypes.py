"""Support prototypes: plain, area-pyramid and whitened (Fisher).

The whitened pyramid prototype is the paper's default; the ablation in the
experiments section turns the whitening and the shrinkage rule off here."""

from __future__ import annotations

import numpy as np


def patch_labels(boxes, grid, core=0.35, margin=1.15):
    """+1 near a box centre, 0 clear background, -1 ambiguous ring."""
    lab = np.zeros((grid, grid), np.int8)
    if len(boxes) == 0:
        return lab
    ys, xs = np.mgrid[0:grid, 0:grid]
    px, py = (xs + 0.5) / grid, (ys + 0.5) / grid
    for cx, cy, w, h in boxes:
        near = (np.abs(px - cx) <= margin * w / 2) & (np.abs(py - cy) <= margin * h / 2)
        lab[near & (lab == 0)] = -1
        c = (np.abs(px - cx) <= core * w) & (np.abs(py - cy) <= core * h)
        if not c.any():
            c[int(cy * grid) % grid, int(cx * grid) % grid] = True
        lab[c] = 1
    return lab


def area_to_core(area_pct: float) -> float:
    """Box-area percentage -> the `core` radius producing it.

    `patch_labels` tests |px - cx| <= core * w, a multiple of the FULL box
    side, so the positive region spans 2*core of the width and (2*core)^2 of
    the area. Area is the interpretable quantity, so the ladder is specified
    in area and converted here.
    """
    return float(np.sqrt(area_pct / 100.0) / 2.0)


def prototype(flat, ls):
    """unit(mean positive) - unit(mean background). None if either side is empty.

    Both means are normalised before subtracting so the margin does not depend
    on how many patches happened to fall in each group.
    """
    pos, neg = flat[ls == 1], flat[ls == 0]
    if len(pos) < 2 or len(neg) < 2:
        return None
    pp = pos.mean(0) / (np.linalg.norm(pos.mean(0)) + 1e-9)
    pn = neg.mean(0) / (np.linalg.norm(neg.mean(0)) + 1e-9)
    return pp - pn


def pyramid_prototype(flat, label_list):
    """Mean of the unit-normalised prototypes from several positive radii.

    One prototype per radius, each L2-normalised before averaging so a radius
    cannot dominate through its norm alone. Averaging prototypes is equivalent
    to averaging the score maps they produce (the score is linear in the
    prototype), so this costs one dot product per radius and nothing else.

    The point is not accuracy -- it is that a fixed ladder removes the need to
    select a radius on the evaluation set. Returns None if every radius was
    degenerate; skips individually degenerate ones.
    """
    ps = [p for ls in label_list if (p := prototype(flat, ls)) is not None]
    if not ps:
        return None
    return np.mean([p / (np.linalg.norm(p) + 1e-9) for p in ps], axis=0)


def _ledoit_wolf_shrinkage(observations: np.ndarray) -> float:
    """Analytic shrinkage intensity for a covariance estimated from few rows.

    Ledoit and Wolf's well-conditioned estimator picks the weight that
    minimises expected squared error against the true covariance, given only
    the sample.  It approaches 1 when rows are scarce relative to dimensions
    and 0 when they are plentiful, which is exactly the behaviour a support
    set needs: one annotated image cannot support a full covariance, forty
    can.  With the weight at 1 the covariance becomes a multiple of the
    identity and the whitened prototype reduces to the plain mean-difference
    direction, so this interpolates rather than switching.
    """
    observations = np.asarray(observations, dtype=np.float64)
    n_rows, n_features = observations.shape
    if n_rows < 2:
        return 1.0
    covariance = observations.T @ observations / n_rows
    mean_eigenvalue = np.trace(covariance) / n_features
    # ||S||_F^2 and sum_k ||x_k||^4 give beta without ever forming the n
    # per-row outer products explicitly.
    covariance_sq_norm = float(np.sum(covariance**2))
    row_sq_norms = np.einsum("ij,ij->i", observations, observations)
    beta = (float(np.sum(row_sq_norms**2)) / n_rows - covariance_sq_norm) / (
        n_rows * n_features)
    delta = (covariance_sq_norm
             - 2 * mean_eigenvalue * np.trace(covariance)
             + n_features * mean_eigenvalue**2) / n_features
    if delta <= 0:
        return 1.0
    return float(np.clip(beta / delta, 0.0, 1.0))


def whitened_prototype(flat, ls, shrinkage="auto"):
    """Fisher direction Sigma^-1 (mu_pos - mu_neg). None if either side is empty.

    `prototype` scores a token by its cosine to the difference of the two class
    means, which treats every feature direction as equally informative.  In a
    canopy the dominant direction of token variance is foliage, so leaves keep
    a large positive response and the score field grows a broad intermediate
    mode between background and fruit.  Dividing by the support token
    covariance removes exactly that shared direction, which collapses the
    intermediate mode and restores the two-population structure Otsu assumes.

    The covariance is estimated from at most a few thousand tokens in several
    hundred dimensions, so it is shrunk toward its own scaled identity before
    inversion; `shrinkage` is the weight of that identity.  A one-shot episode
    carries about as many tokens as there are dimensions while a forty-shot
    episode carries fifty times more, so a fixed weight either over-shrinks the
    large episodes or leaves the small ones ill-conditioned.  "auto" therefore
    scales the weight by how far the tokens fall short of the dimensions they
    must span; "ledoit-wolf" uses the analytic intensity instead, and a float
    fixes it.
    """
    pos, neg = flat[ls == 1], flat[ls == 0]
    if len(pos) < 2 or len(neg) < 2:
        return None
    mean_difference = (pos.mean(0) - neg.mean(0)).astype(np.float64)
    observations = np.concatenate([pos, neg]).astype(np.float64)
    observations -= observations.mean(0)
    if shrinkage == "ledoit-wolf":
        intensity = _ledoit_wolf_shrinkage(observations)
    elif shrinkage == "auto":
        # Shrink by how far the labelled tokens fall short of the dimensions
        # they have to span: one support image cannot determine a full
        # covariance and is pulled most of the way back to the plain mean
        # difference, forty barely at all.  Ledoit-Wolf is not usable here --
        # it shrinks toward a scaled identity, and token covariance is far too
        # anisotropic for that target, so it returns a near-zero intensity
        # exactly where the estimate is weakest.
        n_rows, n_features = observations.shape
        intensity = n_features / (n_features + n_rows)
    else:
        intensity = float(shrinkage)
    covariance = observations.T @ observations / len(observations)
    width = covariance.shape[0]
    covariance = ((1 - intensity) * covariance
                  + intensity * np.trace(covariance) / width * np.eye(width))
    direction = np.linalg.solve(covariance, mean_difference)
    return (direction / (np.linalg.norm(direction) + 1e-9)).astype(np.float32)


def logistic_prototype(flat, ls, c=1.0):
    """Linear-probe direction: a class-balanced logistic regression on tokens.

    The ablation's "standard readout" control.  It sees exactly the tokens and
    labels the whitened prototype sees, but fits its direction by iterative
    maximum likelihood rather than in closed form.  The intercept is dropped:
    Otsu is invariant to a shift of the score field.
    """
    from sklearn.linear_model import LogisticRegression

    pos, neg = flat[ls == 1], flat[ls == 0]
    if len(pos) < 2 or len(neg) < 2:
        return None
    x = np.concatenate([pos, neg]).astype(np.float32)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    probe = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
    direction = probe.fit(x, y).coef_[0]
    return (direction / (np.linalg.norm(direction) + 1e-9)).astype(np.float32)


def logistic_pyramid_prototype(flat, label_list, c=1.0):
    """`pyramid_prototype` over the same radius ladder, with a linear probe."""
    ps = [p for ls in label_list
          if (p := logistic_prototype(flat, ls, c)) is not None]
    if not ps:
        return None
    return np.mean([p / (np.linalg.norm(p) + 1e-9) for p in ps], axis=0)


def whitened_pyramid_prototype(flat, label_list, shrinkage="auto"):
    """`pyramid_prototype` over the same radius ladder, whitened per radius.

    The ladder is kept for the same reason as in `pyramid_prototype`: it
    removes the need to select a positive radius on the evaluation set.
    """
    ps = [p for ls in label_list
          if (p := whitened_prototype(flat, ls, shrinkage)) is not None]
    if not ps:
        return None
    return np.mean([p / (np.linalg.norm(p) + 1e-9) for p in ps], axis=0)
