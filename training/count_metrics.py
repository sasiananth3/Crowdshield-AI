"""Counting errors in people per image. No model or dataset access."""
import numpy as np


def metrics(errors):
    return dict(n=len(errors), mae=float(np.abs(errors).mean()),
                rmse=float(np.sqrt(np.square(errors).mean())))


def summarize(names, truth, predictions, bootstrap=False):
    y = np.asarray(truth, dtype=float)
    p = np.asarray(predictions, dtype=float)
    if (not len(names) or len(set(names)) != len(names) or
            y.shape != (len(names),) or p.shape != y.shape or
            not np.isfinite(y).all() or not np.isfinite(p).all()):
        raise ValueError("Require one finite prediction and count per unique image")
    e = p - y
    result = metrics(e)
    result["density"] = {}
    for name, mask in [("sparse", y < 50), ("medium", (y >= 50) & (y < 200)),
                       ("dense", y >= 200)]:
        if mask.any():
            result["density"][name] = dict(
                **metrics(e[mask]), squared_error_share=float(
                    (e[mask] ** 2).sum() / max((e ** 2).sum(), 1e-30)))
    result["worst"] = [
        dict(image=names[i], truth=float(y[i]), prediction=float(p[i]), error=float(e[i]))
        for i in np.argsort(-abs(e), kind="stable")[:10]]
    if bootstrap:
        rng = np.random.default_rng(2027)
        draws = rng.choice(e, (10000, len(e)))
        result["ci95"] = {
            key: np.quantile(values, [.025, .975]).tolist()
            for key, values in [("mae", abs(draws).mean(1)),
                                ("rmse", np.sqrt((draws ** 2).mean(1)))]}
    return result
