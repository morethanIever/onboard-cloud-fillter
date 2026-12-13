import numpy as np

NAMES = ["clear", "thick", "thin", "shadow"]
N = 4


class Evaluator:
    def __init__(self):
        self.cm = np.zeros((N, N), np.int64)      # rows = truth, cols = prediction

    def update(self, pred, true):
        pred = np.asarray(pred).ravel().astype(np.int64)
        true = np.asarray(true).ravel().astype(np.int64)
        ok = (true < N) & (pred >= 0) & (pred < N)    # skip ignore / no-data pixels
        self.cm += np.bincount(N * true[ok] + pred[ok], minlength=N * N).reshape(N, N)

    def iou(self):
        tp = np.diag(self.cm)
        return tp / np.maximum(self.cm.sum(0) + self.cm.sum(1) - tp, 1)

    def group_prf(self, group):
        """Precision, recall, F1 after merging the classes in `group` into one."""
        g = list(group)
        tp = self.cm[np.ix_(g, g)].sum()
        fp = self.cm[:, g].sum() - tp
        fn = self.cm[g, :].sum() - tp
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
        return p, r, 2 * p * r / max(p + r, 1e-12)

    def summary(self):
        iou = self.iou()
        out = {f"iou_{n}": round(float(v), 4) for n, v in zip(NAMES, iou)}
        out["miou"] = round(float(iou.mean()), 4)
        for name, g in [("cloud", [1, 2]), ("shadow", [3]), ("notusable", [1, 2, 3])]:
            p, r, f = self.group_prf(g)
            out[f"{name}_p"], out[f"{name}_r"], out[f"{name}_f1"] = (round(float(v), 4) for v in (p, r, f))
        return out