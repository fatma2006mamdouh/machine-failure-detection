"""Stage 04: smoke test, one test-set evaluation, error analysis, SHAP. Trains nothing."""
import json
import sys
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn import metrics as M
from common import *

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=130)
    plt.close()


def main():
    log = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model, prep = load()
    log += sorted({f"WARNING {str(w.message).split(' This might')[0]}" for w in caught})

    def check(ok, msg):
        log.append(("PASS " if ok else "FAIL ") + msg)
        if not ok:
            print("\n".join(log))
            sys.exit("Smoke test failed; see above.")

    d = np.load(NPZ, allow_pickle=True)
    keys = {"X_train", "X_test", "y_train", "y_test", "train_sample_weights", "feature_names"}
    check(keys <= set(d.files), f"npz keys {sorted(d.files)}")
    log += [f"INFO {k}: {d[k].shape} {d[k].dtype}" for k in d.files]
    names = [str(n) for n in prep.get_feature_names_out()]
    check(names == list(d["feature_names"]), f"transformed names/order {names}")
    check(list(prep.feature_names_in_) == FEATURES, "raw input names/order")
    check(model.n_features_in_ == d["X_test"].shape[1] == len(names), "model width")
    check(list(model.classes_) == [0, 1], "classes [0, 1]")
    train, test = split()
    check(np.allclose(prep.transform(test[FEATURES]), d["X_test"])
          and np.array_equal(test[TARGET], d["y_test"]), "rebuilt test split equals npz")
    log += [f"INFO dtype {c}: {test[c].dtype}" for c in FEATURES]
    (OUT / "smoke_test.log").write_text("\n".join(log))

    X, y = d["X_test"], d["y_test"]
    p = model.predict_proba(X)[:, 1]        # the single test-set scoring pass
    pred = (p > 0.5).astype(int)            # same decision rule as model.predict
    cm = M.confusion_matrix(y, pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    res = dict(n_test=len(y), failures=int(y.sum()), threshold=0.5,
               accuracy=M.accuracy_score(y, pred), precision=M.precision_score(y, pred),
               recall=M.recall_score(y, pred), f1=M.f1_score(y, pred),
               roc_auc=M.roc_auc_score(y, p), pr_auc=M.average_precision_score(y, p),
               brier=M.brier_score_loss(y, p), TN=tn, FP=fp, FN=fn, TP=tp,
               always_healthy_accuracy=1 - float(y.mean()),
               probability_type="raw (uncalibrated) Random Forest vote average",
               sklearn=sklearn.__version__)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    M.ConfusionMatrixDisplay(cm, display_labels=["Healthy", "Failure"]).plot(cmap="Blues")
    save("confusion_matrix.png")
    bins = pd.cut(p, [0, .1, .3, .5, .7, .9, 1], include_lowest=True)
    pd.DataFrame({"bin": bins, "p": p, "y": y}).groupby("bin", observed=False).agg(
        n=("y", "size"), mean_score=("p", "mean"), observed_rate=("y", "mean")
    ).to_csv(OUT / "reliability_table.csv")

    modes = ["TWF", "HDF", "PWF", "OSF", "RNF", "Unknown Failure Reason"]
    t = test.assign(score=p, predicted=pred,
                    outcome=np.select([(y == 1) & (pred == 1), y == 1, pred == 1],
                                      ["TP", "FN", "FP"], "TN"))
    t[t.outcome.isin(["FN", "FP"])].sort_values("score").to_csv(
        OUT / "misclassified.csv", index_label="source_row")
    fails = t[t[TARGET] == 1]
    pd.DataFrame([{"mode": m, "test_failures": int(fails[m].sum()),
                   "missed": int(((fails[m] == 1) & (fails.outcome == "FN")).sum())}
                  for m in modes]).to_csv(OUT / "errors_by_failure_mode.csv", index=False)
    t.groupby("outcome")[NUM + FEATURES[-2:] + ["score"]].median().to_csv(OUT / "outcome_medians.csv")
    pd.crosstab(t.Type, t.outcome).to_csv(OUT / "errors_by_type.csv")

    values, base = shap_failure(model, X)
    imp = pd.Series(np.abs(values).mean(0), index=names).sort_values()
    imp.sort_values(ascending=False).to_csv(OUT / "shap_global.csv", header=["mean_abs_shap"])
    imp.plot.barh(title="Global importance: mean |SHAP| (failure probability)")
    save("shap_global.png")

    pos = np.arange(len(t))
    pick = lambda o: pos[(t.outcome == o).to_numpy()]
    cases = {"missed_failure": pick("FN")[np.argmax(p[pick("FN")])],
             "caught_failure": pick("TP")[np.argmax(p[pick("TP")])],
             "healthy": pick("TN")[np.argsort(p[pick("TN")])[len(pick("TN")) // 2]]}
    local = {}
    for name, i in cases.items():
        s = pd.Series(values[i], index=names)
        s = s[s.abs().sort_values().index]
        row = t.iloc[i]
        s.plot.barh(color=np.where(s > 0, "#c0392b", "#2874a6"),
                    title=f"{name}: score {p[i]:.2f}, base {base:.2f} (red raises risk)")
        save(f"shap_local_{name}.png")
        local[name] = {"source_row": int(t.index[i]), "score": float(p[i]),
                       "inputs": {c: (row[c] if c == "Type" else float(row[c])) for c in FEATURES},
                       "modes": [m for m in modes if row[m] == 1],
                       "top_shap": {k: float(v) for k, v in s.iloc[::-1].head(4).items()}}
    (OUT / "shap_local.json").write_text(json.dumps(local, indent=2))
    print("\n".join(log))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
