"""Train the rehab coach models from dataset.csv (made by build_dataset.py).

Run: python train_model.py   (options: --help)
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from features import DeviationFeatures, TEMPO_FEATURES, feature_info, is_3d_feature

META = {"source", "session", "person", "exercise", "camera", "label", "fault",
        "rep", "side", "t_start", "t_end", "direction", "lighting"}
MIN_REPS = 30
MODEL_TYPES = ("logistic", "logistic_dev", "boost")
FEATURE_SETS = ("2D", "3D", "2D+3D")

warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")
warnings.filterwarnings("ignore", message="All-NaN slice encountered")
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Skipping features without any observed values")
warnings.filterwarnings("ignore", message="The groups parameter is ignored")


class Tee:
    """Writes to the console and keeps a copy (for the per-exercise results file)."""

    def __init__(self, console):
        import io
        self.console, self.copy = console, io.StringIO()

    def write(self, text):
        self.console.write(text)
        self.copy.write(text)
        return len(text)

    def flush(self):
        self.console.flush()


def drop_empty():
    """Drops features with no values, or a single value, in the training data."""
    from features import DropEmpty
    return DropEmpty()


def make_model(kind="boost"):
    """Pipeline for one model type: logistic, logistic_dev or boost."""
    from sklearn.pipeline import make_pipeline
    if kind.startswith("logistic"):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        first = [DeviationFeatures()] if kind == "logistic_dev" else []
        return make_pipeline(*first, drop_empty(), SimpleImputer(strategy="median"),
                             StandardScaler(),
                             LogisticRegression(C=0.1, class_weight="balanced",
                                                max_iter=5000))
    from sklearn.ensemble import HistGradientBoostingClassifier
    return make_pipeline(drop_empty(), HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=8,
        l2_regularization=1.0, class_weight="balanced", random_state=0))


def cv_groups(rows):
    """What cross-validation keeps apart: people, or (with fewer than 3 people) sets."""
    if rows["person"].nunique() >= 3 or "session" not in rows:
        return rows["person"].rename("person")
    return rows["session"].astype(str).rename("set")


def make_cv(groups, y):
    """Cross-validation folds: by person (3+ people), else by set."""
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
    n = groups.nunique()
    if groups.name == "set" and n >= 3:
        folds = max(2, min(5, n, int(y.value_counts().min())))
        return (StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=0),
                f"split by set ({n} sets, 1 person): tested on whole sets not used in "
                "training; does not show accuracy on new people")
    if groups.name != "set" and n >= 3:
        return GroupKFold(n_splits=min(5, n)), f"split by person ({n} people)"
    folds = max(2, min(5, int(y.value_counts().min())))
    return (StratifiedKFold(n_splits=folds, shuffle=True, random_state=0),
            "NOT split by person or set (too few): overestimates accuracy")


def cv_predict(X, y, groups, method="predict", kind="boost"):
    """Cross-validated predictions for every rep."""
    from sklearn.model_selection import cross_val_predict
    cv, note = make_cv(groups, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return cross_val_predict(make_model(kind), X, y, groups=groups, cv=cv,
                                 method=method), note


def sensor_of(feature):
    """Pose, Accel or Gyro, for a feature name."""
    return feature_info(feature)[0]


def feature_sets(features):
    """Name -> feature list. IMU features are in every set."""
    imu = [f for f in features if sensor_of(f) in ("Accel", "Gyro")]
    pose = [f for f in features if f not in imu]
    if not any(is_3d_feature(f) for f in pose):
        return {"2D": features}
    return {
        "2D": [f for f in pose if not is_3d_feature(f)] + imu,
        "3D": [f for f in pose if is_3d_feature(f) or f in TEMPO_FEATURES] + imu,
        "2D+3D": features,
    }


def threshold_for(y, proba, args):
    """The threshold the trainer uses: 0.5 unless asked to tune it."""
    if args.max_false_alarm is None and not args.tune_threshold:
        return 0.5
    return choose_threshold(y, proba, args.max_false_alarm)


def choose_threshold(y, proba, max_false_alarm=None):
    """Threshold on p(correct): reps below it are flagged."""
    y = np.asarray(y)
    grid = np.round(np.linspace(0.05, 0.95, 91), 2)
    good, bad = proba[y == 1], proba[y == 0]
    best, best_key = 0.5, None
    for t in grid:
        false_alarm = float(np.mean(good < t)) if len(good) else 0.0
        caught = float(np.mean(bad < t)) if len(bad) else 0.0
        if max_false_alarm is not None:
            if false_alarm <= max_false_alarm:
                best = t
            continue
        key = ((caught + 1 - false_alarm) / 2, -abs(t - 0.5))
        if best_key is None or key > best_key:
            best, best_key = t, key
    return float(best)


def report_threshold(y, proba, threshold, label):
    """Print how many bad reps a threshold catches and good reps it passes."""
    from sklearn.metrics import balanced_accuracy_score
    y = np.asarray(y)
    flagged = proba < threshold
    bad, good = y == 0, y == 1
    print(f"    {label}: balanced accuracy "
          f"{balanced_accuracy_score(y, (~flagged).astype(int)):.3f}; "
          f"incorrect reps caught {int((flagged & bad).sum())}/{int(bad.sum())}, "
          f"correct reps passed {int((~flagged & good).sum())}/{int(good.sum())}")


def compare_configs(part, sets, set_names, kinds):
    """Cross-validated p(correct) for every feature set x model type."""
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    y, groups = part["label"].astype(int), cv_groups(part)
    results, note = [], ""
    for set_name in set_names:
        cols = sets[set_name]
        for kind in kinds:
            proba, note = cv_predict(part[cols], y, groups, "predict_proba", kind)
            proba = proba[:, 1]
            results.append({"set": set_name, "kind": kind, "cols": cols, "proba": proba,
                            "auc": roc_auc_score(y, proba),
                            "bal": balanced_accuracy_score(y, (proba >= 0.5).astype(int))})
    return results, note


def pick_best(results):
    """Best ROC AUC; differences under 0.01 are noise at this data size, so among models that close, prefer fewer features, then the simpler model."""
    top = max(r["auc"] for r in results)
    return min((r for r in results if r["auc"] >= top - 0.01),
               key=lambda r: (len(r["cols"]), MODEL_TYPES.index(r["kind"])))


def nested_estimate(part, sets, set_names, kinds, args):
    """Honest score of the whole procedure (choose model + threshold, then train)."""
    from collections import Counter
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    y, groups = part["label"].astype(int), cv_groups(part)
    if groups.nunique() < 4:
        print(f"  honest (nested) estimate: skipped (needs 4+ {groups.name}s)")
        return None
    outer, _ = make_cv(groups, y)
    proba = np.full(len(y), np.nan)
    flagged = np.zeros(len(y), bool)
    chosen = Counter()
    for train, test in outer.split(np.zeros(len(y)), y, groups):
        inner = part.iloc[train].reset_index(drop=True)
        results, _ = compare_configs(inner, sets, set_names, kinds)
        best = pick_best(results)
        threshold = threshold_for(inner["label"].astype(int), best["proba"], args)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model = make_model(best["kind"]).fit(inner[best["cols"]],
                                                 inner["label"].astype(int))
            p = model.predict_proba(part.iloc[test][best["cols"]])[:, 1]
        proba[test], flagged[test] = p, p < threshold
        chosen[f"{best['set']}/{best['kind']}"] += 1
    bad, good = (y == 0).to_numpy(), (y == 1).to_numpy()
    bal = balanced_accuracy_score(y, (~flagged).astype(int))
    auc = roc_auc_score(y, proba)
    print(f"  honest (nested) estimate, model and threshold chosen without the test "
          f"{groups.name}s:")
    print(f"    ROC AUC {auc:.3f}, balanced accuracy {bal:.3f}; "
          f"incorrect reps caught {int((flagged & bad).sum())}/{int(bad.sum())}, "
          f"correct reps passed {int((~flagged & good).sum())}/{int(good.sum())}")
    out = {"nested_roc_auc": float(auc), "nested_balanced_accuracy": float(bal)}
    for source in sorted(part["source"].unique()):
        mask = (part["source"] == source).to_numpy()
        if part["source"].nunique() > 1 and y[mask].nunique() == 2:
            ok = (~flagged[mask]).astype(int) == y[mask].to_numpy()
            out[f"nested_roc_auc_on_{source}"] = float(roc_auc_score(y[mask], proba[mask]))
            print(f"    on {source:8s} accuracy {ok.mean():.3f}, "
                  f"ROC AUC {out[f'nested_roc_auc_on_{source}']:.3f} ({mask.sum()} reps)")
    print(f"    chosen per fold: {dict(chosen)}")
    return out


def accuracy_breakdown(part, y, proba, flagged, threshold):
    """Print accuracy per data source, camera and view; returns AUC per source."""
    from sklearn.metrics import roc_auc_score
    views = part["camera"].astype(str)
    if "direction" in part and part["direction"].fillna("").astype(str).str.len().any():
        views = views + " / direction " + part["direction"].fillna("").astype(str)
    breakdown = [("source", part["source"]), ("camera", part["camera"]), ("view", views)]
    by_source = {}
    for column, values in breakdown:
        names = sorted(values.unique())
        if column != "source" and len(names) < 2:
            continue
        if column == "view" and views.nunique() == part["camera"].nunique():
            continue
        for value in names:
            mask = (values == value).to_numpy()
            ok = (~flagged[mask]).astype(int) == y[mask].to_numpy()
            line = (f"    accuracy on {value:8s} {ok.mean():.3f} ({mask.sum()} reps, "
                    f"threshold {threshold:.2f})")
            if y[mask].nunique() == 2:
                line += f", ROC AUC {roc_auc_score(y[mask], proba[mask]):.3f}"
                if column == "source" and part["source"].nunique() > 1:
                    by_source[f"cv_roc_auc_on_{value}"] = float(
                        roc_auc_score(y[mask], proba[mask]))
            print(line)
    return by_source


def train_correctness(part, sets, args):
    """Compare feature sets and model types; return (model, cols, threshold, info)."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
    y = part["label"].astype(int)
    set_names = [s for s in sets if args.features in ("auto", s)]
    if not set_names:
        print(f"  ! feature set {args.features} not available "
              f"(no 3D columns: rebuild dataset.csv); using 2D")
        set_names = ["2D"]
    kinds = [k for k in MODEL_TYPES if args.model_type in ("auto", k)]

    # Compare every feature set x model type, keep the best
    results, note = compare_configs(part, sets, set_names, kinds)
    print(f"  correctness model, cross-validation {note}:")
    if len(results) > 1:
        print("    features  model         features#  ROC AUC  balanced acc (at 0.5)")
        for r in results:
            print(f"    {r['set']:8s}  {r['kind']:12s}  {len(r['cols']):9d}  "
                  f"{r['auc']:.3f}    {r['bal']:.3f}")
    best = pick_best(results)
    proba, cols = best["proba"], best["cols"]
    if len(results) > 1:
        print(f"    -> using {best['set']} features with {best['kind']}")
    # Accuracy and threshold
    pred = (proba >= 0.5).astype(int)
    print(f"    accuracy {accuracy_score(y, pred):.3f}, balanced accuracy "
          f"{balanced_accuracy_score(y, pred):.3f}, ROC AUC {roc_auc_score(y, proba):.3f}")
    report_threshold(y, proba, 0.5, "threshold 0.50")
    threshold = threshold_for(y, proba, args)
    if threshold != 0.5:
        how = (f"flags at most {args.max_false_alarm:.0%} of correct reps"
               if args.max_false_alarm is not None else "best balance")
        report_threshold(y, proba, threshold, f"threshold {threshold:.2f} ({how})")

    # Accuracy per data source, camera and view
    flagged = proba < threshold
    by_source = accuracy_breakdown(part, y, proba, flagged, threshold)
    info = {"feature_set": best["set"], "model_type": best["kind"],
            "cv_balanced_accuracy": float(balanced_accuracy_score(
                y, (~flagged).astype(int))),
            "cv_roc_auc": float(best["auc"]), **by_source}
    # Honest estimate, then fit the final model on all reps
    if args.nested and len(results) > 1:
        info.update(nested_estimate(part, sets, set_names, kinds, args) or {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = make_model(best["kind"]).fit(part[cols], y)
    return model, cols, threshold, info


def sensor_comparison(part, features):
    """Balanced accuracy with pose only, IMU only, and both, on IMU reps."""
    from sklearn.metrics import balanced_accuracy_score
    imu_rows = part[part["gyro_mag_mean"].notna()] if "gyro_mag_mean" in part else part.iloc[:0]
    pose_cols = [f for f in features if sensor_of(f) == "Pose"]
    if pose_cols and len(imu_rows):
        imu_rows = imu_rows[imu_rows[pose_cols].notna().any(axis=1)]
    y = imu_rows["label"].astype(int) if len(imu_rows) else None
    if len(imu_rows) < MIN_REPS or y.nunique() < 2:
        print("  sensor comparison: skipped (needs 30+ reps with IMU data, both labels)")
        return {}
    groups = {
        "pose only": [f for f in features if sensor_of(f) == "Pose"],
        "IMU only": [f for f in features if sensor_of(f) in ("Accel", "Gyro")],
        "pose + IMU": features,
    }
    people = imu_rows["person"].nunique()
    print(f"  sensor comparison on {len(imu_rows)} reps with IMU from {people} "
          f"{'person' if people == 1 else 'people'} (balanced accuracy):")
    scores = {}
    for name, cols in groups.items():
        if not cols:
            continue
        pred, note = cv_predict(imu_rows[cols], y, cv_groups(imu_rows))
        scores[name] = float(balanced_accuracy_score(y, pred))
        print(f"    {name:11s} {scores[name]:.3f}")
    print(f"    (cross-validation {note})")
    return {"sensor_" + k.replace(" + ", "_plus_").replace(" ", "_"): v
            for k, v in scores.items()}


def train_faults(part, features):
    """Multi-class model naming the mistake. Returns (model, classes) or None."""
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    rows = part[(part["label"] == 1) | (part["fault"].fillna("") != "")].copy()
    with_faults = set(rows.loc[rows["fault"].fillna("") != "", "person"])
    rows = rows[rows["person"].isin(with_faults)]
    rows["target"] = np.where(rows["label"] == 1, "correct", rows["fault"].fillna(""))
    faults = sorted(set(rows["target"]) - {"correct"})
    if len(faults) < 2:
        print(f"  fault model: skipped (record sets of at least two different faults; "
              f"found {faults or 'none'})")
        return None
    counts = rows["target"].value_counts()
    if counts.min() < 8:
        print(f"  fault model: skipped (need 8+ reps per class; have {counts.to_dict()})")
        return None
    X, y = rows[features], rows["target"]
    pred, note = cv_predict(X, y, cv_groups(rows))
    classes = sorted(y.unique())
    print(f"  fault model ({', '.join(classes)}), trained on the {len(with_faults)} "
          f"{'person' if len(with_faults) == 1 else 'people'} with named mistakes, "
          f"cross-validation {note}:")
    fault_bal = float(balanced_accuracy_score(y, pred))
    print(f"    balanced accuracy {fault_bal:.3f}")
    if rows["source"].nunique() > 1:
        for source in sorted(rows["source"].unique()):
            mask = (rows["source"] == source).to_numpy()
            print(f"    on {source:8s} balanced accuracy "
                  f"{balanced_accuracy_score(y[mask], pred[mask]):.3f} ({mask.sum()} reps)")
    matrix = pd.DataFrame(confusion_matrix(y, pred, labels=classes),
                          index=[f"true {c}" for c in classes], columns=classes)
    print("    " + matrix.to_string().replace("\n", "\n    "))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return make_model().fit(X, y), classes, fault_bal


def reference_ranges(part, features):
    """Median and robust spread of each feature over correct reps."""
    correct = part[part["label"] == 1]
    ref = {}
    for f in features:
        v = correct[f].dropna()
        if len(v) < 5:
            continue
        spread = 1.4826 * float(np.median(np.abs(v - v.median())))
        ref[f] = {"median": float(v.median()), "scale": max(spread, 1e-6),
                  "p10": float(v.quantile(0.1)), "p90": float(v.quantile(0.9))}
    return ref


def reference_curves(part):
    """Median angle curve over a correct rep (start -> end), per joint angle."""
    from features import ANGLE_COLUMNS, SHAPE_POINTS
    correct = part[part["label"] == 1]
    curves = {}
    for column in ANGLE_COLUMNS:
        name = column.replace("_deg", "")
        cols = [f"{name}_shape{i}" for i in range(SHAPE_POINTS)]
        if all(c in correct for c in cols):
            values = correct[cols].dropna()
            if len(values) >= 5:
                curves[column] = [float(v) for v in values.median()]
    return curves


def parse_args():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default="dataset.csv")
    parser.add_argument("--exercise", help="train only this exercise")
    parser.add_argument("--out", default="models", help="folder for trained models")
    parser.add_argument("--importance", action="store_true",
                        help="print the features the correctness model relies on most")
    parser.add_argument("--features", choices=("auto",) + FEATURE_SETS, default="auto",
                        help="feature set (default: compare all, keep the best)")
    parser.add_argument("--model-type", choices=("auto",) + MODEL_TYPES, default="auto",
                        help="model type (default: compare both, keep the best)")
    parser.add_argument("--max-false-alarm", type=float, metavar="SHARE",
                        help="pick the threshold that flags at most this share of "
                             "correct reps, e.g. 0.2 (default: best balance)")
    parser.add_argument("--tune-threshold", action="store_true",
                        help="tune the threshold for the best balance instead of using "
                             "0.5 (unreliable with few people)")
    parser.add_argument("--no-nested", dest="nested", action="store_false",
                        help="skip the honest (nested) estimate, which takes a few "
                             "minutes per exercise")
    parser.add_argument("--sources", nargs="+", metavar="SOURCE",
                        help="only these data sources: own, rehab24, uci_wle "
                             "(default: own and rehab24)")
    parser.add_argument("--results", default="results",
                        help="folder for the saved results (one subfolder per run)")
    parser.add_argument("--rehab-camera", choices=("both", "cam17", "cam18"), default="both",
                        help="REHAB24-6 camera(s) to train on; your own sessions are "
                             "always used")
    return parser.parse_args()


def load_data(args):
    """Read dataset.csv and keep the chosen data sources and cameras."""
    data_path = Path(args.data)
    if not data_path.exists() and (Path(__file__).resolve().parent / args.data).exists():
        data_path = Path(__file__).resolve().parent / args.data
    if not data_path.exists():
        raise SystemExit(f"No training data ({args.data}) yet. Build it first: menu option 3, "
                         "or run build_dataset.py.")
    data = pd.read_csv(data_path, low_memory=False)
    data["fault"] = data["fault"].fillna("")
    data["person"] = data["person"].astype(str)
    if args.sources:
        data = data[data["source"].isin(args.sources)]
        print(f"Using sources: {', '.join(args.sources)} ({len(data)} reps)")
    elif (data["source"] == "uci_wle").any():
        data = data[data["source"] != "uci_wle"]
        print("UCI curl data left out (it did not carry over to our recordings: ROC AUC "
              "0.49 on own curls). Include it with --sources own rehab24 uci_wle")
    if args.rehab_camera != "both":
        data = data[(data["source"] != "rehab24") | (data["camera"] == args.rehab_camera)]
        print(f"REHAB24-6: using {args.rehab_camera} only")
    elif (data["source"] == "rehab24").any() and data["camera"].nunique() > 1:
        print("Note: REHAB24-6 reps from both cameras are counted once per camera "
              "(the same rep seen twice). Try --rehab-camera cam17 or cam18.")
    return data, data_path


def main():
    args = parse_args()

    import joblib

    data, data_path = load_data(args)
    exercises = [args.exercise] if args.exercise else sorted(data["exercise"].unique())
    all_features = [c for c in data.columns if c not in META]
    if not any(is_3d_feature(c) for c in all_features):
        print("Note: dataset.csv has no 3D pose features; rebuild it with "
              "build_dataset.py to add them.")
    Path(args.out).mkdir(exist_ok=True)

    # One results folder per run
    import contextlib
    import sys
    import time
    stamp = time.strftime("%Y%m%d_%H%M%S")
    results_root = Path(args.results)
    if not results_root.is_absolute():
        results_root = data_path.resolve().parent / args.results
    run_dir = results_root / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    options = " ".join(sys.argv[1:]) or "(defaults)"
    header = (f"WeightliftingCoach training results\nRun: {stamp}\nData: {data_path}\n"
              f"Sources: {', '.join(sorted(data['source'].unique()))}\nOptions: {options}\n")
    summary_rows = []

    # Train each exercise, saving everything it prints to <exercise>.txt
    for exercise in exercises:
        tee = Tee(sys.stdout)
        with contextlib.redirect_stdout(tee):
            row = train_exercise(exercise, data, all_features, args, joblib)
        (run_dir / f"{exercise}.txt").write_text(header + tee.copy.getvalue(), encoding="utf-8")
        if row:
            summary_rows.append({"run": stamp, **row})
        print(f"  results saved to {run_dir / (exercise + '.txt')}")

    save_summary(summary_rows, run_dir, results_root)


def save_summary(summary_rows, run_dir, results_root):
    """Write this run's summary.csv and add it to summary_all.csv."""
    if not summary_rows:
        return
    table = pd.DataFrame(summary_rows)
    table.to_csv(run_dir / "summary.csv", index=False)
    history = results_root / "summary_all.csv"
    if history.exists():
        table = pd.concat([pd.read_csv(history), table], ignore_index=True)
    table.to_csv(history, index=False)
    print(f"\nSummary of this run: {run_dir / 'summary.csv'} "
          f"(all runs: {history})")


def print_importance(model, part, cols):
    """Print the 10 features the correctness model relies on most."""
    from sklearn.inspection import permutation_importance
    X, y = part[cols], part["label"].astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = permutation_importance(model, X, y, n_repeats=10, random_state=0,
                                        scoring="balanced_accuracy")
    order = np.argsort(result.importances_mean)[::-1][:10]
    print("  most important features (measured on the training data):")
    for i in order:
        print(f"    [{sensor_of(cols[i]):5s}] {cols[i]:24s} "
              f"{result.importances_mean[i]:+.3f}")


def train_exercise(exercise, data, all_features, args, joblib):
    """Train and save one exercise's models; returns its summary row (or None)."""
    part = data[data["exercise"] == exercise].reset_index(drop=True)
    n_imu = int(part["gyro_mag_mean"].notna().sum()) if "gyro_mag_mean" in part else 0
    imu_people = (part.loc[part["gyro_mag_mean"].notna(), "person"].nunique()
                  if n_imu else 0)
    print(f"\n{exercise}: {len(part)} reps ({int(part['label'].sum())} correct, "
          f"{int((part['label'] == 0).sum())} incorrect; {n_imu} with wrist IMU"
          + (f" from {imu_people} {'person' if imu_people == 1 else 'people'})"
             if n_imu else ")"))
    if 0 < imu_people < 3:
        print("  Note: IMU data from fewer than 3 people. When those people are the "
              "test fold, the model trains without IMU, so the IMU cannot help much "
              "yet. Record more people with the wrist sensor.")
    if part["label"].nunique() < 2 or len(part) < MIN_REPS:
        print(f"  skipped: needs {MIN_REPS}+ reps with both correct and incorrect examples")
        return None

    # Features that have data for this exercise
    features = [f for f in all_features if part[f].notna().any()]
    sets = feature_sets(features)
    by_sensor = {}
    for f in features:
        key = "Pose 3D" if is_3d_feature(f) else sensor_of(f)
        by_sensor[key] = by_sensor.get(key, 0) + 1
    print(f"  features: {by_sensor}")

    # Train: correctness model, sensor comparison, fault model
    model, cols, threshold, info = train_correctness(part, sets, args)
    sensors = sensor_comparison(part, features)
    faults = train_faults(part, cols)

    # Save everything the coach needs in one file
    bundle = {"exercise": exercise, "features": cols, "model": model,
              "threshold": threshold, **info,
              "reference": reference_ranges(part, features),
              "reference_curves": reference_curves(part),
              "fault_model": faults[0] if faults else None,
              "fault_classes": faults[1] if faults else None, "n_reps": len(part)}
    path = Path(args.out) / f"{exercise}.joblib"
    joblib.dump(bundle, path)
    print(f"  saved {path} (flags a rep when p(correct) < {threshold:.2f})")

    if args.importance:
        print_importance(model, part, cols)

    # Summary row for summary.csv
    return {"exercise": exercise, "reps": len(part), "correct": int(part["label"].sum()),
            "incorrect": int((part["label"] == 0).sum()),
            "people": int(part["person"].nunique()),
            "split": "person" if part["person"].nunique() >= 3 else "set",
            "threshold": threshold, **info, **sensors,
            "fault_balanced_accuracy": faults[2] if faults else np.nan,
            "fault_classes": " ".join(faults[1]) if faults else ""}


if __name__ == "__main__":
    main()
