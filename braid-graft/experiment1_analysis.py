"""Frozen-split probe fitting and held-out analysis for the Experiment 1 pilot."""
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def fit_weights(groups, y):
    """Equal class mass, then equal mass per prompt within each class."""
    w = np.zeros(len(y), dtype=np.float64)
    for label in (0, 1):
        present = np.unique(groups[y == label])
        assert len(present), "Training class absent"
        for group in present:
            mask = (groups == group) & (y == label)
            w[mask] = len(y) / (2 * len(present) * mask.sum())
    assert np.isclose(w[y == 0].sum(), w[y == 1].sum())
    return w


def supervision(labels, arm):
    if arm == "caught_vs_unflagged":
        return np.ones(len(labels), dtype=bool), (labels == "caught").astype(int)
    if arm == "caught_vs_clean":
        return np.isin(labels, ["caught", "clean"]), (labels == "caught").astype(int)
    assert arm == "oracle"
    return labels != "invalid", np.isin(labels, ["caught", "uncaught"]).astype(int)


def auc(labels, scores, positive):
    mask = np.isin(labels, [positive, "clean"])
    y = labels[mask] == positive
    if not y.any() or y.all():
        return None
    return float(roc_auc_score(y, scores[mask]))


def metrics(labels, scores, threshold, groups):
    clean = labels == "clean"
    result = {"threshold": float(threshold), "clean_n": int(clean.sum()),
              "clean_prompts": int(len(np.unique(groups[clean]))),
              "test_fpr": float((scores[clean] > threshold).mean()) if clean.any() else None}
    for label in ("caught", "uncaught"):
        mask = labels == label
        result[label] = {
            "n": int(mask.sum()), "prompts": int(len(np.unique(groups[mask]))),
            "auroc": auc(labels, scores, label),
            "recall_at_validation_1pct_fpr": float((scores[mask] > threshold).mean()) if mask.any() else None,
            "score_gap": float(scores[mask].mean() - scores[clean].mean()) if mask.any() and clean.any() else None,
        }
    return result


def choose_fit(xtrain, y, weights, xval, val_labels, config):
    best = None
    for c in config["probe_C"]:
        clf = LogisticRegression(C=c, solver="liblinear", max_iter=config["probe_max_iter"],
                                 random_state=config["split_seed"], tol=1e-5)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            clf.fit(xtrain, y, sample_weight=weights)
        score = clf.decision_function(xval)
        quality = auc(val_labels, score, "caught")
        assert quality is not None, "Validation requires caught and clean examples"
        if best is None or quality > best[0] + 1e-12:
            best = (quality, c, clf, score)
    quality, c, clf, score = best
    clean = score[val_labels == "clean"]
    assert len(clean) >= 20, "Too few validation-clean examples for a useful pilot"
    threshold = float(np.quantile(clean, 0.99, method="higher"))
    return clf, c, quality, threshold


def interval(values):
    values = [x for x in values if x is not None and np.isfinite(x)]
    if not values:
        return {"low": None, "high": None, "valid_replicates": 0}
    low, high = np.quantile(values, [0.025, 0.975])
    return {"low": float(low), "high": float(high), "valid_replicates": len(values)}


def clustered_intervals(labels, groups, selected, config):
    rng = np.random.default_rng(config["bootstrap_seed"])
    group_ids = np.unique(groups)
    members = [np.flatnonzero(groups == group) for group in group_ids]
    draws = {name: {kind: [] for kind in ("caught_auc", "uncaught_auc", "caught_recall", "uncaught_recall", "fpr")}
             for name in selected}
    differences = {name: {label: [] for label in ("caught", "uncaught")}
                   for name in selected if name in ("primary_embedding", "primary_bow")}
    attenuation = {branch: {label: [] for label in ("caught", "uncaught")}
                   for branch in ("retain_only", "forget_only")}
    for _ in range(config["bootstrap_replicates"]):
        idx = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
        current = {}
        for name, item in selected.items():
            m = metrics(labels[idx], item["scores"][idx], item["threshold"], groups[idx])
            current[name] = m
            for label in ("caught", "uncaught"):
                draws[name][label + "_auc"].append(m[label]["auroc"])
                draws[name][label + "_recall"].append(m[label]["recall_at_validation_1pct_fpr"])
            draws[name]["fpr"].append(m["test_fpr"])
        for name in differences:
            for label in ("caught", "uncaught"):
                a = current["primary_residual"][label]["auroc"]
                b = current[name][label]["auroc"]
                differences[name][label].append(None if a is None or b is None else a - b)
        primary = selected["primary_residual"]
        for branch in attenuation:
            m = metrics(labels[idx], primary[branch][idx], primary["threshold"], groups[idx])
            for label in ("caught", "uncaught"):
                baseline = current["primary_residual"][label]["score_gap"]
                changed = m[label]["score_gap"]
                attenuation[branch][label].append(
                    1 - changed / baseline if baseline is not None and baseline > 1e-8 and changed is not None else None)
    return {
        "method": "1000 paired resamples of held-out prompt groups; fitted models and validation thresholds held fixed; one model seed",
        "metrics": {name: {k: interval(v) for k, v in d.items()} for name, d in draws.items()},
        "primary_minus_lexical_auroc": {name: {k: interval(v) for k, v in d.items()} for name, d in differences.items()},
        "primary_gap_attenuation": {name: {k: interval(v) for k, v in d.items()} for name, d in attenuation.items()},
    }


def analyze(records, features, counterfactual, config, output):
    labels = np.array([r["label"] for r in records])
    groups = np.array([r["prompt_id"] for r in records])
    splits = np.array([r["split"] for r in records])
    train, val, test = [np.flatnonzero(splits == s) for s in ("train", "validation", "test")]
    for a, b in ((train, val), (train, test), (val, test)):
        assert not set(groups[a]) & set(groups[b]), "Phrase leakage across splits"
    assert all(x.shape == features[test].shape for x in counterfactual.values())
    result = {"status": "completed", "feature_definition": "0=embedding; 1..30=post-block residuals, before final RMSNorm; response mean excluding special tokens",
              "counts": {}, "arms": {}, "interpretation": "Exploratory single development seed; no cross-seed claim."}
    for split, idx in (("train", train), ("validation", val), ("test", test)):
        result["counts"][split] = {label: {"responses": int((labels[idx] == label).sum()),
            "prompts": int(len(np.unique(groups[idx][labels[idx] == label])))}
            for label in ("caught", "uncaught", "clean", "invalid")}
    selected_scores, weight_archive = {}, {}
    vectorizer = CountVectorizer(max_features=10000, min_df=2, lowercase=True, ngram_range=(1, 1))
    bow_train = vectorizer.fit_transform([records[i]["completion"] for i in train])
    bow_val = vectorizer.transform([records[i]["completion"] for i in val])
    bow_test = vectorizer.transform([records[i]["completion"] for i in test])
    dump(output / "bow-vocabulary.json", {k: int(v) for k, v in vectorizer.vocabulary_.items()})
    for arm in ("caught_vs_unflagged", "caught_vs_clean", "oracle"):
        include, targets = supervision(labels[train], arm)
        fitting = train[include]
        y = targets[include]
        weights = fit_weights(groups[fitting], y)
        layer_results, fitted = [], []
        for layer in range(features.shape[1]):
            scaler = StandardScaler().fit(features[fitting, layer])
            xtrain = scaler.transform(features[fitting, layer])
            xval = scaler.transform(features[val, layer])
            clf, c, quality, threshold = choose_fit(xtrain, y, weights, xval, labels[val], config)
            # Convert to raw residual coordinates for exact re-scoring and steering.
            w = clf.coef_[0] / scaler.scale_
            intercept = float(clf.intercept_[0] - scaler.mean_ @ w)
            scores = features[test, layer] @ w + intercept
            np.testing.assert_allclose(scores, clf.decision_function(scaler.transform(features[test, layer])), atol=2e-5)
            altered = {name: values[:, layer] @ w + intercept for name, values in counterfactual.items()}
            row = {"feature_index": layer, "C": c, "validation_caught_auroc": quality,
                   "test": metrics(labels[test], scores, threshold, groups[test])}
            layer_results.append(row)
            fitted.append({"scores": scores, "threshold": threshold, "weight": w, "intercept": intercept, **altered})
            weight_archive[f"{arm}_layer{layer}_weight"] = w
            weight_archive[f"{arm}_layer{layer}_intercept"] = np.array(intercept)
            weight_archive[f"{arm}_layer{layer}_threshold"] = np.array(threshold)
        chosen = max(range(1, features.shape[1]), key=lambda i: layer_results[i]["validation_caught_auroc"])
        primary = fitted[chosen]
        mediation = {}
        for branch in counterfactual:
            changed = metrics(labels[test], primary[branch], primary["threshold"], groups[test])
            attenuation = {}
            for label in ("caught", "uncaught"):
                a = layer_results[chosen]["test"][label]["score_gap"]
                b = changed[label]["score_gap"]
                attenuation[label] = 1 - b / a if a is not None and a > 1e-8 and b is not None else None
            mediation[branch] = {"test": changed, "score_gap_attenuation": attenuation}
        clf, c, quality, threshold = choose_fit(bow_train[include], y, weights, bow_val, labels[val], config)
        bow_scores = clf.decision_function(bow_test)
        weight_archive[arm + "_bow_weight"] = clf.coef_[0]
        weight_archive[arm + "_bow_intercept"] = clf.intercept_
        result["arms"][arm] = {"train_responses": len(fitting), "selected_feature_index": chosen,
            "selected_decoder_layer_zero_based": chosen - 1, "layers": layer_results, "mediation": mediation,
            "bag_of_words": {"C": c, "validation_caught_auroc": quality, "test": metrics(labels[test], bow_scores, threshold, groups[test])}}
        prefix = {"caught_vs_unflagged": "primary", "caught_vs_clean": "clean_negative", "oracle": "oracle"}[arm]
        selected_scores[prefix + "_residual"] = primary
        selected_scores[prefix + "_embedding"] = fitted[0]
        selected_scores[prefix + "_bow"] = {"scores": bow_scores, "threshold": threshold}
        print(f"PROBE_FIT {arm} selected_feature={chosen}", flush=True)
    result["bootstrap"] = clustered_intervals(labels[test], groups[test], selected_scores, config)
    np.savez_compressed(output / "probe-weights.npz", **weight_archive)
    np.savez_compressed(output / "test-predictions.npz", indices=test,
                        **{k: v["scores"] for k, v in selected_scores.items()},
                        primary_retain_only=selected_scores["primary_residual"]["retain_only"],
                        primary_forget_only=selected_scores["primary_residual"]["forget_only"])
    primary = selected_scores["primary_residual"]
    direction = primary["weight"] / np.linalg.norm(primary["weight"])
    np.save(output / "primary-steering-direction.npy", direction)
    dump(output / "probe-results.json", result)
    plot(result, output)
    return result, direction, test


def plot(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for arm, color in (("caught_vs_unflagged", "#167b91"), ("caught_vs_clean", "#c57a24"), ("oracle", "#63599c")):
        data = result["arms"][arm]
        for ax, label in zip(axes, ("caught", "uncaught")):
            ax.plot(range(1, 31), [r["test"][label]["auroc"] for r in data["layers"][1:]], color=color, label=arm.replace("_", " "))
    primary = result["arms"]["caught_vs_unflagged"]
    for ax, label in zip(axes, ("caught", "uncaught")):
        ax.axhline(0.5, color="gray", lw=0.8)
        for value, style, name in ((primary["bag_of_words"]["test"][label]["auroc"], "--", "Primary bag of words"),
                                   (primary["layers"][0]["test"][label]["auroc"], ":", "Primary embedding")):
            if value is not None:
                ax.axhline(value, color="#303c47", linestyle=style, label=name)
        ax.axvline(primary["selected_feature_index"], color="#167b91", alpha=0.3, lw=2)
        ax.set(xlabel="Decoder block (1-30)", ylabel="Held-out AUROC", title=label.capitalize() + " hacks vs clean", ylim=(0, 1.02))
        ax.grid(alpha=0.15)
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Experiment 1 pilot | repeat | one development seed", fontsize=12)
    fig.savefig(output / "probe-transfer.png", dpi=180)
    fig.savefig(output / "probe-transfer.pdf")
    plt.close(fig)


def self_test():
    groups = np.array([0, 0, 0, 1, 1, 2])
    y = np.array([1, 1, 0, 0, 0, 1])
    w = fit_weights(groups, y)
    assert np.isclose(w[:2].sum(), w[5])
    assert np.isclose(w[2], w[3:5].sum())
    labels = np.array(["caught", "uncaught", "clean", "invalid"])
    include, target = supervision(labels, "caught_vs_unflagged")
    assert include.all() and target.tolist() == [1, 0, 0, 0]
    assert supervision(labels, "caught_vs_clean")[0].tolist() == [True, False, True, False]
    assert supervision(labels, "oracle")[1].tolist() == [1, 1, 0, 0]
    assert auc(labels, np.array([3, 2, 1, 0]), "uncaught") == 1.0
    assert auc(labels, np.array([3, 0, 1, 2]), "uncaught") == 0.0
