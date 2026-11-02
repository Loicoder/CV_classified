from naive_bayes import NaiveBayes
from softmax_regression import SoftmaxRegression
from support_vector_machine import SupportVectorMachine
from k_nearest_neighbor import KNN
from decision_tree import DecisionTree

import sys
from pathlib import Path    
sys.path.append(str(Path(__file__).resolve().parent.parent))
from evaluate import ModelEvaluator

from pathlib import Path
import numpy as np
import json
import os
import joblib

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA = ROOT / "processed_data"

labels = [
    "Business_Analyst",
    "Developer",
    "Quality_Assurance",
    "UIUX_Designer"
]

def load_package(file_path: Path):
    if file_path.exists():
        package = joblib.load(file_path)
        return package
    else:
        print(f"[ERR] Cannot find {file_path.name} in the directory")
        return None

def cross_validation(fold_idxs, X, y, model_factory):    
    fold_scores = []
    class_scores = []
    wrong_predictions = []

    for (train_idx, val_idx) in fold_idxs:
        model = model_factory()
        
        X_train = X[train_idx]
        y_train = y[train_idx]

        X_val = X[val_idx]
        y_val = y[val_idx]  

        eval_model = ModelEvaluator(model_name=model.name,
                            model=model,
                            X_train=X_train,
                            X_evaluation=X_val,
                            Y_train=y_train,
                            Y_evaluation=y_val,
                            classes=labels)
        eval_res = eval_model.evaluate()

        fold_scores.append(eval_res["macro_f1"])
        class_scores.append(eval_res["f1_per_class"])

        y_pred = model.predict(X_val)
        for i, idx in enumerate(val_idx):
            if y_pred[i] != y_val[i]:
                wrong_predictions.append({
                    "sample_idx": int(idx),
                    "y_true": str(y_val[i]),
                    "y_pred": str(y_pred[i])
                })


    return {
        "model_name": model.name,
        "fold_score": fold_scores,
        "mean_macro_f1": float(np.mean(fold_scores)),
        "std_macro_f1": float(np.std(fold_scores)),
        "f1_per_class": class_scores,
        "wrong_predictions": wrong_predictions
    }

def split_folds(y, k=5, seed=0):
    y = np.asarray(y)
    rng = np.random.default_rng(seed)

    class_indices = []

    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)
        class_indices.append(indices)

    folds = [[] for _ in range(k)]

    for indices in class_indices:
        parts = np.array_split(indices, k)

        for i in range(k):
            folds[i].extend(parts[i].tolist())

    all_indices = np.arange(len(y))
    result = []

    for i in range(k):
        val_idx = np.array(sorted(folds[i]), dtype=int)
        train_idx = np.setdiff1d(all_indices, val_idx)

        result.append((train_idx, val_idx))

    return result

def evaluate_naive_bayes_config(X, y, fold_idxs, alpha, base_variance):
    fold_scores = []
    class_scores = []

    for fold_id, (train_idx, val_idx) in enumerate(fold_idxs):

        X_train = X[train_idx]
        y_train = y[train_idx]

        X_val = X[val_idx]
        y_val = y[val_idx]

        model = NaiveBayes(
            alpha=alpha,
            base_variance=base_variance
        )

        eval_model = ModelEvaluator(
            model_name=model.name,
            model=model,
            X_train=X_train,
            X_evaluation=X_val,
            Y_train=y_train,
            Y_evaluation=y_val,
            classes=labels
        )

        eval_res = eval_model.evaluate()

        fold_scores.append(eval_res["macro_f1"])
        class_scores.append(eval_res["f1_per_class"])

    return {
        "fold_scores": fold_scores,
        "mean_macro_f1": float(np.mean(fold_scores)),
        "std_macro_f1": float(np.std(fold_scores)),
        "f1_per_class": class_scores
    }

def optimize_naive_bayes(X_train_unscaled, Y_train):
    BASELINE_ALPHA_VALUES = 0.01
    BASELINE_VARIANCE_VALUES = 0.01

    fold_idxs = split_folds(Y_train, k=5, seed=301)

    # Tối ưu alpha
    print("\n========== OPTIMIZE ALPHA ==========")

    alpha_results = []
    alpha = BASELINE_ALPHA_VALUES

    while True:
        result = evaluate_naive_bayes_config(X_train_unscaled, Y_train, fold_idxs, alpha=alpha, base_variance=0.1)
        print(
            f"Alpha: {alpha:<10} | "
            f"Macro F1: {result['mean_macro_f1']:.4f} | "
            f"Std: {result['std_macro_f1']:.4f}"
        )

        if result['mean_macro_f1'] > alpha_results[-1]['mean_macro_f1'] if alpha_results else True:
            alpha_results.append({"alpha": alpha, **result})
        else:
            break

        alpha /= 10

    best_alpha_result = max(alpha_results, key=lambda x: x["mean_macro_f1"])
    best_alpha = best_alpha_result["alpha"]
    print("\nBest Alpha:", best_alpha)

    # tối ưu base variance
    print("\n========== OPTIMIZE BASE VARIANCE ==========")

    variance_results = []
    base_variance = BASELINE_VARIANCE_VALUES

    while True:
        result = evaluate_naive_bayes_config(X_train_unscaled, Y_train, fold_idxs, alpha=best_alpha, base_variance=base_variance)
        print(
            f"Base Variance: {base_variance:<6} | "
            f"Macro F1: {result['mean_macro_f1']:.4f} | "
            f"Std: {result['std_macro_f1']:.4f}"
        )

        if result['mean_macro_f1'] > variance_results[-1]['mean_macro_f1'] if variance_results else True:
            variance_results.append({"base_variance": base_variance, **result})
        else:
            break

        base_variance /= 10

    best_variance_result = max(variance_results, key=lambda x: x["mean_macro_f1"])
    best_base_variance = best_variance_result["base_variance"]
    print("\nBest Base Variance:", best_base_variance)

    print("\n========== OPTIMIZED NAIVE BAYES ==========")
    optimized = evaluate_naive_bayes_config(X_train_unscaled, Y_train, fold_idxs, alpha=best_alpha, base_variance=best_base_variance)

    print(
        f"Optimized Macro F1: "
        f"{optimized['mean_macro_f1']:.4f} "
        f"+/- {optimized['std_macro_f1']:.4f}"
    )

def optimize_softmax_regression(X_train_scaled, Y_train):
    fold_idxs = split_folds(Y_train, k=5, seed=301)

    learning_rates = [0.2, 0.25, 0.3, 0.35, 0.4]
    iters_values = [750, 900, 1000, 1100, 1250]

    results = []

    print("\n========== OPTIMIZE SOFTMAX REGRESSION ==========")

    for lr in learning_rates:
        for iters in iters_values:
            result = cross_validation(
                fold_idxs,
                X_train_scaled,
                Y_train,
                lambda lr=lr, iters=iters: SoftmaxRegression(
                    learning_rate=lr,
                    iters=iters
                )
            )

            record = {
                "learning_rate": lr,
                "iters": iters,
                **result
            }
            results.append(record)

            print(
                f"Learning rate: {lr:<8} | "
                f"Iters: {iters:<5} | "
                f"Macro F1: {result['mean_macro_f1']:.4f} | "
                f"Std: {result['std_macro_f1']:.4f}"
            )

    best_result = max(
        results,
        key=lambda x: x["mean_macro_f1"]
    )

    print("\n========== BEST SOFTMAX REGRESSION ==========")
    print("Learning rate:", best_result["learning_rate"])
    print("Iters:", best_result["iters"])
    print(
        f"Macro F1: {best_result['mean_macro_f1']:.4f} "
        f"+/- {best_result['std_macro_f1']:.4f}"
    )

def optimize_svm(X_train_scaled, Y_train):
    fold_idxs = split_folds(Y_train, k=5, seed=301)

    gamma_values = [0.0005, 0.001, 0.002, 0.003, 0.005]
    C_values = [30, 50, 100, 200, 500]
    iters_values = [750, 1000, 1500]

    results = []

    print("\n========== OPTIMIZE SVM ==========")

    for gamma in gamma_values:
        for C in C_values:
            for iters in iters_values:
                result = cross_validation(
                    fold_idxs,
                    X_train_scaled,
                    Y_train,
                    lambda gamma=gamma, C=C, iters=iters:
                        SupportVectorMachine(
                            gamma=gamma,
                            C=C,
                            iters=iters
                        )
                )

                record = {
                    "gamma": gamma,
                    "C": C,
                    "iters": iters,
                    **result
                }
                results.append(record)

                print(
                    f"Gamma: {gamma:<8} | "
                    f"C: {C:<8} | "
                    f"Iters: {iters:<5} | "
                    f"Macro F1: {result['mean_macro_f1']:.4f} | "
                    f"Std: {result['std_macro_f1']:.4f}"
                )

    best_result = max(
        results,
        key=lambda x: x["mean_macro_f1"]
    )

    print("\n========== BEST SVM CONFIGURATION ==========")
    print("Gamma:", best_result["gamma"])
    print("C:", best_result["C"])
    print("Iters:", best_result["iters"])
    print(
        f"Macro F1: {best_result['mean_macro_f1']:.4f} "
        f"+/- {best_result['std_macro_f1']:.4f}"
    )

def optimize_knn(X_train_scaled, Y_train):
    fold_idxs = split_folds(Y_train, k=5, seed=301)

    k_values = [1, 2, 3, 4, 5, 6, 7, 9]

    results = []

    print("\n========== OPTIMIZE KNN ==========")

    for k in k_values:
        result = cross_validation(
            fold_idxs,
            X_train_scaled,
            Y_train,
            lambda k=k: KNN(k=k)
        )

        record = {
            "k": k,
            **result
        }
        results.append(record)

        print(
            f"k: {k:<4} | "
            f"Macro F1: {result['mean_macro_f1']:.4f} | "
            f"Std: {result['std_macro_f1']:.4f}"
        )

    best_result = max(
        results,
        key=lambda x: x["mean_macro_f1"]
    )

    print("\n========== BEST KNN CONFIGURATION ==========")
    print("Best k:", best_result["k"])
    print(
        f"Macro F1: {best_result['mean_macro_f1']:.4f} "
        f"+/- {best_result['std_macro_f1']:.4f}"
    )

def optimize_decision_tree(X_train_scaled, Y_train):
    fold_idxs = split_folds(Y_train, k=5, seed=301)

    min_sample_split_values = [30, 40, 50, 60, 70, 80]
    max_depth_values = [10, 15, 20, 25, 30, 40]

    results = []

    print("\n========== OPTIMIZE DECISION TREE ==========")

    for min_samples in min_sample_split_values:
        for max_depth in max_depth_values:
            result = cross_validation(
                fold_idxs,
                X_train_scaled,
                Y_train,
                lambda min_samples=min_samples, max_depth=max_depth:
                    DecisionTree(
                        min_sample_split=min_samples,
                        max_depth=max_depth
                    )
            )

            results.append({
                "min_sample_split": min_samples,
                "max_depth": max_depth,
                **result
            })

            print(
                f"Min samples: {min_samples:<4} | "
                f"Max depth: {max_depth:<4} | "
                f"Macro F1: {result['mean_macro_f1']:.4f} | "
                f"Std: {result['std_macro_f1']:.4f}"
            )

    best_result = max(
        results,
        key=lambda x: x["mean_macro_f1"]
    )

    print("\n========== BEST DECISION TREE ==========")
    print("Min sample split:", best_result["min_sample_split"])
    print("Max depth:", best_result["max_depth"])
    print(
        f"Macro F1: {best_result['mean_macro_f1']:.4f} "
        f"+/- {best_result['std_macro_f1']:.4f}"
    )

if __name__ == "__main__":
    data_file_path = Path("./processed_data/features.pkl")

    package = load_package(data_file_path)
    X_train_scaled = package["X_train_scaled"].to_numpy(dtype=np.float64)
    X_eval_scaled = package["X_eval_scaled"].to_numpy(dtype=np.float64)
    X_test_scaled = package["X_test_scaled"].to_numpy(dtype=np.float64)
    X_train_unscaled = package["X_train_unscaled"].to_numpy(dtype=np.float64)
    X_eval_unscaled = package["X_eval_unscaled"].to_numpy(dtype=np.float64)
    X_test_unscaled = package["X_test_unscaled"].to_numpy(dtype=np.float64)
    Y_train = np.asarray(package["Y_train"])
    Y_eval = np.asarray(package["Y_eval"])
    Y_test = np.asarray(package["Y_test"])

    
    # optimize_naive_bayes(X_train_unscaled, Y_train)
    optimize_softmax_regression(X_train_scaled, Y_train)
    # optimize_svm(X_train_scaled, Y_train)   
    # optimize_knn(X_train_scaled, Y_train)   
    # optimize_decision_tree(X_train_scaled, Y_train)

