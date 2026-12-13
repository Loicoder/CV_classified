import matplotlib.pyplot as plt
from pathlib import Path
import json
import numpy as np
import argparse as arg

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA = ROOT / "processed_data"

def load_json(file_path: Path):
    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)
            return data
    else:
        print(f"[ERR] Cannot file {file_path.name} in the directory")
        return None

def draw_metric(data, axis):
    accuracy = data["accuracy"] 
    macro_precision = data["macro_precision"]
    macro_recall = data["macro_recall"]
    macro_f1 = data["macro_f1"]
    model_name = data["model_name"]

    metrics = {
        "Accuracy": accuracy,
        "Macro Precision": macro_precision,
        "Macro Recall": macro_recall,
        "Macro F1": macro_f1
    }

    x = np.arange(len(metrics))
    width = 0.3

    bars = axis.bar(x, metrics.values(), width, label=metrics.keys(), color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])

    axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)

    axis.set_title("Model Performance")
    axis.set_ylabel("Score")
    axis.set_xticks(x)
    axis.set_ylim(0, 1.1)
    axis.legend()
    axis.grid(axis="y", alpha=0.3)

def draw_time(data, axis):
    training_time = data["training_time"]
    prediction_time = data["predict_time"]
    time = [training_time, prediction_time]
    width = 0.5

    bars = axis.bar(["Training Time", "Prediction Time"], time, width, color=['#1f77b4', '#ff7f0e'])

    axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)

    axis.set_title("Execution Time")
    axis.set_ylabel("Time (seconds)")
    axis.set_ylim(0, max(training_time, prediction_time) * 1.2)
    axis.grid(axis="y", alpha=0.3)

def draw_confusion_matrix(data, axis):
    model_name = data["model_name"]
    confusion_matrix = data["confusion_matrix"]

    num_classes = len(confusion_matrix)

    cm = np.array(confusion_matrix)

    im = axis.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    axis.set_title("Confusion Matrix")
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")

    # Loop over data dimensions and create text annotations.
    thresh = cm.max() / 2.
    for j in range(num_classes):
        for k in range(num_classes):
            axis.text(k, j, format(cm[j, k], 'd'),
                    ha="center", va="center",
                    color="white" if cm[j, k] > thresh else "black")
            
# main function
def visualize(data_file_path: Path):
    data = load_json(data_file_path)
    
    figure, axes = plt.subplots(1, 3, figsize=(10, 10))

    figure.suptitle("Softmax Evaluation Board", fontsize = 16)

    #axis 
    left_ax = axes[0]
    mid_ax = axes[1]
    right_ax = axes[2]

    draw_metric(data, left_ax)
    draw_confusion_matrix(data, mid_ax)
    draw_time(data, right_ax)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = arg.ArgumentParser()
    parser.add_argument(
        "--file",
        default=PROCESSED_DATA / "optimizes/final_evaluation.json"
    )

    args = parser.parse_args()
    file_path = PROCESSED_DATA / "optimizes" / args.file
    visualize(file_path)
