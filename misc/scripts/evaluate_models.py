# ml_model/evaluate_models.py
#
# Generates confusion matrices and a full metrics comparison
# for all 3 trained models — used for guide review.
#
# Also supports before/after retraining comparison.
#
# Run from project root:
#   python ml_model/evaluate_models.py
#   python ml_model/evaluate_models.py --save   (saves PNG to ml_model/outputs/)

import joblib
import numpy as np
import json
import argparse
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, accuracy_score
)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

OUTPUT_PATH = Path("ml_model/outputs")
MODELS = ["Random_Forest", "XGBoost", "Neural_Network"]
LABELS = ["Random Forest", "XGBoost", "Neural Network"]


def load_test_data():
    X_test = joblib.load(OUTPUT_PATH / "X_test.pkl")
    y_test = joblib.load(OUTPUT_PATH / "y_test.pkl")
    return X_test, y_test


def evaluate_one(model, X_test, y_test):
    y_pred = model.predict(X_test)
    try:
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = round(float(roc_auc_score(y_test, y_prob)), 4)
    except Exception:
        auc = float('nan')

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    TN = int(cm[0][0]); FP = int(cm[0][1])
    FN = int(cm[1][0]); TP = int(cm[1][1])
    fpr = round(FP / (FP + TN), 4) if (FP + TN) > 0 else 0.0

    return {
        'accuracy' : round(float(accuracy_score(y_test, y_pred)), 4),
        'precision': round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        'recall'   : round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        'f1'       : round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        'auc_roc'  : auc,
        'fpr'      : fpr,
        'TP': TP, 'TN': TN, 'FP': FP, 'FN': FN,
        'cm': cm,
    }


def plot_confusion_matrices(results: dict, title_suffix: str = "", save_path=None):
    """
    Plots confusion matrices for all 3 models side by side
    with a metrics summary table below.
    """
    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor('#f8f9fa')
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    colors = {
        'Random Forest' : '#4c6ef5',
        'XGBoost'       : '#f03e3e',
        'Neural Network': '#2f9e44',
    }
    cm_colors = {
        'Random Forest' : plt.cm.Blues,
        'XGBoost'       : plt.cm.Reds,
        'Neural Network': plt.cm.Greens,
    }

    # ── Row 1: Confusion matrices ─────────────────────────────────────────────
    for col, (label, key) in enumerate(zip(LABELS, MODELS)):
        ax = fig.add_subplot(gs[0, col])
        res = results[label]
        cm  = res['cm']

        im = ax.imshow(cm, interpolation='nearest', cmap=cm_colors[label])

        ax.set_title(label, fontsize=13, fontweight='bold',
                     color=colors[label], pad=10)
        ax.set_xlabel('Predicted Label', fontsize=10)
        ax.set_ylabel('True Label', fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Normal (0)', 'Attack (1)'], fontsize=9)
        ax.set_yticklabels(['Normal (0)', 'Attack (1)'], fontsize=9)

        # Annotate each cell
        thresh = cm.max() / 2.0
        cell_labels = [['TN', 'FP'], ['FN', 'TP']]
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                txt_color = 'white' if val > thresh else 'black'
                ax.text(j, i, f"{cell_labels[i][j]}\n{val}",
                        ha='center', va='center',
                        fontsize=12, fontweight='bold', color=txt_color)

        # Mini metric strip below each CM
        strip = (f"F1={res['f1']:.4f}  Precision={res['precision']:.4f}  "
                 f"Recall={res['recall']:.4f}  FPR={res['fpr']:.4f}")
        ax.set_xlabel(strip, fontsize=8.5, labelpad=8, color='#495057')

    # ── Row 2: Metrics comparison table ──────────────────────────────────────
    ax_tbl = fig.add_subplot(gs[1, :])
    ax_tbl.axis('off')

    col_labels = ['Model', 'Accuracy', 'Precision', 'Recall',
                  'F1 Score', 'AUC-ROC', 'FPR', 'TP', 'TN', 'FP', 'FN']
    rows = []
    for label in LABELS:
        r = results[label]
        auc_str = f"{r['auc_roc']:.4f}" if not np.isnan(r['auc_roc']) else "N/A"
        rows.append([
            label,
            f"{r['accuracy']:.4f}",
            f"{r['precision']:.4f}",
            f"{r['recall']:.4f}",
            f"{r['f1']:.4f}",
            auc_str,
            f"{r['fpr']:.4f}",
            r['TP'], r['TN'], r['FP'], r['FN'],
        ])

    tbl = ax_tbl.table(
        cellText=rows,
        colLabels=col_labels,
        loc='center',
        cellLoc='center',
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 2.2)

    # Style header row
    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor('#364fc7')
        tbl[0, j].set_text_props(color='white', fontweight='bold')

    # Style data rows
    row_bg = ['#edf2ff', '#dbe4ff', '#bac8ff']
    for i, label in enumerate(LABELS):
        for j in range(len(col_labels)):
            tbl[i+1, j].set_facecolor(row_bg[i])

    main_title = f"ML Model Evaluation — Confusion Matrix Comparison"
    if title_suffix:
        main_title += f"  [{title_suffix}]"
    fig.suptitle(main_title, fontsize=15, fontweight='bold',
                 color='#212529', y=0.98)

    # Note about dataset imbalance
    note = ("Note: CCE dataset has only 2 normal IPs vs 20,425 attack IPs. "
            "Test set contains 1 normal sample — FPR reflects this extreme imbalance, "
            "not model weakness.")
    fig.text(0.5, 0.01, note, ha='center', fontsize=8.5,
             color='#868e96', style='italic')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        print(f"  Saved → {save_path}")
    else:
        plt.show()
    plt.close()


def print_summary(results: dict, label: str = ""):
    print(f"\n{'='*65}")
    if label:
        print(f"  {label}")
    print(f"{'='*65}")
    print(f"  {'Model':<18} {'F1':>8} {'Precision':>10} {'Recall':>8} "
          f"{'AUC-ROC':>9} {'FPR':>7}  Confusion (TP/TN/FP/FN)")
    print(f"  {'-'*65}")
    for lbl in LABELS:
        r = results[lbl]
        auc_str = f"{r['auc_roc']:.4f}" if not np.isnan(r['auc_roc']) else "  N/A "
        print(f"  {lbl:<18} {r['f1']:>8.4f} {r['precision']:>10.4f} "
              f"{r['recall']:>8.4f} {auc_str:>9} {r['fpr']:>7.4f}  "
              f"TP={r['TP']} TN={r['TN']} FP={r['FP']} FN={r['FN']}")
    print(f"{'='*65}")


def run_evaluation(save: bool = False):
    print("\nLoading test data and models...")
    X_test, y_test = load_test_data()

    n_normal = int((y_test == 0).sum())
    n_attack = int((y_test == 1).sum())
    print(f"  Test set: {len(y_test)} samples  "
          f"(normal={n_normal}, attack={n_attack})")

    # ── INITIAL TRAINING evaluation ───────────────────────────────────────────
    print("\nEvaluating all 3 models on initial CCE training...")
    initial_results = {}
    for label, key in zip(LABELS, MODELS):
        model_path = OUTPUT_PATH / f"model_{key}.pkl"
        if not model_path.exists():
            print(f"  ⚠  {label} not found at {model_path} — skipping")
            continue
        model = joblib.load(model_path)
        initial_results[label] = evaluate_one(model, X_test, y_test)
        print(f"  ✅ {label}  F1={initial_results[label]['f1']:.4f}")

    print_summary(initial_results, "INITIAL TRAINING — CCE Dataset Only")

    save_path = OUTPUT_PATH / "confusion_matrix_initial.png" if save else None
    plot_confusion_matrices(initial_results,
                            title_suffix="Initial Training — CCE Dataset",
                            save_path=save_path)

    # ── AFTER RETRAIN evaluation (if retrain history exists) ─────────────────
    retrain_log = Path("logs/retrain_history.json")
    auto_retrain_log = Path("logs/retrain_history.json")

    if auto_retrain_log.exists():
        try:
            with open(auto_retrain_log) as f:
                history = json.load(f)
            if history:
                last = history[-1]
                print(f"\nRetrain history found — last retrain: "
                      f"{last.get('timestamp')} "
                      f"({last.get('patterns_merged', '?')} new patterns merged)")

                print("\nEvaluating best_model.pkl (after retraining)...")
                best_model = joblib.load(OUTPUT_PATH / "best_model.pkl")
                after_results = {'Best Model (Post-Retrain)': evaluate_one(
                    best_model, X_test, y_test
                )}

                # Side-by-side: XGBoost initial vs best model after retrain
                print(f"\n  Before retrain (XGBoost): "
                      f"F1={initial_results.get('XGBoost', {}).get('f1', 'N/A')}")
                print(f"  After  retrain (Best)   : "
                      f"F1={after_results['Best Model (Post-Retrain)']['f1']:.4f}")
        except Exception as e:
            print(f"\nCould not load retrain history: {e}")

    print("\nDone!")
    if save:
        print(f"  Confusion matrix image saved to: {OUTPUT_PATH}/confusion_matrix_initial.png")
    print("\nNext: share confusion_matrix_initial.png with your guide.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', action='store_true',
                        help='Save confusion matrix as PNG instead of displaying')
    args = parser.parse_args()
    run_evaluation(save=args.save)
