"""Train a decision tree for clinic appointment no-show prediction."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

df = pd.read_csv("clinic_appointments.csv")

feature_names = [
    "lead_time_days",
    "prior_no_shows",
    "age",
    "distance_miles",
    "sms_reminder",
    "new_patient",
    "appointment_hour",
]

X = df[feature_names]
y = df["no_show"].map({"checked-in": 0, "no-show": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y,
)


def print_class_summary(label, y_split):
    n = len(y_split)
    n_checked_in = int((y_split == 0).sum())
    n_no_show = int((y_split == 1).sum())
    no_show_pct = 100 * n_no_show / n if n else 0
    print(f"{label}")
    print(f"  Checked-in (0): {n_checked_in}")
    print(f"  No-show (1):    {n_no_show}")
    print(f"  No-show rate:   {no_show_pct:.2f}%")


print("=" * 70)
print("DATASET SPLIT SUMMARY")
print("=" * 70)
print(f"Total appointments: {len(df)}")
print(f"Training set size:  {len(X_train)}")
print(f"Testing set size:   {len(X_test)}")

print("\n" + "=" * 70)
print("FEATURE NAMES")
print("=" * 70)
for i, name in enumerate(feature_names, start=1):
    print(f"{i}. {name}")

print("\n" + "=" * 70)
print("CLASS COUNTS AND NO-SHOW PERCENTAGES")
print("=" * 70)
print_class_summary("Training set", y_train)
print()
print_class_summary("Testing set", y_test)

v1 = DecisionTreeClassifier(max_depth=3, criterion="gini", random_state=42)
v1.fit(X_train, y_train)

print("\n" + "=" * 70)
print("DECISION TREE v1")
print("=" * 70)
print(f"Maximum depth (max_depth): {v1.max_depth}")
print(f"Actual depth:              {v1.get_depth()}")
print(f"Number of leaves:          {v1.get_n_leaves()}")

print("\n" + "=" * 70)
print("FEATURE IMPORTANCES")
print("=" * 70)
importances = pd.Series(v1.feature_importances_, index=feature_names)
print(importances.sort_values(ascending=False).to_string())

print("\n" + "=" * 70)
print("DECISION RULES")
print("=" * 70)
print(export_text(v1, feature_names=feature_names, show_weights=True))

print("=" * 70)
print("ROOT SPLIT AND SUBSEQUENT SPLITS")
print("=" * 70)
tree = v1.tree_
for node_id in range(tree.node_count):
    is_split = tree.children_left[node_id] != tree.children_right[node_id]
    if not is_split:
        continue
    feat = feature_names[tree.feature[node_id]]
    thresh = tree.threshold[node_id]
    left = int(tree.children_left[node_id])
    right = int(tree.children_right[node_id])
    heading = "Root split" if node_id == 0 else f"Node {node_id} split"
    print(f"{heading}: {feat} <= {thresh:.4f}")
    print(f"  Left  (<= threshold) -> node {left}")
    print(f"  Right (>  threshold) -> node {right}")

fig, ax = plt.subplots(figsize=(22, 12))
plot_tree(
    v1,
    feature_names=feature_names,
    class_names=["Checked-in", "No-show"],
    filled=True,
    rounded=True,
    node_ids=True,
    impurity=True,
    proportion=False,
    fontsize=9,
    ax=ax,
)
ax.set_title("Decision Tree v1 (max_depth=3)")
plt.tight_layout()
plt.savefig("decision_tree.png", dpi=200, bbox_inches="tight")
plt.close()
print("\nSaved tree visualization to decision_tree.png")

y_pred_baseline = np.zeros(len(y_test), dtype=int)
y_pred_v1 = v1.predict(X_test)
y_pred_v1_train = v1.predict(X_train)


def evaluate_predictions(name, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    return {
        "model": name,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "accuracy": accuracy,
        "precision_no_show": precision,
        "recall_no_show": recall,
        "confusion_matrix": cm,
    }


def print_evaluation(result):
    cm = result["confusion_matrix"]
    print(f"\n{result['model']}")
    print("-" * 70)
    print("Confusion matrix (positive class = no-show = 1)")
    print("                        Predicted Checked-in   Predicted No-show")
    print(f"Actual Checked-in (0)    TN = {cm[0, 0]:<3}             FP = {cm[0, 1]}")
    print(f"Actual No-show (1)       FN = {cm[1, 0]:<3}             TP = {cm[1, 1]}")
    print(f"Accuracy:              {result['accuracy']:.4f}")
    print(f"Precision (no-shows):  {result['precision_no_show']:.4f}")
    print(f"Recall (no-shows):     {result['recall_no_show']:.4f}")


baseline_result = evaluate_predictions("Baseline (always checked-in)", y_test, y_pred_baseline)
v1_result = evaluate_predictions("Decision tree v1", y_test, y_pred_v1)
v1_train_accuracy = accuracy_score(y_train, y_pred_v1_train)

print("\n" + "=" * 70)
print("TEST SET EVALUATION (120 unseen appointments)")
print("=" * 70)
print_evaluation(baseline_result)
print_evaluation(v1_result)

print("\n" + "=" * 70)
print("v1 TRAIN VS TEST ACCURACY")
print("=" * 70)
print(f"v1 training accuracy: {v1_train_accuracy:.4f}")
print(f"v1 test accuracy:     {v1_result['accuracy']:.4f}")
gap = v1_train_accuracy - v1_result["accuracy"]
print(f"Train - test gap:     {gap:.4f}")

evaluation_table = pd.DataFrame(
    [
        {
            "model": "baseline",
            "TN": baseline_result["TN"],
            "FP": baseline_result["FP"],
            "FN": baseline_result["FN"],
            "TP": baseline_result["TP"],
            "accuracy": baseline_result["accuracy"],
            "precision_no_show": baseline_result["precision_no_show"],
            "recall_no_show": baseline_result["recall_no_show"],
            "train_accuracy": np.nan,
        },
        {
            "model": "v1",
            "TN": v1_result["TN"],
            "FP": v1_result["FP"],
            "FN": v1_result["FN"],
            "TP": v1_result["TP"],
            "accuracy": v1_result["accuracy"],
            "precision_no_show": v1_result["precision_no_show"],
            "recall_no_show": v1_result["recall_no_show"],
            "train_accuracy": v1_train_accuracy,
        },
    ]
)
evaluation_table.to_csv("model_evaluation.csv", index=False)

print("\n" + "=" * 70)
print("COMPARISON TABLE")
print("=" * 70)
print(evaluation_table.to_string(index=False))
print("\nSaved comparison table to model_evaluation.csv")


def plot_labeled_confusion_matrix(ax, cm, title):
    cell_labels = np.array(
        [
            [f"TN\n{cm[0, 0]}", f"FP\n{cm[0, 1]}"],
            [f"FN\n{cm[1, 0]}", f"TP\n{cm[1, 1]}"],
        ]
    )
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Checked-in (0)", "No-show (1)"])
    ax.set_yticklabels(["Checked-in (0)", "No-show (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                cell_labels[i, j],
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color="white" if cm[i, j] > thresh else "black",
            )
    return im


fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
plot_labeled_confusion_matrix(
    axes[0],
    baseline_result["confusion_matrix"],
    "Baseline (always checked-in)",
)
plot_labeled_confusion_matrix(
    axes[1],
    v1_result["confusion_matrix"],
    "Decision tree v1",
)
fig.suptitle("Confusion Matrices on 120 Unseen Test Appointments", fontsize=14)
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=200, bbox_inches="tight")
plt.close()
print("Saved confusion matrices to confusion_matrices.png")


def make_appointment_row(
    lead_time_days,
    prior_no_shows,
    age,
    distance_miles,
    sms_reminder,
    new_patient,
    appointment_hour,
):
    return pd.DataFrame(
        [
            {
                "lead_time_days": lead_time_days,
                "prior_no_shows": prior_no_shows,
                "age": age,
                "distance_miles": distance_miles,
                "sms_reminder": sms_reminder,
                "new_patient": new_patient,
                "appointment_hour": appointment_hour,
            }
        ],
        columns=feature_names,
    )


def decision_path_steps(row):
    tree_ = v1.tree_
    indicator = v1.decision_path(row)
    node_ids = indicator.indices[indicator.indptr[0] : indicator.indptr[1]]
    values = row.iloc[0]
    steps = []
    for node_id in node_ids:
        is_split = tree_.children_left[node_id] != tree_.children_right[node_id]
        if is_split:
            feat = feature_names[tree_.feature[node_id]]
            thresh = tree_.threshold[node_id]
            value = values[feat]
            comparison = "<=" if value <= thresh else ">"
            steps.append(
                f"node {int(node_id)}: {feat} = {value} {comparison} {thresh:.2f}"
            )
        else:
            steps.append(f"leaf node {int(node_id)}")
    return [int(n) for n in node_ids], steps


def appointment_action(
    lead_time_days,
    prior_no_shows,
    age,
    distance_miles,
    sms_reminder,
    new_patient,
    appointment_hour,
):
    row = make_appointment_row(
        lead_time_days,
        prior_no_shows,
        age,
        distance_miles,
        sms_reminder,
        new_patient,
        appointment_hour,
    )
    prediction = int(v1.predict(row)[0])
    v1.apply(row)
    return "Overbook" if prediction == 1 else "Hold"


appointments = [
    {
        "appointment": "D",
        "lead_time_days": 21,
        "prior_no_shows": 1,
        "age": 27,
        "distance_miles": 9.5,
        "sms_reminder": 0,
        "new_patient": 1,
        "appointment_hour": 15,
    },
    {
        "appointment": "E",
        "lead_time_days": 3,
        "prior_no_shows": 0,
        "age": 61,
        "distance_miles": 2.0,
        "sms_reminder": 1,
        "new_patient": 0,
        "appointment_hour": 9,
    },
]

print("\n" + "=" * 70)
print("APPOINTMENT DECISIONS")
print("=" * 70)

decision_records = []
for appt in appointments:
    features = {k: appt[k] for k in feature_names}
    row = make_appointment_row(**features)
    prediction = int(v1.predict(row)[0])
    leaf_id = int(v1.apply(row)[0])
    path_ids, steps = decision_path_steps(row)
    decision = appointment_action(**features)
    outcome = "no-show" if prediction == 1 else "checked-in"

    print(f"\nAppointment {appt['appointment']}")
    print("-" * 70)
    print("Features:")
    for name in feature_names:
        print(f"  {name}: {features[name]}")
    print("Decision path:")
    for step in steps:
        print(f"  {step}")
    print(f"Leaf node ID:       {leaf_id}")
    print(f"Predicted outcome:  {prediction} ({outcome})")
    print(f"Business decision:  {decision}")

    decision_records.append(
        {
            "appointment": appt["appointment"],
            **features,
            "decision_path": " -> ".join(steps),
            "leaf_node_id": leaf_id,
            "predicted_class": prediction,
            "predicted_outcome": outcome,
            "business_decision": decision,
        }
    )

appointment_decisions = pd.DataFrame(decision_records)
appointment_decisions.to_csv("appointment_decisions.csv", index=False)
print("\nSaved appointment decisions to appointment_decisions.csv")

COST_TN = 0
COST_FP = -60
COST_FN = -120
COST_TP = 0
N_TEST = len(y_test)
ILLUSTRATIVE_ANNUAL_VOLUME = 10000


def financial_value(result):
    cm = result["confusion_matrix"]
    tn, fp, fn, tp = cm.ravel()
    total = tn * COST_TN + fp * COST_FP + fn * COST_FN + tp * COST_TP
    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "total_value": total,
        "avg_value_per_appointment": total / N_TEST,
        "loss": -total,
    }


baseline_finance = financial_value(baseline_result)
v1_finance = financial_value(v1_result)

total_improvement = v1_finance["total_value"] - baseline_finance["total_value"]
improvement_per_appointment = total_improvement / N_TEST
if baseline_finance["loss"] == 0:
    pct_loss_reduction = 0.0
else:
    pct_loss_reduction = (
        (baseline_finance["loss"] - v1_finance["loss"]) / baseline_finance["loss"] * 100
    )

scale = ILLUSTRATIVE_ANNUAL_VOLUME / N_TEST
annual_baseline = baseline_finance["total_value"] * scale
annual_v1 = v1_finance["total_value"] * scale
annual_savings = annual_v1 - annual_baseline

print("\n" + "=" * 70)
print("FINANCIAL IMPACT (120 test appointments)")
print("=" * 70)
print("Assumptions: TN = $0, FP = -$60, FN = -$120, TP = $0")
print()
print("Baseline (always checked-in)")
print(f"  TN={baseline_finance['TN']}, FP={baseline_finance['FP']}, "
      f"FN={baseline_finance['FN']}, TP={baseline_finance['TP']}")
print(f"  1. Total financial value:              ${baseline_finance['total_value']:,.2f}")
print(f"  2. Average value per appointment:      ${baseline_finance['avg_value_per_appointment']:,.2f}")
print()
print("Decision tree v1")
print(f"  TN={v1_finance['TN']}, FP={v1_finance['FP']}, "
      f"FN={v1_finance['FN']}, TP={v1_finance['TP']}")
print(f"  1. Total financial value:              ${v1_finance['total_value']:,.2f}")
print(f"  2. Average value per appointment:      ${v1_finance['avg_value_per_appointment']:,.2f}")
print()
print("v1 vs baseline")
print(f"  3. Total financial improvement:        ${total_improvement:,.2f}")
print(f"  4. Improvement per appointment:        ${improvement_per_appointment:,.2f}")
print(f"  5. Percentage reduction in losses:     {pct_loss_reduction:.2f}%")
print()
print("6. Projected annual values")
print(f"  Illustrative assumption (NOT from the dataset): {ILLUSTRATIVE_ANNUAL_VOLUME:,} appointments/year")
print(f"  Baseline annual financial value:       ${annual_baseline:,.2f}")
print(f"  v1 annual financial value:             ${annual_v1:,.2f}")
print(f"  Annual savings (v1 vs baseline):       ${annual_savings:,.2f}")

financial_summary = pd.DataFrame(
    [
        {
            "model": "baseline",
            "n_test_appointments": N_TEST,
            "TN": baseline_finance["TN"],
            "FP": baseline_finance["FP"],
            "FN": baseline_finance["FN"],
            "TP": baseline_finance["TP"],
            "total_financial_value": baseline_finance["total_value"],
            "avg_value_per_appointment": baseline_finance["avg_value_per_appointment"],
            "total_improvement_vs_baseline": 0.0,
            "improvement_per_appointment": 0.0,
            "pct_reduction_in_losses": 0.0,
            "illustrative_annual_volume": ILLUSTRATIVE_ANNUAL_VOLUME,
            "projected_annual_value": annual_baseline,
            "projected_annual_savings_vs_baseline": 0.0,
        },
        {
            "model": "v1",
            "n_test_appointments": N_TEST,
            "TN": v1_finance["TN"],
            "FP": v1_finance["FP"],
            "FN": v1_finance["FN"],
            "TP": v1_finance["TP"],
            "total_financial_value": v1_finance["total_value"],
            "avg_value_per_appointment": v1_finance["avg_value_per_appointment"],
            "total_improvement_vs_baseline": total_improvement,
            "improvement_per_appointment": improvement_per_appointment,
            "pct_reduction_in_losses": pct_loss_reduction,
            "illustrative_annual_volume": ILLUSTRATIVE_ANNUAL_VOLUME,
            "projected_annual_value": annual_v1,
            "projected_annual_savings_vs_baseline": annual_savings,
        },
    ]
)
financial_summary.to_csv("financial_summary.csv", index=False)
print("\nSaved financial comparison to financial_summary.csv")




