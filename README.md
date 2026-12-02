# Clinic Appointment No-Show Decision Tree

This project trains a shallow decision tree to predict whether a clinic appointment will be a no-show, then uses those predictions to recommend **Overbook** or **Hold**. The goal is to reduce unused appointment slots without overbooking patients who are likely to check in.

## Business problem

Missed appointments leave clinic time unused. A conservative policy that never overbooks avoids double-booking, but it also absorbs every no-show as a lost slot. A model that flags likely no-shows can support selective overbooking: hold the slot when the patient is predicted to check in, and overbook when the patient is predicted to miss.

The positive class is **no-show**. That choice matches the business action: overbooking is only useful if the model actually finds no-shows.

## Dataset

`clinic_appointments.csv` contains **400 appointments** and 8 columns. Seven columns are predictors; `no_show` is the target.

Predictor features, in training order:

1. `lead_time_days` — days between booking and the appointment
2. `prior_no_shows` — previous missed appointments
3. `age`
4. `distance_miles`
5. `sms_reminder` — 1 if an SMS reminder was sent, otherwise 0
6. `new_patient` — 1 if the patient is new, otherwise 0
7. `appointment_hour`

There are no missing values and no duplicate rows in this file. Overall, 309 appointments are checked-in and 91 are no-shows.

## Target encoding and train-test split

The target `no_show` is encoded as:

- `checked-in` → **0**
- `no-show` → **1**

`model.py` splits the data with `sklearn.model_selection.train_test_split` using `test_size=0.30`, `random_state=42`, and `stratify=y` so the no-show rate stays similar in both sets.

| Set | Appointments | Checked-in (0) | No-show (1) | No-show rate |
| --- | ---: | ---: | ---: | ---: |
| Full data | 400 | 309 | 91 | 22.75% |
| Training | 280 | 216 | 64 | 22.86% |
| Testing | 120 | 93 | 27 | 22.50% |

The 120 test appointments are held out. They are not used to choose features, set tree depth, or refit the model.

## Models

**Baseline.** Predict checked-in (0) for every test appointment. This is the “never overbook” policy.

**v1.** `sklearn.tree.DecisionTreeClassifier` with `max_depth=3`, `criterion="gini"`, and `random_state=42`, fit only on `X_train` and `y_train` using all seven features. The fitted tree has actual depth 3 and 7 leaves.

The most important features in v1 are `prior_no_shows` (0.597), `sms_reminder` (0.305), and `age` (0.098). The other four features have importance 0 in this tree. The root split is `prior_no_shows <= 2.5`.

`decision_tree.png` shows the fitted tree with feature names, class names (Checked-in and No-show), node IDs, sample counts, and predicted classes.

## Test-set evaluation

Both policies are scored on the same 120 unseen test appointments. No-show (1) is the positive class. Precision and recall use `zero_division=0`.

| Model | TN | FP | FN | TP | Accuracy | Precision (no-show) | Recall (no-show) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 93 | 0 | 27 | 0 | 0.7750 | 0.0000 | 0.0000 |
| v1 | 86 | 7 | 7 | 20 | 0.8833 | 0.7407 | 0.7407 |

The baseline never predicts a no-show, so it records all 27 actual no-shows as false negatives and has precision and recall of 0. v1 correctly identifies 20 of 27 no-shows, with 7 false positives.

**Training vs testing accuracy for v1**

- Training accuracy: 0.8429
- Test accuracy: 0.8833
- Train − test gap: −0.0405

Test accuracy is slightly higher than training accuracy, so this run does not show overfitting.

Side-by-side labeled confusion matrices are saved in `confusion_matrices.png`. Metric comparison is saved in `model_evaluation.csv`.

## Appointment decisions

`appointment_action()` builds a one-row DataFrame with the seven training features in the same order, predicts with the existing v1 tree, identifies the leaf with `v1.apply()`, and returns:

- **Overbook** if the prediction is no-show (1)
- **Hold** if the prediction is checked-in (0)

The model is not refit when these appointments are scored.

### Appointment D

Features: `lead_time_days=21`, `prior_no_shows=1`, `age=27`, `distance_miles=9.5`, `sms_reminder=0`, `new_patient=1`, `appointment_hour=15`

Decision path:

- node 0: `prior_no_shows = 1.0 <= 2.50`
- node 1: `sms_reminder = 0.0 <= 0.50`
- node 2: `prior_no_shows = 1.0 > 0.50`
- leaf node **4**

Predicted outcome: **no-show (1)**  
Business decision: **Overbook**

### Appointment E

Features: `lead_time_days=3`, `prior_no_shows=0`, `age=61`, `distance_miles=2.0`, `sms_reminder=1`, `new_patient=0`, `appointment_hour=9`

Decision path:

- node 0: `prior_no_shows = 0.0 <= 2.50`
- node 1: `sms_reminder = 1.0 > 0.50`
- node 5: `age = 61.0 > 18.50`
- leaf node **7**

Predicted outcome: **checked-in (0)**  
Business decision: **Hold**

These two cases are saved in `appointment_decisions.csv`.

## Financial impact

Payoffs are applied to the existing test-set confusion matrices:

| Outcome | Meaning | Value |
| --- | --- | ---: |
| TN | Predicted check-in, actually checked in | $0 |
| FP | Overbooked a patient who checked in | −$60 |
| FN | Missed a true no-show (empty slot) | −$120 |
| TP | Predicted no-show, patient no-showed | $0 |

Results on the 120 test appointments:

| | Baseline | v1 |
| --- | ---: | ---: |
| Total financial value | −$3,240.00 | −$1,260.00 |
| Average value per appointment | −$27.00 | −$10.50 |

v1 compared with baseline:

- Total financial improvement: **$1,980.00**
- Improvement per appointment: **$16.50**
- Percentage reduction in financial losses: **61.11%**

v1 reduces missed no-shows from 27 to 7. That savings outweighs the cost of 7 false overbooks at $60 each.

## Annual savings projection

The 10,000 appointments-per-year figure is an **illustrative assumption**, not a count from `clinic_appointments.csv`. Test-set averages are scaled to that volume:

| Policy | Projected annual financial value |
| --- | ---: |
| Baseline | −$270,000.00 |
| v1 | −$105,000.00 |
| Annual savings (v1 vs baseline) | **$165,000.00** |

These figures are stored in `financial_summary.csv`.

## Setup and how to run

From the project root:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `venv\Scripts\activate`.

Explore the raw CSV (no preprocessing, no model):

```bash
python explore.py
```

Train v1, evaluate against the baseline, score appointments D and E, and compute financial results:

```bash
python model.py
```

Run both scripts from the project directory so they can find `clinic_appointments.csv`. `model.py` overwrites the generated CSV and PNG files listed below.

## Generated files

| File | Description |
| --- | --- |
| `decision_tree.png` | Visualization of the fitted v1 tree (`max_depth=3`) |
| `confusion_matrices.png` | Side-by-side test-set confusion matrices for baseline and v1, labeled TN / FP / FN / TP |
| `model_evaluation.csv` | Test metrics for baseline and v1, including v1 training accuracy |
| `appointment_decisions.csv` | Features, decision path, leaf ID, prediction, and Overbook/Hold decision for appointments D and E |
| `financial_summary.csv` | Test-set financial totals, per-appointment values, loss reduction, and the illustrative 10,000-appointment annual projection |

Source files that are not generated: `clinic_appointments.csv`, `explore.py`, and `model.py`.
