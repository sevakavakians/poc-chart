# POC Chart — Predictor Operating Characteristic

A Python library for evaluating and comparing classification models using **Predictor Operating Characteristic** charts — a play on the well-known [ROC (Receiver Operating Characteristic)](https://en.wikipedia.org/wiki/Receiver_operating_characteristic) that addresses several of its limitations.

## Why POC over ROC?

| | ROC | POC |
|---|---|---|
| **Multi-class support** | Binary only (requires one-vs-rest) | Native support for any number of classes |
| **Compare predictors** | Overlapping curves are hard to read | Scatter plot — instant visual comparison of multiple models, parameter sets, or configurations |
| **"I don't know" responses** | Not supported — every input must get a prediction | Built-in support for predictors that abstain when they lack confidence, without penalizing them |
| **Winner identification** | Compare AUC numbers | Glance at the chart — top-right is best, bottom-left is worst |
| **Baseline metric** | AUC (area under curve) | **Alpha (α)** — how much better or worse than randomly guessing on that specific dataset |

## How to Read a POC Chart

<p align="center">
  <img src="images/poc_iris.png" alt="POC Chart — Iris Classification" width="600">
</p>

- **X-axis (Precision)**: Of the predictions the model made, how many were correct? Higher is better.
- **Y-axis (Accuracy)**: Of all the samples, how many did the model attempt to answer *and* get right? Higher means the model responded more often.
- **Vertical cyan line**: The baseline — where random guessing would land for this dataset. For a 3-class problem like Iris, that's 0.33; for 10-class digits, it's 0.10.
- **Alpha (α)**: The horizontal distance from the baseline to each predictor. Positive alpha means the predictor beats random chance. Negative alpha means it's worse than guessing.
- **Dashed lines**: Visually connect each predictor to the baseline, making alpha easy to see at a glance.
- **Tied predictors**: Predictors with the same precision and accuracy share one marker, cut into equal wedges, one per predictor, and they take turns along the dashed line. The legend still lists each of them.

### Reading the quadrants

- **Top-right** — Best predictors: high precision *and* high response rate.
- **Bottom-left** — Worst predictors: low precision and low response rate.
- **Bottom-right** — Conservative predictors: high precision but low response rate. The model says "I don't know" often, but when it *does* answer, it's usually right.
- **Top-left** — Aggressive predictors: always responds but with low precision.

### Non-responding predictors

A key feature of the POC chart is support for predictors that *choose not to respond*. Rather than forcing a guess and being penalized for it, a predictor can return an `unknown_value` (e.g., `None`). This moves the predictor down on the y-axis (lower accuracy) but preserves its precision on the x-axis. A cautious predictor that only answers when confident appears **low and to the right** — it doesn't guess often, but it's right when it does.

## Examples

### Handwritten Digits — 10-class classification

A single KATO predictor classifying handwritten digits (0–9) from the sklearn digits dataset. With 10 classes, random chance is just 0.10 — KATO achieves α=+0.88.

![POC Chart — Digits](images/poc_digits.png)

### Iris — 3-class classification

Classifying iris species (setosa, versicolor, virginica). Random chance baseline at 0.33, KATO achieves α=+0.60.

![POC Chart — Iris](images/poc_iris.png)

### Customer Churn — Binary classification with positive/negative modes

Side-by-side positive and negative mode charts for telecom customer churn prediction. The left chart evaluates precision at predicting "stay" customers; the right chart evaluates precision at predicting "churn" customers. The `positive_classes` parameter controls which direction is evaluated.

![POC Chart — Churn](images/poc_churn.png)

## Installation

```bash
pip install git+https://github.com/sevakavakians/poc-chart.git
```

## Quick Start

```python
from poc_chart import poc_chart

# Single predictor
predicted = ["cat", "dog", "cat", "bird", "dog", "cat"]
actual    = ["cat", "dog", "bird", "bird", "dog", "cat"]

data, ax = poc_chart(predicted, actual, num_classes=3, names="My Model")
```

```python
# Compare multiple predictors
data, ax = poc_chart(
    predicted_labels={"Model A": preds_a, "Model B": preds_b, "Model C": preds_c},
    true_labels={"Model A": actuals, "Model B": actuals, "Model C": actuals},
    num_classes=5,
)
```

```python
# Binary classification with class-aware baseline
data, ax = poc_chart(
    predicted, actual, num_classes=2,
    names="My Model",
    positive_classes={"stay"},  # which class is "positive"
    mode="positive",            # or "negative" for the other direction
)
```

```python
# Non-responding predictor — None means "I don't know"
predicted_cautious = ["cat", None, "cat", None, "dog", "cat"]
data, ax = poc_chart(
    predicted_cautious, actual, num_classes=3,
    names="Cautious Model",
    unknown_value=None,
)
```

## API Reference

### `poc_chart(predicted_labels, true_labels, num_classes, **kwargs)`

All-in-one function: compute metrics and render the chart. Returns `(POCChartData, matplotlib.axes.Axes)`.

| Parameter | Type | Description |
|---|---|---|
| `predicted_labels` | `list` or `dict` | Predicted labels. Pass a list for one predictor, or `{name: [labels]}` for multiple. |
| `true_labels` | `list` or `dict` | Ground-truth labels (same shape as `predicted_labels`). |
| `num_classes` | `int` | Number of distinct classes in the dataset. |
| `names` | `str`, optional | Predictor name (required when passing flat lists). |
| `unknown_value` | any, optional | Value representing "I don't know" (e.g., `None`). |
| `baseline` | `float`, optional | Custom baseline. Defaults to `1/num_classes` or computed from `positive_classes`. |
| `mode` | `str`, optional | `"positive"` (default) or `"negative"`. |
| `positive_classes` | `set`, optional | Classes considered positive (e.g., `{"stay"}`). Enables class-distribution-aware baseline. |
| `**plot_kwargs` | | Passed to `plot_poc()` — includes `figsize`, `title`, `colors`, `save_path`, `ax`, etc. |

### `compute_predictor_metrics(name, predicted_labels, true_labels, num_classes, **kwargs)`

Compute POC metrics for a single predictor without rendering. Returns a `PredictorMetrics` dataclass with `accuracy`, `precision`, `alpha`, `num_correct`, `num_incorrect`, `num_unknown`, and `response_rate`.

### `compute_poc_data(predictors, num_classes, **kwargs)`

Compute metrics for multiple predictors. Input: `{name: (predicted_labels, true_labels)}`. Returns `POCChartData`.

### `plot_poc(data, **kwargs)`

Render a POC chart from pre-computed `POCChartData`. Returns `matplotlib.axes.Axes`.

### `poc_data_from_metrics(metrics, num_classes, **kwargs)`

Build `POCChartData` from pre-computed metric dicts (useful when metrics come from an external system).

## License

MIT
