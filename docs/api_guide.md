# `vecgen` API Guide

`vecgen` provides vectorized primitives for rule-based data transformation, declarative synthetic dataset generation with column dependencies, controlled data corruption with ground-truth manifests, and JSON builder serialization.

---

## 1. Polymorphic Transformations (`set_values` & `case_when`)

All core transformation functions accept `pd.DataFrame`, `pd.Series`, and 1D/2D `np.ndarray` objects, returning the exact same container type, shape, and index/column metadata. Inputs are never mutated unless `inplace=True` is passed.

### Rule Formats
Rules can be expressed in three interchangeable formats:
1. **Boolean Masks:** A 1D `np.ndarray` or `pd.Series` of booleans matching the input row count.
2. **Callables:** `lambda data: ...` receiving the input container and returning a 1D boolean mask.
3. **Query Strings:** Pandas expressions such as `"age >= 21 and country in ['MX', 'US']"` (supported on `pd.DataFrame` or 2D `np.ndarray` when `columns=[...]` is provided).

```python
import numpy as np
import pandas as pd
import vecgen as vg

df = pd.DataFrame({
    "age": [17, 25, 68, 42],
    "spend": [20.0, 150.0, 300.0, 85.0],
})

# Single condition (if / else)
df = vg.set_values(df, col="tier", rule="spend >= 100", value="premium", default="standard")

# Multi-condition ordered priority (first matching condition wins)
df = vg.case_when(
    df,
    col="segment",
    cases=[
        ("age >= 65", "senior"),
        ("spend >= 150", "vip"),
    ],
    default="regular",
)

# 2D NumPy array with integer column index
arr = np.array([[17.0, 20.0], [68.0, 300.0]])
updated_arr = vg.set_values(arr, col=1, rule=lambda x: x[:, 0] >= 65, value=0.0)
```

---

## 2. Declarative Dataset Generation (`DatasetBuilder`)

`DatasetBuilder` generates synthetic `pd.DataFrame` tables or NumPy `(X, y)` arrays from statistical distributions, weighted categorical choices, and conditional rules.

### Conditional Branches & Dependent Columns

- **Ordered Branches (`when`):** Registering multiple definitions for the same column creates ordered, first-match-wins branches. A definition without `when` acts as the fallback. If any rows remain unmatched and no fallback is defined, `.build()` raises `SchemaError`.
- **Expression Parameters:** Distribution parameters (`mean`, `std`, `low`, `high`, `scale`, `sigma`) accept either numeric scalars or string expressions referencing other columns (e.g., `mean="age * 800"`).
- **Automatic Topological Sorting:** Dependencies in string rules and parameter expressions are extracted automatically and resolved in dependency order regardless of declaration order. If you pass a Python callable, declare its upstream columns via `depends_on=[...]`. Cycles raise `CircularDependencyError`.
- **Per-Column Seed Isolation:** Each column's random stream is derived deterministically from `(seed, column_name)`, so adding or reordering unrelated columns never alters existing columns.

```python
from vecgen import DatasetBuilder

builder = DatasetBuilder(rows=10_000, seed=42)

# Dependents can be declared before their upstream columns
builder.add_rule(
    "is_eligible",
    rule="age >= 21 and country in ['MX', 'US']",
    value=1,
    default=0,
)
builder.add_distribution(
    "income",
    dist="normal",
    mean="age * 800",
    std=250.0,
    clip=(0.0, None),
)
builder.add_distribution("spend", dist="uniform", low=10.0, high=50.0, when="country == 'MX'")
builder.add_distribution("spend", dist="uniform", low=50.0, high=200.0)  # fallback branch
builder.add_choice("country", choices=["MX", "US", "CA"], weights=[0.5, 0.3, 0.2])
builder.add_distribution("age", dist="randint", low=18, high=75)

# Export as pandas DataFrame (columns returned in declaration order)
df = builder.build()

# Or export as NumPy (X, y) arrays for scikit-learn / PyTorch / TensorFlow
X, y = builder.build_numpy(target="is_eligible")
```

---

## 3. Data Corruption & Ground-Truth Manifests (`CorruptionReport`)

`inject_nulls`, `inject_outliers`, and `inject_duplicates` accept `pd.DataFrame`, `pd.Series`, and 1D/2D `np.ndarray` inputs.

- By default (`return_report=False`), they return only the corrupted container so they compose directly inside `df.pipe(...)`.
- When `return_report=True`, they return `(corrupted_data, report)` where `report` is a `CorruptionReport` recording every modified cell or duplicated row (`row_position`, `index_label`, `column`, `kind`, `original_value`, `new_value`, and `source_row` for duplicates).
- Duplicated rows are appended at the end of the dataset so earlier row positions remain valid.

```python
import vecgen as vg

dirty, r_nulls = vg.inject_nulls(df, cols=["spend"], rate=0.05, seed=42, return_report=True)
dirty, r_outliers = vg.inject_outliers(
    dirty, cols=["spend"], rate=0.02, magnitude=5.0, seed=43, return_report=True
)
dirty, r_dups = vg.inject_duplicates(dirty, rate=0.01, seed=44, return_report=True)

# Merge manifests sequentially using +
manifest = r_nulls + r_outliers + r_dups

print(manifest.summary())
manifest_df = manifest.to_frame()
manifest_json = manifest.to_json()

# Benchmark a detector or validation rule against ground truth
flagged_rows = dirty["spend"] > 1_000.0
eval_result = manifest.evaluate(flagged_rows, kind="outlier")
print(f"Precision: {eval_result.precision:.2f}, Recall: {eval_result.recall:.2f}")
print("Missed row positions:", eval_result.missed)
```

---

## 4. Pandas `.gen` Accessor

Importing `vecgen` automatically registers the `.gen` accessor on `pd.DataFrame` and `pd.Series`:

```python
import pandas as pd
import vecgen  # registers .gen accessor

df = pd.DataFrame({"score": [45, 82, 91, 60], "spend": [10.0, 200.0, 350.0, 40.0]})

df = (
    df.gen.apply_rule(col="passed", rule="score >= 70", value=True, default=False)
      .gen.case_when(col="tier", cases=[("spend >= 300", "gold")], default="base")
      .gen.inject_nulls(cols=["spend"], rate=0.25, seed=7)
)
```

---

## 5. Builder JSON Serialization & Security Notice

`DatasetBuilder` definitions can be serialized to dictionaries or JSON strings/files and reloaded later to reproduce identical datasets from the same seed:

```python
from vecgen import DatasetBuilder

payload = builder.to_dict()
builder.to_json("schema_v1.json")

reloaded = DatasetBuilder.from_json("schema_v1.json")
assert reloaded.build().equals(builder.build())
```

### Serialization Constraints & Untrusted Input Warning

- **JSON-Representable Rules Only:** Only string rules (`"age >= 18"`), string parameter expressions (`"age * 800"`), and scalar values can be serialized. Attempting to export a builder containing Python callables or raw boolean masks raises `SchemaError` naming the offending column.
- **Security Warning:** Reloaded string rules and parameter expressions are evaluated via `pandas.DataFrame.eval()` / `query()`. Treat serialized builder JSON files from untrusted sources the same way you would treat configuration files containing executable code—do not load untrusted JSON schemas without reviewing their rule and expression strings first.