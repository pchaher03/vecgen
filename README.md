# vecgen

[![CI](https://github.com/pchaher03/vecgen/actions/workflows/ci.yml/badge.svg)](https://github.com/pchaher03/vecgen/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/vecgen.svg)](https://pypi.org/project/vecgen/)
[![Python versions](https://img.shields.io/pypi/pyversions/vecgen.svg)](https://pypi.org/project/vecgen/)

**Declarative, reproducible synthetic datasets with dependent columns, plus data corruption that comes with a ground-truth report.**

`vecgen` (short for **Vectorized Generator**) lets you describe a dataset as rules, distributions, and dependencies between columns, generate it deterministically with a seed, and then break it on purpose while recording exactly what was broken. You can also inject rule-driven values and edge cases into existing `pandas` DataFrames, Series, and `numpy` arrays.

All outputs are native `pandas` and `numpy` structures, making `vecgen` immediately compatible with **scikit-learn**, **PyTorch**, and **TensorFlow** without extra dependencies.

## Key Features

* **Conditional & Dependent Columns:** Define a column differently per condition (`when="country == 'MX'"`), or make distribution parameters depend on other columns (`mean="age * 800"`). Columns are resolved in dependency order, so you can declare them in any order.
* **Corruption with a Ground-Truth Report:** `inject_nulls`, `inject_duplicates`, and `inject_outliers` can return a `CorruptionReport` listing every row, column, and value they changed. Use it to check that your pipeline or validation rules caught what they should have.
* **Serializable Builders:** Save a `DatasetBuilder` definition to JSON and reload it later. The same JSON plus the same seed gives the same dataset.
* **Pandas & NumPy Polymorphism:** Accepts `pd.DataFrame`, `pd.Series`, and 1D/2D `np.ndarray` inputs and returns the exact same type, shape, and preserved index/column metadata.
* **Flexible Rule Engine:** Define conditional logic using boolean masks, Python callables (`lambda df: ...`), or pandas query strings (`"age >= 18 and country == 'MX'"`).
* **ML-Ready Dataset Builder:** Generate synthetic DataFrames via `.build()` or export pure NumPy `(X, y)` feature/target arrays directly via `.build_numpy(target=...)`.
* **Vectorized & Deterministic:** Built purely on NumPy and pandas vectorized operations, non-destructive by default (`inplace=False`), and fully reproducible via `seed`.

## Installation

```bash
pip install vecgen
```

For local development:

```bash
git clone https://github.com/pchaher03/vecgen.git
cd vecgen
pip install -e ".[dev]"
```

## Quickstart

### 1. Generate a Dataset with Conditional and Dependent Columns

```python
from vecgen import DatasetBuilder

builder = DatasetBuilder(rows=10_000, seed=42)

builder.add_distribution("age", dist="normal", mean=35, std=10, clip=(18, 90), dtype="int64")
builder.add_choice("country", choices=["MX", "US", "CA"], weights=[0.5, 0.3, 0.2])

# Parameters can be expressions of other columns
builder.add_distribution("income", dist="normal", mean="age * 800", std=6_000, clip=(0, None))

# Same column, different behavior per condition (first match wins; no `when` = fallback)
builder.add_distribution("spend", dist="lognormal", mean=4.0, sigma=0.5, when="country == 'MX'")
builder.add_distribution("spend", dist="normal", mean=150, std=40, when="country == 'US'")
builder.add_distribution("spend", dist="normal", mean=120, std=30)

# Rules can depend on any column; declaration order does not matter
builder.add_rule("is_eligible", rule="age >= 21 and country in ['MX', 'US']", value=1, default=0)

# Export as a pandas DataFrame
df = builder.build()

# Or export directly as NumPy (X, y) arrays for scikit-learn / PyTorch / TensorFlow
X, y = builder.build_numpy(target="is_eligible")
```

Dependencies in string rules and expressions are detected automatically. If you use a callable, declare its inputs with `depends_on=["age"]`. Circular dependencies raise `CircularDependencyError`.

### 2. Corrupt the Data and Get a Ground-Truth Report

```python
import vecgen as vg

dirty, report = vg.inject_outliers(
    df, cols=["spend"], rate=0.05, magnitude=5, seed=42, return_report=True
)

report.summary()     # counts per corruption kind and column
report.to_frame()    # row_position, index_label, column, kind, original_value, new_value

# Compare against whatever your pipeline flagged
flagged = my_outlier_detector(dirty)          # boolean row mask or row positions
result = report.evaluate(flagged, kind="outlier")
print(result.recall, result.precision, result.missed)
```

Reports can be combined with `+`, so you can inject nulls, duplicates, and outliers in sequence and keep a single manifest. Without `return_report=True` the injectors return just the corrupted data, so they still work inside `df.pipe(...)`.

### 3. Save and Reload a Builder

```python
builder.to_json("orders_v1.json")
same_builder = DatasetBuilder.from_json("orders_v1.json")
assert same_builder.build().equals(df)
```

Only JSON-representable definitions can be exported: string rules, string expressions, and scalar parameters. Callables and boolean masks raise a `SchemaError` that names the offending column. Loaded rules are evaluated as pandas expressions, so treat JSON files from untrusted sources the way you would treat any config that contains code.

### 4. Augment an Existing DataFrame or NumPy Array

```python
import numpy as np
import pandas as pd
import vecgen as vg

df = pd.DataFrame({
    "age": [17, 25, 68, 42],
    "spend": [20.0, 150.0, 300.0, 85.0],
})

df = (
    df.pipe(vg.set_values, col="tier", rule="spend >= 100", value="premium", default="standard")
      .pipe(vg.set_values, col="discount", rule=lambda d: d["age"] >= 65, value=0.20, default=0.0)
      .pipe(vg.inject_nulls, cols=["spend"], rate=0.25, seed=42)
)

# Pure 2D NumPy array (returns a copy of the same shape)
arr = np.array([[17, 20.0], [68, 300.0]])
arr_updated = vg.set_values(arr, col=1, rule=lambda x: x[:, 0] >= 65, value=0.0)
```

### 5. Use the Pandas `.gen` Accessor

```python
import pandas as pd
import vecgen  # Registers the .gen accessor on DataFrames and Series

df = pd.DataFrame({"score": [45, 82, 91, 60]})
df = df.gen.apply_rule(col="passed", rule=df["score"] >= 70, value=True, default=False)
```

## What vecgen is (and is not)

`vecgen` preserves the distributions, conditions, and dependencies that you declare. It does not learn them from real data and it does not make privacy guarantees. If you need statistical cloning of real datasets, look at tools such as SDV.

## Project Documentation

* [API Guide](docs/api_guide.md)
* [Project Vision & Requirements (FR-1 – FR-11, NFR-1 – NFR-7)](docs/project_vision.md)
* [Repository & Architecture Structure](docs/project_structure.txt)

## License

Distributed under the MIT License. See `LICENSE` for more information.