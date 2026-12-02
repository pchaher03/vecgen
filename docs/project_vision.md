# Project Vision & Requirements Specification

## 1. Project Vision
Data scientists, ML engineers, and software developers frequently need realistic tabular and array-based data to test data pipelines, benchmark models, or simulate edge cases—without exposing sensitive production records or writing repetitive boilerplate scripts.

**`vecgen`** (short for **Vectorized Generator**) aims to be the go-to lightweight Python library for **declarative, reproducible, serializable test data**. Users describe a dataset as distributions, rules, and dependencies between columns; generate it deterministically; and then corrupt it on purpose while receiving a ground-truth report of exactly what was changed. By treating rules, distributions, dependencies, and noise injections as composable, vectorized operations on `pandas` DataFrames, Series, and `numpy` arrays, `vecgen` enables reproducible, schema-consistent datasets in a few lines of declarative Python.

All outputs are standard `pandas` and `numpy` data structures, ensuring native, zero-overhead compatibility with downstream ML and data ecosystems including **scikit-learn**, **PyTorch**, and **TensorFlow**.

### Differentiators
`vecgen` does not try to out-fake Faker or out-model SDV. It focuses on three things that are tedious or impossible to do cleanly with hand-written pandas/numpy:
1. **Conditional and dependent columns** declared once, resolved in dependency order, and generated without hand-managed masks (FR-9).
2. **Corruption with a ground-truth manifest**, so pipeline and data-quality tests can assert on exactly which rows and values were broken (FR-10).
3. **Dataset definitions as data**: a builder that round-trips through JSON and reproduces identical output from the same seed (FR-11).

`vecgen` preserves the distributions, conditions, and dependencies that the user declares. It does not learn them from real data and makes no privacy guarantees.

### Target Audience
- **Data & ML Engineers:** Generating synthetic training/validation sets (`X, y` arrays or DataFrames) and testing ETL pipelines against edge cases (nulls, outliers, duplicates, schema shifts).
- **Data Quality & Pipeline Testers:** Verifying that validation rules and anomaly detectors catch known, injected problems, using the corruption report as ground truth.
- **Backend / QA Developers:** Seeding realistic relational/tabular test fixtures with domain-specific business rules, stored as versionable JSON.
- **Data Analysts:** Rapidly prototyping transformations and simulating "what-if" scenarios on existing DataFrames.

### Scope & Non-Goals
- **In Scope:** Rule-based conditional value assignment, statistical distribution sampling, categorical sampling, conditional and dependent column generation, controlled noise/null injection with corruption reports, JSON serialization of builder definitions, and multi-step dataset building for `pd.DataFrame`, `pd.Series`, and 1D/2D `np.ndarray` objects.
- **Out of Scope (Non-Goals):** Schema or rule inference from existing data (users define rules and distributions explicitly), deep-learning tabular synthesis (e.g., GANs/diffusion models), multi-table relational foreign-key inference, privacy guarantees (e.g., differential privacy), YAML or other serialization formats, or distributed compute engines (e.g., Spark/Dask) in v1.x.

---

## 2. Functional Requirements (FR)

| ID | Requirement | Description |
| :--- | :--- | :--- |
| **FR-1** | **Pandas & NumPy Polymorphism** | Core transformation functions must accept `pd.DataFrame`, `pd.Series`, and 1D/2D `np.ndarray` inputs, returning an object of the exact same type, shape, and preserved index/column metadata. |
| **FR-2** | **Dataset & Array Generation from Scratch** | Provide a `DatasetBuilder` API capable of generating synthetic datasets of $N$ rows from column definitions and sequential rules, exporting either a `pd.DataFrame` via `.build()` or a pure `np.ndarray` / `(X, y)` tuple via `.build_numpy(target=...)`. |
| **FR-3** | **Multi-Format Rule Parsing** | Support defining conditional rules via: (a) boolean `pd.Series` or `np.ndarray` masks, (b) callables (`Callable[[DataType], MaskType]`), and (c) pandas-compatible query strings (`str`) for DataFrames or named-column arrays. |
| **FR-4** | **Conditional Value Assignment** | Support single-condition (`if/else`) and multi-condition (`CASE WHEN` / ordered priority) value insertion, allowing static scalars, arrays/Series, or callables as target values. |
| **FR-5** | **Statistical & Categorical Sampling** | Support generating values from common distributions (uniform, normal, lognormal, exponential, randint) and weighted categorical choices across both NumPy and pandas targets. |
| **FR-6** | **Noise & Anomaly Injection** | Provide built-in helpers to inject missing values (`NaN`/`None`), duplicates, or numeric outliers into specified columns or array indices at configurable rates. |
| **FR-7** | **Multiple Ergonomic Interfaces** | Support functional usage (`df.pipe(...)` or `vecgen.set_values(arr, ...)`), declarative builder usage (`DatasetBuilder`), and a registered pandas DataFrame/Series accessor (`df.gen.*`). |
| **FR-8** | **Copy-by-Default Semantics** | All operations on existing DataFrames, Series, or NumPy arrays must return a new copy by default (`inplace=False`) without mutating the input or triggering `SettingWithCopyWarning`. |
| **FR-9** | **Conditional & Dependent Columns** | `DatasetBuilder` column definitions (`add_distribution`, `add_choice`, `add_rule`) accept an optional `when` condition (mask, callable, or query string per FR-3). Multiple definitions of the same column form ordered, first-match-wins branches; a definition without `when` is the fallback, and rows matched by no branch raise `SchemaError` at build time. Distribution parameters (`mean`, `std`, `low`, `high`, ...) may be scalars or string expressions of other columns (e.g. `mean="age * 800"`). Columns are resolved in dependency order (topological sort) regardless of declaration order. Dependencies of string rules and expressions are detected automatically; callables must declare `depends_on=[...]`. Circular dependencies raise `CircularDependencyError`. Each branch samples only its matching rows, using vectorized operations. |
| **FR-10** | **Corruption with Ground-Truth Manifest** | `inject_nulls`, `inject_duplicates`, and `inject_outliers` accept `return_report=True` and then return `(data, CorruptionReport)`; by default they return only the data, preserving FR-1 and `df.pipe(...)` usage. The report records, for every change: output row position, index label, column, corruption kind, original value, and new value (duplicates record their source row). Duplicated rows are appended at the end so earlier row positions stay valid. `CorruptionReport` provides `.summary()`, `.to_frame()`, `.to_json()`, merging via `+`, and `.evaluate(detected, kind=None)`, which compares a boolean row mask, a boolean cell mask, or row positions flagged by the user's pipeline against the manifest and returns precision, recall, and the missed rows. Reports are fully reproducible with a seed (NFR-2). |
| **FR-11** | **Builder Serialization (JSON)** | `DatasetBuilder` provides `.to_dict()`, `.to_json(path=None)`, `.from_dict()`, and `.from_json()`. Serialized definitions include the seed, row count, branches, `when` conditions, and parameter expressions, and a reloaded builder must produce an identical dataset for the same seed. Only JSON-representable definitions are exportable (string rules, string expressions, scalar parameters); callables and masks raise `SchemaError` naming the offending column. Serialization uses only the standard-library `json` module (NFR-3). Loaded expressions are evaluated as pandas expressions, and the documentation must warn that JSON from untrusted sources should be treated like config containing code. |

---

## 3. Non-Functional Requirements (NFR)

| ID | Category | Requirement |
| :--- | :--- | :--- |
| **NFR-1** | **Performance & Vectorization** | All rule evaluations and value insertions must use vectorized NumPy/pandas operations (`np.where`, `np.select`, boolean indexing). Applying 5 rules on 1,000,000 rows must complete in **< 500 ms** on standard hardware. Row-wise Python loops (`.iterrows()`, `axis=1`) are prohibited in core paths. The benchmark suite also covers a `DatasetBuilder` with conditional branches and dependent columns, and corruption with report generation, at 1,000,000 rows; their targets are set after the first measurement. |
| **NFR-2** | **Determinism & Reproducibility** | Every stochastic operation must accept an optional `seed` or `np.random.Generator` parameter, guaranteeing identical output across runs when seeded. Within `DatasetBuilder`, each column's random stream is derived deterministically from the master seed and the column name, so adding or reordering unrelated columns does not change existing ones. |
| **NFR-3** | **Minimal Core Dependencies** | Runtime dependencies in `pyproject.toml` must be restricted strictly to `pandas>=2.0.0` and `numpy>=1.24.0` to prevent dependency conflicts. Serialization uses the standard library only. |
| **NFR-4** | **Dtype Preservation & Safety** | Operations must explicitly manage NumPy and pandas dtypes (including nullable pandas dtypes like `Int64`, `string`, and `boolean`, e.g. when injecting nulls into integer columns) and raise clear, descriptive custom exceptions (`RuleEvaluationError`, `SchemaError`, and `CircularDependencyError`, a subclass of `SchemaError`) on invalid inputs. |
| **NFR-5** | **Type Safety & IDE Support** | 100% of public functions, classes, and methods must include PEP 484 type annotations (using `@overload` where return types mirror input types, including `return_report`) and ship with a `py.typed` marker file. |
| **NFR-6** | **Test Coverage & CI Quality** | Maintain **>= 90% unit test coverage** using `pytest`, `pandas.testing.assert_frame_equal`, and `numpy.testing.assert_array_equal`, enforced via automated linting (`ruff`) and type checking (`mypy`). |
| **NFR-7** | **Python Version Support** | Support all actively maintained Python versions (`>= 3.9`). |

---

## 4. Roadmap Milestones
- **v0.1.0 (MVP):** Polymorphic rule parser (masks, callables, strings), `set_values` for `pd.DataFrame`, `pd.Series`, and `np.ndarray`, core distributions, and `DatasetBuilder` (`.build()` + `.build_numpy()`) with conditional and dependent columns (FR-9).
- **v0.2.0:** Custom `.gen` pandas accessor, and `inject_nulls` / `inject_duplicates` / `inject_outliers` noise helpers with `CorruptionReport` (FR-10).
- **v0.3.0:** JSON export and loading of `DatasetBuilder` definitions (FR-11), and an automated 1M-row benchmarking suite.