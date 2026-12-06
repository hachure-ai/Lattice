# Input schema validation

A model that silently accepts anything is convenient in a notebook and dangerous in a
pipeline. `lattice.data.schema` freezes what a table is supposed to look like, so a bad
batch fails before it reaches the model.

```python
import json
import pandas as pd

from lattice.data.schema import InputSchema

reference = pd.DataFrame({
    "temperature": [16.0, 18.0, 23.0],
    "source": ["store", "web", "web"],
    "open": [True, True, False],
})

schema = InputSchema.infer(reference, closed_domains=["source"], observed_bounds=["temperature"])
payload = json.dumps(schema.to_dict())

restored = InputSchema.from_dict(json.loads(payload))
issues = restored.validate(pd.DataFrame({
    "temperature": [19.5, 24.0],
    "source": ["app", None],
    "open": [True, False],
}))

for issue in issues:
    print(issue.column, issue.code, issue.count)
# temperature above_maximum 1
# source missing_values 1
# source unknown_values 1
```

## What is inferred

`InputSchema.infer(frame)` records, per column: order, dtype family, and whether
missing values were observed. Two options tighten selected columns:

| Option | Effect |
| --- | --- |
| `closed_domains=["source"]` | only the observed categories are allowed |
| `observed_bounds=["temperature"]` | the observed min/max become hard bounds |

Both accept a single label or a sequence of labels, and both apply only to the named
columns. Inference requires at least one row and unique column labels; an infinite
value in a numeric reference column is rejected rather than turned into a bound.

## The three dataclasses

| Class | Fields |
| --- | --- |
| `ColumnSchema` | `name`, `kind`, `allow_missing=True`, `minimum`, `maximum`, `allowed_values` |
| `InputSchema` | `columns`, an ordered tuple of `ColumnSchema` |
| `SchemaIssue` | `code`, `column`, `count`, `detail` |

`kind` is one of `"numeric"`, `"categorical"`, `"boolean"`, `"datetime"`,
`"timedelta"`. Bounds require a numeric column, `allowed_values` must be unique
scalars, and duplicate column names are rejected at construction time.

Column specs can also be written by hand when there is no reference frame:

```python
from lattice.data.schema import ColumnSchema, InputSchema

schema = InputSchema((
    ColumnSchema("temperature", "numeric", allow_missing=False, minimum=-40, maximum=60),
    ColumnSchema("source", "categorical", allowed_values=("store", "web", "app")),
    ColumnSchema("open", "boolean"),
))
```

## Issue codes

| Code | Meaning |
| --- | --- |
| `duplicate_columns` | the frame has repeated column labels; no further checks run |
| `missing_column` | an expected column is absent |
| `unexpected_column` | an extra column appeared |
| `column_order` | same set of columns, different order |
| `missing_values` | missing values in a column that forbids them |
| `dtype` | dtype family differs from the expectation |
| `nonfinite_values` | `inf`/`-inf` in a numeric column |
| `below_minimum`, `above_maximum` | bounds violated |
| `unknown_values` | values outside a closed domain |

Each issue carries the affected row count when counting makes sense. A `dtype`
mismatch short-circuits further checks for that column, so you get one clear error
rather than a cascade.

## Serialization

`to_dict()` emits `{"version": 1, "columns": [...]}` — plain JSON scalars only.
`from_dict()` validates the version and restores the schema, which makes it safe to
store next to a model artifact or in a schema registry.

```python
from pathlib import Path

Path("contracts/temperature.json").write_text(json.dumps(schema.to_dict(), indent=2))
schema = InputSchema.from_dict(json.loads(Path("contracts/temperature.json").read_text()))
```

## Patterns

=== "Gate a serving endpoint"

    ```python
    issues = schema.validate(request_frame)
    if issues:
        raise ValueError(issues)     # 400 with a machine-readable payload
    prediction = clf.predict(request_frame)
    ```

=== "Pre-flight a batch job"

    ```python
    for path in sorted(bucket.glob("*.parquet")):
        issues = schema.validate(pd.read_parquet(path))
        if issues:
            print(path.name, [i.code for i in issues])
    ```

=== "Detect drift in domains"

    ```python
    schema = InputSchema.infer(train_frame, closed_domains=["channel"])
    unseen = [i for i in schema.validate(new_frame) if i.code == "unknown_values"]
    ```

## Relationship to the estimator

Schema validation is independent of `fit`/`predict`: it does not check the model, only
the table. That separation is deliberate — validate the contract at the boundary, and
let the encoder handle the missing values and unseen categories that the contract
permits.

Note that a column the schema marks as `datetime` will be dropped by the estimator's
encoder, which only selects numeric and categorical/boolean columns. If a timestamp
matters, expand it into numeric features first and validate the expanded columns.
