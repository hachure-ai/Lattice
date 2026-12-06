"""Save input expectations and check a new batch with `pip install pandas`."""

import json

import pandas as pd

from lattice.data.schema import InputSchema


def main():
    reference = pd.DataFrame(
        {"temperature": [16.0, 18.0, 23.0], "source": ["store", "web", "web"], "open": [True, True, False]}
    )
    schema = InputSchema.infer(reference, closed_domains=["source"], observed_bounds=["temperature"])
    saved = json.dumps(schema.to_dict())
    restored = InputSchema.from_dict(json.loads(saved))

    incoming = pd.DataFrame({"temperature": [19.5, 24.0], "source": ["app", None], "open": [True, False]})
    issues = restored.validate(incoming)
    for issue in issues:
        print(f"{issue.column}: {issue.code}, affected rows={issue.count}")


if __name__ == "__main__":
    main()
