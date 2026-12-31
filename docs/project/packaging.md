# Packaging and PyPI

Install [hachure-lattice](https://pypi.org/project/hachure-lattice/) and import
`lattice` in Python. The PyPI name `lattice` belongs to another project that
also provides a module named `lattice`. Use separate environments if you need both.

```bash
python -m pip install --upgrade "hachure-lattice>=1.1.0"
python -c 'from importlib.metadata import version; print(version("hachure-lattice"))'
```

## Release artifacts

Hatchling reads the version from `src/lattice/__about__.py`. The
[publish workflow](https://github.com/hachure-ai/Lattice/blob/main/.github/workflows/publish.yml)
builds a source archive and a Python wheel when a version tag is pushed.
It checks both files with Twine, publishes through the `pypi` environment
using Trusted Publishing and attaches the same artifacts to the
[GitHub release](https://github.com/hachure-ai/Lattice/releases).

The wheel contains the `lattice` package, license and notices. Model weights
are downloaded separately on first fit. See [Checkpoints](../getting-started/checkpoints.md)
for local files and [Installation](../getting-started/installation.md) for dependencies.

## Package naming history

`lattice` is already taken on PyPI by an unrelated project
([bigladder/lattice](https://github.com/bigladder/lattice), a data-modelling
framework, latest release `0.1.4`). PyPI names are global and permanent: a new project
cannot reuse the name, even with a different description or owner.

Availability checked against the PyPI JSON API on 2026-12-04:

| Candidate | Status |
| --- | --- |
| `lattice` | **taken** |
| `lattice-core` | taken |
| `lattice-inference` | taken |
| `hachure` | taken (unrelated ASCII-art package) |
| `hachure-lattice` | **available** |
| `hachure-lattice-mt` | available |
| `lattice-tab` | available |
| `lattice-tabular` | available |
| `lattice-tfm` | available |
| `lattice-icl` | available |

## Why we chose `hachure-lattice`

The distribution ships as `hachure-lattice` while the import package stays `lattice`:

```bash
pip install hachure-lattice      # installs the `lattice` module
```

Why this name:

- it attributes the package to the organisation that maintains the model family, so the
  PyPI page, the documentation site and the GitHub org share one prefix;
- it drops the `lattice-tab` ambiguity — `tab` reads as a browser tab or a table tab
  outside tabular-model circles;
- it follows the ecosystem convention for organisation prefixes (`huggingface-hub`,
  `google-cloud-*`): a hyphen, not a dot;
- it stays short, and sorts next to `hachure-lattice-mt` once the multi-target package
  is published.

Key point: **the distribution name and the import name are independent.** PEP 503
normalisation affects the wheel filename (`hachure_lattice-1.1.0-py3-none-any.whl`), not
the module inside it. Keeping
`[tool.hatch.build.targets.wheel] packages = ["src/lattice"]` means every line of
existing user code keeps working.

### Why not `hachure.lattice`

A dot looks like an npm-style scope, but PyPI has no scoped namespaces. PEP 503 maps
`.`, `_` and `-` to `-`, so `hachure.lattice` and `hachure-lattice` are the same
project and only one of them can exist. The dotted spelling can still be displayed
(`zope.interface` does), but that buys nothing here: the parent name `hachure` belongs
to an unrelated ASCII-art package, so the name would promise a hierarchy that does not
exist. A dotted spelling also trips extras parsing and older tooling.

The dotted form is only meaningful one level down, as the import namespace
(`import hachure.lattice`). That would also remove the top-level `lattice` import
collision with the data-modelling framework, but it breaks every existing
`from lattice import ...` line, so it is left for a future major release.

### Alternatives considered

| Option | Why not |
| --- | --- |
| `lattice-tab` | shortest, but `tab` is ambiguous outside tabular circles and gives the brand no owner |
| `lattice-tabular` | clear, but longer to type and no more discoverable |
| `lattice-tfm` | "TFM" is jargon outside the tabular-foundation-model community |
| `lattice-predictive` | an adjective with no head noun; `predictive` is also a predictive-maintenance search term |
| `lattice-predictor` | reads as a single estimator rather than a model family |
| `hachure.lattice` | no scoped namespaces on PyPI, and the parent name is taken |
| Rename the import to `lattice_hachure` | breaks every existing script and notebook for no benefit |
| Stay on GitHub Releases only | works, but loses `pip install`, dependency resolution, mirrors, and discoverability |

## Documentation hosting

The site is configured for both Read the Docs and GitHub Pages:

| Host | URL | Configuration |
| --- | --- | --- |
| Read the Docs | `hachure-lattice.readthedocs.io` | `.readthedocs.yaml` |
| GitHub Pages | repository Pages URL | `.github/workflows/docs.yml` |

The Read the Docs slug `lattice` is also taken by another project (`ailling/lattice`,
since 2014), which is a second reason to standardise on `hachure-lattice` for both the
package and the documentation project. Read the Docs additionally gives version
switching (`latest`, tags), a search backend and the badge used on the home page.

See [Contributing](contributing.md) for how to build and preview the site, and what to
change if the project slug changes.
