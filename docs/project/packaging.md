# Packaging and PyPI

This page records why the package is not on PyPI today, what the name options are, and
the exact steps that would put it there. None of it changes the import name: users
would still write `import lattice`.

## Current state

| Item | Value |
| --- | --- |
| Distribution name in `pyproject.toml` | `hachure-lattice` |
| Version source | `src/lattice/__about__.py` (`1.0.1`) |
| Build backend | Hatchling |
| Distribution channel | GitHub Releases (`v1.0.0` wheel + sdist); PyPI once `v1.0.1` is published |
| Import package | `lattice` |

## The name problem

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

## Recommendation: `hachure-lattice`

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
normalisation affects the wheel filename (`hachure_lattice-1.0.1-py3-none-any.whl`), not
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

## What publishing would take

Everything below is implemented in `pyproject.toml` and `.github/workflows/publish.yml`.
It lands together with this documentation so that the docs URL, the badge and the
distribution name cannot drift apart.

1. **Rename the distribution** in `pyproject.toml`:

    ```toml
    [project]
    name = "hachure-lattice"
    ```

    Leave `packages = ["src/lattice"]` untouched so the import name does not change.

2. **Bump the version** in `src/lattice/__about__.py`. Hatchling reads it from there;
   PyPI will not accept a version that already exists.

3. **Add project URLs** so the PyPI sidebar points somewhere useful:

    ```toml
    [project.urls]
    Repository = "https://github.com/hachure-ai/Lattice"
    Documentation = "https://hachure-lattice.readthedocs.io/"
    Checkpoints = "https://huggingface.co/hachure-ai/Lattice"
    ModelScope = "https://modelscope.cn/models/hachure-ai/Lattice"
    Changelog = "https://github.com/hachure-ai/Lattice/releases"
    ```

4. **Build and check** the artifacts locally:

    ```bash
    python -m build
    twine check dist/*
    ```

5. **Publish with Trusted Publishing**, not a long-lived API token. Create a pending
    publisher on PyPI for project `hachure-lattice`, repository `hachure-ai/Lattice`,
    workflow `publish.yml`, environment `pypi`, then push a version tag (`v*`) and the
    workflow builds, uploads to PyPI and attaches the same artifacts to the release.
    Enter the normalised project name `hachure-lattice`, not a dotted spelling.

6. **Keep GitHub Releases** as the source of truth for the sdist and wheel. PyPI and the
   release page can carry identical artifacts.

7. **Update the install instructions** in `README.md` and
   [Installation](../getting-started/installation.md) to show `pip install hachure-lattice`,
   while keeping the release-wheel line as an offline fallback.

## Risk: name confusion

Someone typing `pip install lattice` will install the data-modelling framework. Three
cheap mitigations:

- state the distribution name in the first screen of the README,
- keep the `pip install hachure-lattice` line in every quickstart snippet,
- put the docs URL in `[project.urls]` so the PyPI page links to this site.

A `lattice` alias package cannot be published: the name is taken. A
`hachure-lattice[pypi]` hint in the docs is the closest substitute.

One collision remains by design: the data-modelling wheel ships a top-level `lattice/`
package too, so having both installed puts two files at the same path. Moving the import
to `hachure.lattice` is the only way to remove that, and it is a breaking change.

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

Pick one host before the first public release; running both means two canonical URLs.
Read the Docs is the lower-effort option because `.readthedocs.yaml` is already in the
repository, and GitHub Pages stays silent until it is switched on.

See [Contributing](contributing.md) for how to build and preview the site, and what to
change if the project slug changes.
