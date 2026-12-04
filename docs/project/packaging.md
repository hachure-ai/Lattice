# Packaging and PyPI

This page records why the package is not on PyPI today, what the name options are, and
the exact steps that would put it there. None of it changes the import name: users
would still write `import lattice`.

## Current state

| Item | Value |
| --- | --- |
| Distribution name in `pyproject.toml` | `lattice` |
| Version source | `src/lattice/__about__.py` (`1.0.0`) |
| Build backend | Hatchling |
| Distribution channel | wheel + sdist attached to GitHub Releases (`v1.0.0`) |
| Import package | `lattice` |

## The name problem

`lattice` is already taken on PyPI by an unrelated project
([bigladder/lattice](https://github.com/bigladder/lattice), a data-modelling
framework, latest release `0.1.4`). PyPI names are global and permanent: a new project
cannot reuse the name, even with a different description or owner.

Availability checked against the PyPI JSON API on 2026-12-03:

| Candidate | Status |
| --- | --- |
| `lattice` | **taken** |
| `lattice-core` | taken |
| `lattice-tab` | **available** |
| `lattice-tabs` | available |
| `lattice-tabular` | available |
| `lattice-tfm` | available |
| `lattice-icl` | available |

## Recommendation: `lattice-tab`

`lattice-tab` is the shortest available name that still reads as "Lattice, tabular".
It preserves the brand, sorts next to the other candidate names, and does not force a
rename of the import package.

```bash
pip install lattice-tab      # would install the `lattice` package
```

Key point: **the distribution name and the import name are independent.** PEP 503
normalisation affects the wheel filename (`lattice_tab-1.0.1-py3-none-any.whl`), not the
module inside it. Keeping `[tool.hatch.build.targets.wheel] packages = ["src/lattice"]`
means every line of existing user code keeps working.

### Alternatives considered

| Option | Why not |
| --- | --- |
| `lattice-tabular` | clearer, but longer to type and no more discoverable |
| `lattice-tfm` | "TFM" is jargon outside the tabular-foundation-model community |
| `hachure-lattice` | ties the package to the organisation rather than the model family |
| Rename the import to `lattice_tab` | breaks every existing script and notebook for no benefit |
| Stay on GitHub Releases only | works, but loses `pip install`, dependency resolution, mirrors, and discoverability |

## What publishing would take

Everything below is a packaging change, deliberately **not** part of this documentation
branch. It belongs in its own pull request so that the docs site can be reviewed on its
own.

1. **Rename the distribution** in `pyproject.toml`:

    ```toml
    [project]
    name = "lattice-tab"
    ```

    Leave `packages = ["src/lattice"]` untouched so the import name does not change.

2. **Bump the version** in `src/lattice/__about__.py`. Hatchling reads it from there;
   PyPI will not accept a version that already exists.

3. **Add project URLs** so the PyPI sidebar points somewhere useful:

    ```toml
    [project.urls]
    Repository = "https://github.com/hachure-ai/Lattice"
    Documentation = "https://lattice-tab.readthedocs.io/"
    Checkpoints = "https://huggingface.co/hachure-ai/Lattice"
    Changelog = "https://github.com/hachure-ai/Lattice/releases"
    ```

4. **Build and check** the artifacts locally:

    ```bash
    python -m build
    twine check dist/*
    ```

5. **Publish with Trusted Publishing**, not a long-lived API token. Create a pending
    publisher on PyPI for project `lattice-tab`, repository `hachure-ai/Lattice`,
    workflow `publish.yml`, environment `pypi`, then let the workflow build and upload
    on a tagged release.

6. **Keep GitHub Releases** as the source of truth for the sdist and wheel. PyPI and the
   release page can carry identical artifacts.

7. **Update the install instructions** in `README.md` and
   [Installation](../getting-started/installation.md) to show `pip install lattice-tab`,
   while keeping the release-wheel line as an offline fallback.

## Risk: name confusion

Someone typing `pip install lattice` will install the data-modelling framework. Three
cheap mitigations:

- state the distribution name in the first screen of the README,
- keep the `pip install lattice-tab` line in every quickstart snippet,
- put the docs URL in `[project.urls]` so the PyPI page links to this site.

A `lattice` alias package cannot be published: the name is taken. A `lattice-tab[pypi]`
hint in the docs is the closest substitute.

## Documentation hosting

The site is configured for both Read the Docs and GitHub Pages:

| Host | URL | Configuration |
| --- | --- | --- |
| Read the Docs | `lattice-tab.readthedocs.io` | `.readthedocs.yaml` |
| GitHub Pages | repository Pages URL | `.github/workflows/docs.yml` |

The Read the Docs slug `lattice` is also taken by another project, which is a second
reason to standardise on `lattice-tab` for both the package and the documentation
project. Read the Docs additionally gives version switching (`latest`, tags), a search
backend and the badge used on the home page.

See [Contributing](contributing.md) for how to build and preview the site, and what to
change if the project slug changes.
