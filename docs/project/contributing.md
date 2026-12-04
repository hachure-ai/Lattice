# Contributing

Documentation changes are welcome, including on this branch, where the goal is to make
the docs site good enough to stand on its own. Code changes are out of scope here: the
site describes the library as it is on `main`.

## How the site is built

| Piece | Role |
| --- | --- |
| [MkDocs](https://www.mkdocs.org/) + [Material for MkDocs](https://squidfunk.github.io/mkdocs-material/) | static site generator and theme |
| [mkdocstrings](https://mkdocstrings.github.io/) | renders the API reference from `src/lattice` docstrings |
| `mkdocs.yml` | navigation, theme, extensions |
| `docs/stylesheets/extra.css` | the Lattice palette and layout overrides |
| `requirements-docs.txt` | pinned docs toolchain |

The API reference is generated, not written: it reads the NumPy-style docstrings in
`src/lattice` at build time. That keeps the reference honest, and it means a docstring
improvement is a documentation improvement.

## Build locally

```bash
python -m venv .venv-docs
source .venv-docs/bin/activate
pip install -r requirements-docs.txt
mkdocs serve
```

Use Python 3.11 or newer for the docs environment: `mkdocstrings` 1.x requires it,
even though the library itself still supports 3.10. CI and Read the Docs both build
with 3.12.

Then open `http://127.0.0.1:8000`. Editing any page or any docstring under `src/`
triggers a live reload.

To check exactly what the host will build:

```bash
mkdocs build --strict
```

`--strict` turns warnings into errors: broken internal links, unknown anchors and
malformed API directives all fail the build locally instead of on the server.

## Where content lives

| Section | Files | Audience |
| --- | --- | --- |
| Get started | `docs/getting-started/*.md` | first ten minutes with the library |
| User guide | `docs/guide/*.md` | task-oriented: classification, performance, persistence, attribution |
| Reference | `docs/reference/*.md` | exhaustive parameter and environment listings |
| Benchmarks | `docs/benchmarks.md` | results and how to read them |
| Project | `docs/project/*.md` | citation, packaging, contribution, FAQ |

Navigation order is controlled by `nav:` in `mkdocs.yml`. A page that is not in `nav`
still builds, but it will not be reachable from the sidebar.

## Writing conventions

- American English, second person, present tense ("pass `model_size="tiny"`", not "the
  model size may be passed").
- Lead with runnable code, then explain. Every snippet should be executable against the
  released checkpoints.
- Parameters belong in tables, with the default in its own column. Prose explains
  interactions and pitfalls.
- Numbers must be traceable to the paper, the README or the source. Do not estimate
  speedups or sizes.
- Note the asymmetry when defaults differ between estimator classes; the classifier and
  regressor disagree on `outlier_threshold`, and that surprises people.
- Keep cross-references as Markdown links to `.md` files; MkDocs rewrites them to the
  right URLs and validates them under `--strict`.

## Adding API documentation

New public objects are documented by adding a directive to
`docs/reference/api.md`:

```markdown
::: lattice.module.thing
    options:
      heading_level: 3
```

Requirements: the object must be importable through the `paths: [src]` setting, and it
must have a docstring. Private members (`_`-prefixed) are filtered out by the handler
configuration.

## Images and diagrams

- Prefer an inline SVG inside a `.lattice-diagram` container: it inherits the theme
  colours through CSS custom properties and stays sharp at any zoom.
- Reference the existing brand assets in `docs/` (`lattice-lockup.svg`,
  `lattice-lockup-dark.svg`, `lattice-overview.png`) instead of re-exporting them.
- Wrap figures in `<figure class="lattice-figure" markdown>` so the caption styling and
  border stay consistent.

## Enabling the hosts

Two hosts are configured; either can be used on its own.

**Read the Docs** — import the repository once, then the rest is automated:

1. sign in to [readthedocs.org](https://readthedocs.org/) with GitHub,
2. *Add project* → *Import a repository* → `hachure-ai/Lattice`,
3. keep the project slug `hachure-lattice` so URLs and the badge match,
4. the build reads `.readthedocs.yaml`: Ubuntu 24.04, Python 3.12,
   `requirements-docs.txt`, `mkdocs.yml`,
5. set the default branch and enable *Build pull requests* if you want previews.

If the slug has to change, update three places: `site_url` in `mkdocs.yml`, the badge
URL in `docs/index.md`, and the hosting table in `docs/project/packaging.md`.

**GitHub Pages** — one switch, then CI does the rest:

1. *Settings* → *Pages* → *Source*: **GitHub Actions**,
2. push to the docs branch; `.github/workflows/docs.yml` builds with
   `mkdocs build --strict` and deploys the artifact,
3. the workflow needs `pages: write` and `id-token: write`, already declared.

The two hosts can serve the same commit; keep `site_url` pointed at the canonical one.

## Submitting changes

1. Branch from `main`, keep the change scoped to `docs/`, `mkdocs.yml`,
   `requirements-docs.txt`, `.readthedocs.yaml` or `.github/workflows/docs.yml`.
2. Run `mkdocs build --strict` and fix warnings.
3. Check the dark theme and a narrow viewport before opening the pull request.
4. Describe what was wrong for a reader, not what you edited.

Do not include changes to `src/`, `tests/` or `pyproject.toml` in a documentation pull
request — including the PyPI rename, which belongs in its own packaging change. See
[Packaging and PyPI](packaging.md).
