# Working in this repository

This is a shared toolbox for forward-modeling a survey: lightcone mocks, survey systematics, image simulation, source injection, and the transfer function between them. Cail Daley and Calum Murray both work here, mostly through agents.

## How we work

- **Work on `main` and push straight to `main`.** Do not open pull requests, do not cut branches for review, and do not gate merges on an orchestrator or reviewer reading the diff. The loop is: make a change, run it against something real, look at the result, push to `main`, and let the next experiment catch what is wrong. Fast cycles of testing against reality improve this codebase much faster than waiting to merge pristine PRs.
- **Coordinate concurrent edits with git, not PRs.** Use a separate git worktree only when several agents are writing at once to keep working trees from colliding, then rebase onto `main` and push directly as soon as your piece runs—no review step, no PR.
- **Nothing here is precious.** Rewrite, rename, or delete code that is in your way, including code the other person wrote. Git keeps the past.
- **A tool is a plain function** with explicit inputs (including random keys or latents) and outputs. Write the simplest thing that works; skip configuration layers and defensive code.
- **Check against something real** before you rely on a tool: an existing code, an analytic result, or the data. Say in `docs/` what it was checked against and how well it agreed. That is the only quality bar.
- **Tests are useful, never required.** A failing or missing test does not block a push.

## Layout

- `src/narcissus/` holds the tools, one module each, in one subpackage per stage of the forward model: `contracts` (data formats), `cosmology` (power spectra), `fields` (shells, lensing, alignments, baryons, CMB lensing, transforms), `galaxies` (positions, properties, shapes), `survey` (observing conditions, selection, transfer emulator, and the survey-specific loaders in `survey/surveys/`), `images` (PSF, injection sampling, rendering, injection, coaddition), `measure` (measurement adapters, matching, blending), `redshift` (calibration, clustering redshifts, photo-z) and `fullshape` (3D clustering). Put a new tool in the stage it belongs to and add it to that subpackage's `__init__.py`, which lists its public names and loads them on first use. `docs/design.md` has the full table.
- `docs/` is the documentation: `index.md` is the map, `tools/` has one page per tool, `api/` has the reference generated from docstrings (one page per subpackage), `benchmarks.md` has the comparison against GLASS and the acknowledgements, `studies/` has the worked analyses that use several tools together, `figures/` the plots. Every tool page has the same four parts: what it does, usage, validation, limitations. Keep pages short (a tool page is 300 to 600 words with at most one figure); numbers carry their units and the command that produced them.
- Write `README.md` and `docs/` to the [Google developer documentation style guide](https://developers.google.com/style): second person, active voice, present tense, US spelling, serial commas, short sentences. Give every sentence a real actor as its subject: "you" for what the reader does, "we" for what the authors did or chose, or a named piece of code for what that code does when it runs. An abstraction, a quantity, or a data format doesn't act: `contracts` defines formats (it doesn't hold fields), and `theory.shell_cls` computes spectra (cosmology doesn't).
- `validation/` holds everything that proves the tools work: the validation, benchmark, plotting, and study scripts (`validation/README.md` indexes them), cluster launchers in `validation/slurm/`, tracked result files cited by `docs/` or read by scripts in `validation/results/`, data-staging scripts in `validation/staging/`, and upstream-bug reproductions in `validation/upstream/`.
- `docs/assets/` holds the header image, the design diagram, and `narcissus.mplstyle`. Every figure uses that style. `make_design.py` draws the diagram from `design.toml`: to change the diagram, edit that file, never the SVG.

Licence: GPL-3.0-or-later (the spherical harmonic transforms use `ducc0`, which is GPL).
