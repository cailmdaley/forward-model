# Working in this repository

This is a shared toolbox for forward-modeling a survey: lightcone mocks, survey systematics, image simulation, source injection, and the transfer function between them. Cail Daley and Calum Murray both work here, mostly through agents.

## How we work

- **Push straight to `main`.** No pull requests, no reviews, no branch protection, no release process. If it runs and you looked at the result, push it.
- **Nothing here is precious.** Rewrite, rename or delete code that is in your way, including code the other person wrote. Git keeps the past.
- **Scratch is welcome.** Half-finished explorations can live in the repo; put them under `scratch/<your-name>/` so nobody mistakes them for the toolbox.
- **A tool is a plain function** with explicit inputs (including random keys or latents) and outputs. Write the simplest thing that works; skip configuration layers and defensive code.
- **Check against something real** before you rely on a tool: an existing code, an analytic result, or the data. Say in `docs/` what it was checked against and how well it agreed. That is the only quality bar.
- **Tests are useful, never required.** A failing or missing test does not block a push.
- Use a separate git worktree only when several agents are writing at once; merge to `main` when your piece works.

## Layout

- `src/fwdmodel/` holds the tools (`sht`, `lognormal`, `lensing`, and more as they land). The package name is a placeholder.
- `docs/` holds one short page per tool with its validation and plots; `VALIDATION.md` is the head-to-head of the lightcone engine against GLASS.
- `benchmarks/`, `slurm/` hold the scripts that produced those numbers.

Licence: GPL-3.0-or-later (the spherical harmonic transforms use `ducc0`, which is GPL).
