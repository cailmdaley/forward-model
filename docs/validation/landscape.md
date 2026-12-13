# Against the field

Each stage of the toolbox measured against the established codes that do the same job: accuracy against a common reference, wall time and peak memory on the same hardware and problem, and what each code can and cannot do.
Every page reports where `narcissus` loses beside where it wins, and the numbers behind it are in `results/landscape/`.

| Stage | Codes compared | Headline | Page |
|---|---|---|---|
| Matter shells from particles | JaxPM, `pmwd`, DISCO-DJ, `jax-fli`, FastPM, GLASS | `narcissus` paints a full-sky 20-shell lightcone to $z = 1.42$ at `nside` 2048 from $512^3$ particles in 24 s on one A100, 22 times faster than `jax-fli` where both run, and differentiates the largest box on one GPU; DISCO-DJ's integrator is more accurate at 10 steps and `pmwd`'s gradient is 1.5 times faster at $256^3$. | [Particle lightcones](landscape/beyond-lognormal.md) |
