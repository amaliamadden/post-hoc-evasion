# Post-Hoc Evasion: Can an Imperfect Monitor Remove Reward Hacking After Training?

Experiments comparing training-time gradient routing ([GRAFT](https://arxiv.org/abs/2610.17062)) with post-hoc interventions (rejection sampling, activation steering, and directional ablation) for removing reward hacking after RL using an imperfect monitor.

**Start here:** Read [`blogpost.md`](blogpost.md) for an accessible overview of the project, methods, and main findings.

## What's in this repository

- [`blogpost.md`](blogpost.md) — Blog-style summary explaining the project and results in simple terms.
- [`output/pdf/paper.pdf`](output/pdf/paper.pdf) — Paper (in progress), with full experimental protocols, statistical analyses, and mathematical details.
- [`paper/`](paper/) — LaTeX source, TikZ figures, and bibliography for the paper.
- [`output/figures/`](output/figures/) — Rendered PNG figures used in the blog post.
- [`braid-graft/`](braid-graft/) — Experiment scripts, Slurm batch files, and protocol configs run on the UCSB BRAID cluster.
- [`reports/`](reports/) — Verification and analysis scripts that audit rollouts and generate the tables and plot data.

## Not in this repository

- The upstream GRAFT codebase, available at [github.com/jnward/GRAFT](https://github.com/jnward/GRAFT).
