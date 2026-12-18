# Notes for whoever continues this project (people or AI agents)

Read these before you start, so you don't repeat our mistakes.

| File | What is in it |
|---|---|
| [EXPERIMENTS.md](EXPERIMENTS.md) | what we tried, with numbers: what worked, what did not, and the pitfalls we fell into |
| [DESIGN-CHOICES.md](DESIGN-CHOICES.md) | why the method looks the way it does: the reasons behind each part |
| [NEXT-STEPS.md](NEXT-STEPS.md) | the most promising directions, and open questions |
| [../REPORT.md](../REPORT.md) | the full write-up: simulator, method, results, limits |
| [../ARCHITECTURE-DETAILS.md](../ARCHITECTURE-DETAILS.md) | the network part by part, and the loss |
| [../benchmark/README.md](../benchmark/README.md) | how to compare a new method fairly against ours |

## Working rules that saved us (keep them)
- **Never tune on test scenes.** Scenes are made from seeds. Ranges we used: tuning / validation from 2,010,000; calibration of the stopping rule 2,600,000-2,601,023; final scoring 2,030,000+ (128 px) and 2,841,500+ (256 px), **both now used once and spent**; never-used test seeds 3,000,000+; the public benchmark set 4,000,000+. A new final score needs a new, untouched seed range, chosen before looking.
- **Fix the decision rule before you look at the result** (we wrote ours down with a time stamp).
- **Matched controls, several random starts, report n and the spread.** Many of our differences of 5-10 % were within the spread of a second random start.
- **Small models first.** Run a size ladder (e.g. 0.06 / 0.2 / 0.9 M parameters) for minutes before any long run. If all sizes give the same result, look for a bug in the pipeline, not for a bigger model.
- **A good simulated score is not enough.** Check on real images (against held-out images of the same series) early, not at the end.
- **Nothing is averaged, filtered, cut or dropped before the network** (our design decision; the raw images can be rebuilt from what the network gets).
