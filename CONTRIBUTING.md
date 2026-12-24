# Contributing

[README.md](README.md#development) has the setup and the checks. Forecasts
have to keep every rule in [docs/spec.md](docs/spec.md): run the hard cases
on any change to the solver, and update the spec in the same pull request
when a rule or a step changes.

## Commit messages

Commits follow [Conventional Commits](https://www.conventionalcommits.org):

```
type(scope): what changes, in the imperative (#pull request)

Why, and what a reader would see differently. Say so when forecasts change.

Co-authored-by: ...
```

- **Type:** `feat`, `fix`, `perf` (same rules, faster), `refactor`, `docs`,
  `test`, `build`, `chore` or `revert`.
- **Scope:** the part of the spec or the project it is about, from the list
  below. Leave it out when a commit covers many of them.
- **`!`** after the scope marks a change to what may be issued: a rule or
  the allowed shape of a split.

| Scope | Part |
| --- | --- |
| `bands` | bands, time splits and the split score |
| `neighbours` | the neighbour rule and high-ground splits |
| `splits` | straight lines and circles |
| `strips` | strips and rings where no other split holds |
| `solver` | several steps of the solve, or its options |
| `kernels` | the C code |
| `message` | the written message |
| `terrain` | ground below 1,000 ft, model terrain and QNH |
| `sources` | forecast and observation downloads |
| `zones` | the zones and the named points |
| `page` | the map page and its server |
| `events` | the past events |
| `hardcases` | the hard-case test set |

## AI help

Much of this code was written with AI coding tools, directed by
Nathan Faggian. Each commit says which tool wrote it:

- `Co-authored-by: Claude ...` for Anthropic's Claude, with the model;
- `Assisted-by: Google Antigravity` for Google's Antigravity, whose model
  wasn't recorded.

A commit with neither records no AI help. Credit any AI tool you use in the
same way, and name a model only when you know it.
