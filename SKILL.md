---
name: benchmantic
description: Turns a simulation benchmark's source code into a machine-readable description (JSON-LD -- parameters, configurations, metrics, units, inferred by an LLM and reviewed by a person), a container-ready Snakemake workflow, and optionally a benchmark catalog repository on GitHub. Supports DuMux, OpenFOAM and FEniCSx (others via an LLM-written software description). Use when a user wants a benchmark.jsonld from code, to verify or review such a description, to add another software implementation of an existing benchmark, to tackle a benchmark or software benchmantic has not seen before or a run that fails on one, to build its Snakefile, or to create a benchmark repository like Simulation-Benchmarks/rotating-cylinders.
license: MIT
compatibility: Python 3.10+ (pip install -r requirements.txt). An LLM -- an API key (Groq, Claude, OpenAI) or the claude-code/codex CLIs -- unless the implementation's reviewed answers are stored with it. The review needs a terminal unless --skip-review. Running the workflow needs Snakemake and Apptainer/Docker; create_benchmark_repo.py needs reuse, and gh for --github.
metadata:
  repository: https://github.com/Simulation-Benchmarks/benchmantic
  maintainer: Simulation-Benchmarks
---

# benchmantic

The README is the reference; this is the short version for running it.

## Run it

```bash
pip install -r requirements.txt
python3 workflow.py --config <run config>                 # describe -> show -> verify; exit code = verification
python3 create_benchmark_repo.py --config <run config>    # the benchmark repository (pip install reuse)
```

A run config needs `implementation` (a folder or a GitHub/GitLab link), `software`
and `container`; `examples/taylor-couette-flow/benchmantic.yaml` is a complete one
that runs without an LLM. Outputs land in `outputs/<software-name>/`
(`*_benchmark.jsonld`, `*_dataset.jsonld`, `*_mapping.json`, `Snakefile`, `review.xlsx`, `description.md`).

## A new benchmark or software

Work through this in order. Before step 2, read "Known problems" below: most new
cases meet several of them.

1. **Look at the repository first.** Which folders are implementations? Is there
   already a description (`benchmark/<version>/*.json`)? Which one do the CI and the
   RoHub workflow run? Where are the inputs of one configuration, and which file
   writes `solution_metrics.json`?
2. **Write one run config per software**, starting from the closest example. For a
   folder of an existing benchmark repository with a `run_benchmark.py`, the link to
   it as `implementation:` is enough: the rest is read from the repository.
   - `examples/taylor-couette-flow/`: one code with its own input files, no
     description yet;
   - `examples/plate-with-hole/`: several codes in an existing repository.

   For a software without a file in `software_descriptions/`, name it only: the LLM
   writes the description. Write `software_description:` yourself if that fails.
3. **Run** `python3 workflow.py --config <run config> --platform`. Start with the
   software whose metric names match the description: the first one prepared writes
   the general metadata.
4. **Check the output, not only the exit code**: number of parameters, metrics and
   configurations as expected; no `warning:` line left unexplained; every
   expression in `*_mapping.json` plausible.
5. **Have a person review it**: in a terminal the review page opens by itself at the
   end; later, `python3 review_table.py open outputs/<software>`.
   Do not confirm answers for them. Say which ones you are unsure of.
6. **Bring it into the repository**: `python3 prepare_repository.py outputs/<software>
   --repository <clone or URL> --branch <name>`; for each further software add `--base
   <the previous branch>`, and `--pr` for the last, if the person wants the pull
   request opened. Read the diff, above all of `.github/workflows/`.
7. **Prove it with one real run** on the coarsest configurations: the run's RO-Crate
   must be valid and hold the files under `metadata/`.
8. **Write down what was new**: see "Adding a problem".

If a step fails, first find out whose problem it is. Run the untouched repository:
if that fails too, it is not a metadata problem; report it separately.

## Known problems

**Reading the implementation**

- *No configurations or inputs are found.* The parameter files are not in the
  repository, because a script writes them at run time. benchmantic does this itself
  for a `run_benchmark.py` that uses semantic-benchmark (`metadata/catalog.py`). -> For
  another script, write them the same way first. Parameter files in old commits or
  RO-Crates may not match the current description: compare before using them.
- *"simulation code: none, only the workflow that runs it".* The folder of the benchmark
  repository does not hold the code (it is in the container or another repository).
  The method, solver and settings are then guesses. -> Ask the person where the code is
  and set `source_code:`; without it, tell them which fields could not be checked.
- *"No metrics found in ...".* The code writes the names in a form benchmantic does
  not read. It reads JSON keys in C++ strings, a dict given to `json.dump` in Python,
  and Julia fields with `json = (name = "...",)`. -> Check `metrics.files` in the
  software description; for a new form, extend `metadata/metrics.py` and add a test.
- *"the reference benchmark's metric(s) X are not written by this implementation".*
  The code uses another name, often a typo (`numer_of_dofs`). -> Report it to the
  repository's authors; do not rename it silently in the metadata. Prepare another
  software first, so that the wrong name does not reach the general metadata.

**Using an existing description (`reference:`)**

- *A version has several descriptions (minimal, full).* -> Use the one whose results
  are published, i.e. the one the RoHub workflow names.
- *Descriptions of parameters or metrics are empty or "Taken from the reference
  benchmark."; the cited paper is only "Publication".* The reference does not have
  them. -> Fill them in the review from the repository's documentation.
- *The MaRDI links are missing.* The reference has none and the portal was not
  reachable. -> Set `research-problem-id`, `math-model-id` and their labels in the run
  config.

**What to write in the platform fields**

- *Ideal values that are not 0* (a force, a displacement, a maximum stress). ->
  Compute them from the reference solution, then compare value and sign with a real
  run.
- *The same metric is computed differently by each software* (quadrature or nodal
  average, vector or component). -> Say so in each software's `settings`; keep the
  general formula as the benchmark defines it.
- *A software runs only some configurations* (one cell type, one degree). -> Say
  which in its `settings`.
- *The solver is not set in the input.* -> Look up the default in the software's
  source at the version used; if you cannot, write "default (not set in the input)".
  Do not guess a name.
- *There is no container.* `container` is required. -> Write
  `none (conda environment)`.
- *A tag is cut in two in the dashboard.* It splits tags at commas. -> Tags are at most
  three words, without commas or brackets; details go into `tag_meanings`.
- *The geometry picture is not the right one.* -> Name your own in the run config
  (`geometry:` with `picture:`); it is always used. To change the drawing benchmantic
  made, edit `geometry_drawing` in the review.
- *A "-" is shown as a unit.* -> Leave the unit of a dimensionless quantity empty.

**Lookups and the LLM**

- *The TIB, Wikipedia or MaRDI lookup could not connect.* The run goes on without
  it. -> Later, with a connection:
  `python3 platform_metadata.py lookup <dataset file> --repository <clone>`.
- *`claude-code`: not signed in, or no key.* -> Sign in (`claude` once), or use another
  `llm_provider`. If you answer in the LLM's place, tell the person: these answers
  are unreviewed.

**Repository and RoHub**

- *The metadata files are missing in the RO-Crate.* The installed semantic-benchmark
  does not know `metadata-files`. -> Use a version that does, in `requirements.txt`
  and in every environment file the run script runs in (`conda run -n <env>` does
  not see packages installed elsewhere).
- *A second software proposes other values for the benchmark's fields.* -> The values in
  the repository stay; they are compared by meaning, so read only the differences listed.
  What is true for one software goes into its own fields (`configurations_run`,
  `settings`), never into the benchmark's.
- *The push or pull request is refused.* -> Check write access before starting;
  otherwise hand over a patch. A pull request from a fork cannot upload to RoHub: it
  has no access to the secrets.

### Adding a problem

When you solve a problem that is not listed, add it above, under its heading:

    - *What you see: the message or the wrong result.* The cause, in one sentence.
      -> What to do, with the command or file.

Only add what you have seen and solved, in general terms: name a benchmark or a
software only as an example. If the solution is a change in benchmantic itself, make
that change with a test, and list the problem only if people can still meet it. Change
or remove an entry that is no longer true. Show the person the new entry before
committing it.

## Unattended runs (CI, scripts)

- Pass `scenario-params` (the inputs that differ between configurations) and
  `skip-review: true`, or the run waits at a prompt.
- Pass `outputs` (e.g. `standard`) or the module's last choice is reused.
- The LLM key comes from `LLM_API_KEY` or the provider's variable (`GROQ_API_KEY`,
  `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`); without one and without stored answers
  the run stops with a message. Never put a key into a run config.
- Treat a failing `verify_description.py` (non-zero exit of `workflow.py`) as a hard
  failure: don't publish that description.

## Stored answers

The reviewed LLM answers sit next to the implementation
(`.parameter_metadata_cache.json`, `.metric_metadata_cache.json`) and are reused:
the same answers every run, no LLM call for them. `--clear-cache` asks again. To fix
one answer, edit the file and run again without `--clear-cache`. Answers given with
`skip-review` are unreviewed; review them before committing them.

## A benchmark repository

`create_benchmark_repo.py --config <run config> [--org ACCOUNT] [--github] [--watch]`
reads the config's `repository:` block (`name`, `title`, `summary`, `documentation`,
`container` -- the Dockerfile's folder or a link to it -- `authors`, `keywords`) and
fills in `repository_template/`. `--github` creates (or updates, with one new commit)
`ACCOUNT/name` via `gh` -- the token needs the `repo` and `workflow` scopes;
`--watch` waits for its Actions. The repository includes the RoHub workflow and notebook of rotating-cylinders; the weekly run uploads to the development RoHub, manual runs too unless `rohub_production: true`. `--rohub` sets RoHub up: from `ROHUB_DEV_USERNAME`/`ROHUB_DEV_PASSWORD` (and `ROHUB_PROD_*`) in the environment it finds or creates the benchmark's research object (or uses `rohub_dev_identifier`/`rohub_prod_identifier`), stores the logins and the identifiers in the new repository (secrets `ROHUB_DEV_*`, variables `ROHUB_DEV_BENCHMARK_IDENTIFIER`/`ROHUB_PROD_BENCHMARK_IDENTIFIER`) and starts its RoHub Integration CI. The GitHub Actions workflow
`create-benchmark-repo.yml` does all of it (secrets `BENCHMARK_REPO_TOKEN`,
`LLM_API_KEY`, `ROHUB_DEV_USERNAME`, `ROHUB_DEV_PASSWORD`). Name repositories after the benchmark's title in its source list,
e.g. `taylor-couette-flow` for "Taylor-Couette Flow" in the DuMux list.

## Edge cases

- **OpenFOAM template cases** (placeholders like `{omega}`) have no values of their
  own: they need a reference description (`reference:`), found automatically in a
  catalog repository.
- **"Not used by any input"** for a reference parameter: that implementation ignores
  it (OpenFOAM rotating-cylinders keeps the outer cylinder fixed) -- fine while every
  configuration uses the value the software has built in.
- **`snakefile-only`** skips the LLM, so parameters have no units and keep their
  software names; check `parameters.json` keys against `run_benchmark.py`.
- **Rate limits**: set `--inference-tpm-budget` well below the account's limit. A
  model's exhausted daily quota switches to another model of the same key, unless
  `--no-model-fallback`.
- **A git URL**: `workflow.py` keeps the clone, with its stored answers, in
  `.benchmantic_repo_cache/`; `describe_benchmark.py` alone deletes it after the run
  unless `--keep-clone` is given.
- **Plain-text prompts instead of the full-screen view**: the full-screen view needs
  a real terminal (stdin and stdout a TTY) and `curses`.

## License

MIT (see `LICENSES/MIT.txt`); the example's DuMux sources are GPL-3.0-or-later.
