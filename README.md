# benchmantic

benchmantic reads the source code of a simulation benchmark and writes a
machine-readable description of it (JSON-LD: parameters, configurations,
metrics, with units), a Snakemake workflow that runs it in a container, and,
if you like, a whole benchmark repository like
[rotating-cylinders](https://github.com/Simulation-Benchmarks/rotating-cylinders)
-- on GitHub, with its CI.

An LLM works out what each input and output means (name, unit, quantity kind);
you review its answers once, at the end, in one set of editable tables, and they
are stored, so a benchmark is described the
same way every time.

```
implementation (folder or GitHub/GitLab link)
   │
   ├─ workflow.py ──────────── describe ─▶ outputs/<software>/
   │                           verify       <name>_benchmark.jsonld   the description
   │                                        <name>_dataset.jsonld     authors, license, dependencies
   │                                        <name>_mapping.json       parameters -> software inputs
   │                                        Snakefile                 runs every configuration
   │                                        review.xlsx               the review (also in the browser)
   │                                        description.md            the description as tables (read only)
   │
   └─ create_benchmark_repo.py ──────────▶ a benchmark repository (optionally on GitHub)
```

## Install

```bash
git clone https://github.com/Simulation-Benchmarks/benchmantic.git
cd benchmantic
pip install -r requirements.txt     # openai, pyyaml, rdflib, semantic-benchmark
pip install reuse                   # for create_benchmark_repo.py
pip install roc-validator           # optional: RO-Crate 1.1 check of the description
```

Python 3.10 or newer. Running the generated workflow needs Snakemake and
Apptainer (or Docker).

## Quick start

Try the example -- Taylor-Couette flow (rotating cylinders) with DuMux, from the
[DuMux benchmark list](https://dumux.org/docs/doxygen/master/benchmarks.html):

```bash
python3 workflow.py --config examples/taylor-couette-flow/benchmantic.yaml
python3 create_benchmark_repo.py --config examples/taylor-couette-flow/benchmantic.yaml
```

The first command writes `outputs/dumux/` and checks the description; the
second writes the repository to `outputs/repositories/taylor-couette-flow/`.
The example's reviewed LLM answers are stored with it, so this needs no LLM key.

**An implementation in an existing benchmark repository** (one with a description under
`benchmark/<version>/` and a `run_benchmark.py`, like
[linear-elastic-plate-with-hole](https://github.com/Simulation-Benchmarks/linear-elastic-plate-with-hole))
needs only its link -- no local copy, no other setting:

```bash
python3 workflow.py https://github.com/Simulation-Benchmarks/linear-elastic-plate-with-hole/tree/main/fenics --platform
python3 review_table.py open outputs/fenics
python3 prepare_repository.py outputs/fenics --branch \
    --repository https://github.com/Simulation-Benchmarks/linear-elastic-plate-with-hole
```

benchmantic keeps a clone in `.benchmantic_repo_cache/`, writes the parameter files the
way `run_benchmark.py` does, and reads the software's name, version and authors from
`provenance/profiles/`, the container from the `Snakefile` and the MaRDI links from the
description ([`metadata/catalog.py`](metadata/catalog.py)). What you set in a run config
wins.

benchmantic says at the start what it found, and at the end what to run next:

| The input | Description | Metadata from the code |
|---|---|---|
| source code, no description | written from the code (a new benchmark) | yes |
| a benchmark repository's folder with the simulation's code | kept as it is | yes |
| a benchmark repository's folder with only the workflow (e.g. `rotating-cylinders/dumux`) | kept as it is | only with `source_code:` |

`source_code:` (or `--source-code`) names the simulation's code, a folder or a link, when
it is somewhere else: the LLM then reads it for the method, solver and settings.

[`examples/plate-with-hole/`](examples/plate-with-hole/) has run configs for four codes.

For your own benchmark, write a run config:

```yaml
implementation: /path/to/your/benchmark   # a folder, or a GitHub/GitLab link
software: DuMux                           # the simulation software
container: registry.example.org/my-benchmark:1.0   # the image it runs in
```

and run `python3 workflow.py --config my-benchmark.yaml`. benchmantic shows
the inputs it found and asks which ones differ between configurations, and
asks the LLM what they mean. Then you review everything once:
see [The review](#the-review).

## The review

A run asks only two things on the way (which inputs differ between
configurations, and which files to write); everything the LLM answered is
reviewed once, at the end: one table each for the parameters (name, unit,
quantity kind, type, description), the metrics (with the formula and ideal
value the platform shows), the parameter mapping (with what each expression
gives in every configuration), the MaRDI research problem and model, and --
with `--platform` -- the benchmark's and each software's platform fields.
`*` marks a required field or column; **Check** shows how sure the LLM was
(⚠ below `review_below_confidence`; red: required and still empty). Two ways, the same tables:

```bash
# in the browser: a page served from this computer only; edit, then Save.
# Closing the page (or its Done button) ends the command.
python3 review_table.py open outputs/dumux
# in Excel or Numbers: workflow.py has written outputs/dumux/review.xlsx
python3 review_table.py apply outputs/dumux/review.xlsx
```

Each edit goes where benchmantic keeps that answer (the stored LLM answers
next to the implementation, the dataset file's platform fields), and the JSON
files, the mapping and the Snakefile are rebuilt from them -- no LLM call. A
renamed parameter is renamed everywhere. Saving never asks the LLM: it uses
the stored answers (a `clear-cache` in the run config is ignored for it), and
stops with a message if one is missing. Edits that do not fit (a quantity kind
that is not one, `4D` for the dimension) are reported and left out; the tables
then show the result. Corrections are remembered for other benchmarks, as
before.

## Into an existing benchmark repository

For a benchmark repository that already exists (with its own Snakefiles and
CI, like rotating-cylinders), benchmantic prepares the files to copy instead
of a new repository -- and changes nothing in it:

```bash
# on a new branch of the repository, made from main, with the changes committed:
python3 prepare_repository.py outputs/dumux --repository ../rotating-cylinders --branch
# (--branch NAME to name it, --base to start elsewhere, --push to push it too,
#  default name benchmantic/<software>-<date>-<time>;
#  --pr to push and open a draft pull request, so the workflows that only run
#  for main run on it; it also lists how each workflow runs for the branch.
#  Several software in one pull request: --base <the previous branch> for each
#  further one, --pr only for the last)

# If the repository already has general metadata (benchmark/<version>/<name>_metadata.jsonld),
# only this software's part is added and general fields empty there are filled. What is
# there stays: --on-conflict ask asks for each field with a different value, or takes your own; new takes
# this run's. The LLM of the run compares the values by meaning, so the same in other words is no
# difference; you see what really differs (--compare text: no LLM).

# or only the files, each at its path in the repository, and COPY.md:
python3 prepare_repository.py outputs/dumux --repository ../rotating-cylinders
```

- with a reference (the software was mapped onto an existing description):
  no new description and no new version -- the existing description stays the
  benchmark's, CI keeps reading it, and the mapping goes into the software's
  folder (`dumux/<name>_mapping.json`);
- without one (a new benchmark problem, or a changed configuration):
  `benchmark/<version>/<name>_benchmark.jsonld`, the description, in the
  existing version whose definition (configurations, parameters, units,
  values) it matches. A benchmark version names that definition; new metadata,
  CI or images are repository releases (CHANGELOG), not a new version. Only a
  changed definition is a new version: then it stops, lists the differences,
  and needs `--version`. A copy of the same benchmark under another version is
  listed for removal;
- `benchmark/<version>/<name>_metadata.jsonld`: the general metadata (benchmark
  fields, authors, license), with `implementationFiles` naming each software's file;
- `<software>/<name>_<software>_metadata.jsonld` (e.g.
  `dumux/rotating_cylinders_dumux_metadata.jsonld`): that
  software's metadata (method, solver, environment, dependencies). Fields
  already in the repository (other software, values filled in there) are kept;
- every file that names the description CI uses now (workflows, README, ...),
  rewritten to name the new one;
- `REUSE.toml`, if it does not license the new files yet.

COPY.md is short: the commands to copy and commit, one line per file, the
files to delete, lines to edit by hand, and a check that the old and new
descriptions have the same configurations, parameters and units -- which the
repository's run scripts read by name; then nothing else needs to change.

## The run config

The same keys work for every simulation software
([`examples/run-config-template.yaml`](examples/run-config-template.yaml) explains each one):

| Key | Meaning |
|---|---|
| `implementation` | your code: a folder or file, a git URL, or a link to a folder or file in a repository (required) |
| `software` | the simulation software, e.g. `DuMux` (default: the LLM works it out) |
| `container` | the container image the simulation runs in (required) |
| `reference` | an existing description of the same benchmark to map onto; `none` for none (default: looked for) |
| `llm_provider`, `llm_model` | which LLM -- see below |
| `review_below_confidence` | the review marks answers less sure than this with ⚠ (default 0.7) |
| `verbose` | show more detail while running |
| `software_description` | your own description of the software (see below) |

Every command-line option also works as a key, by its name
(`python3 describe_benchmark.py --help` lists them), e.g. `scenario-params`
(the inputs that differ between configurations) and `skip-review` (no
questions: for runs without a terminal). A value on the command line wins over the file.

## The LLM

| `llm_provider` | Key | Default model |
|---|---|---|
| `groq` | `GROQ_API_KEY` ([free tier](https://console.groq.com/keys)) | `openai/gpt-oss-120b` |
| `claude` | `ANTHROPIC_API_KEY` | `claude-sonnet-5-5` |
| `openai` | `OPENAI_API_KEY` | `gpt-4o` |
| `claude-code` | none: your Claude plan, through [Claude Code](https://code.claude.com/docs/en/setup) | `sonnet` |
| `codex` | none: your ChatGPT plan, through [Codex](https://developers.openai.com/codex/quickstart) | Codex's default |

The key comes from `LLM_API_KEY` or the variable above, `--llm-api-key`, or
is asked for -- never from the run config, which gets shared. Without
`llm_provider`, the first LLM whose key is set is used.

- **Review.** Nothing is asked while the run works: every answer is in
  the review at the end (see [The review](#the-review)).
- **Stored answers.** The answers are saved next to the implementation
  (`.parameter_metadata_cache.json`, `.metric_metadata_cache.json`) and reused;
  `--clear-cache` asks again. The review is the way to change them.
- **Corrections** you make are remembered and shown to the LLM for similar
  inputs of other benchmarks.
- **Limits.** Requests are batched under a tokens-per-minute budget
  (`--inference-batch-size`, `--inference-tpm-budget`); when a model's daily
  quota runs out, another model of the same key is tried
  (`--no-model-fallback` stops instead).

## Supported software

benchmantic holds no code for any particular software. A short *software
description* (`software_descriptions/<name>.yaml`) says which files make up an
implementation, where its configurations, inputs and results are, and how one
configuration is run; [`software/template.yaml`](software/template.yaml)
documents every key. Three come with benchmantic:

| Software | Recognised by | Inputs | Metrics |
|---|---|---|---|
| DuMux | `main.cc` + `problem.hh` | `params.input` entries, with their `getParam<T>()` call sites | JSON keys written in `main.cc` |
| OpenFOAM | a case with `system/controlDict`, or a zip with one | dictionary entries; template placeholders `{name}` | keys of the dict a Python script writes to `solution_metrics.json` |
| FEniCSx | the script or notebook the link points at | numbers in the code (`r = 0.05`) | values of the code's variables when it ends (`max(C_D)`) |

For any other software the LLM writes the description from your repository,
tries it, and corrects it until benchmantic can read the implementation with
it; it is saved as `.benchmantic_software.yaml` next to the implementation
(and, if you agree, in `software_descriptions/`). Write the part you know
yourself with `software_description: my-code.yaml` -- the LLM fills in the rest.

Configurations can also be one parameter file each (e.g. `parameters_05.json`:
`cases.files` in the description).

## Parameter names across software

Parameters get software-neutral names (`angular_velocity_inner_cylinder`), and
`<name>_mapping.json` links them to the software's own inputs. When a
*reference* description of the same benchmark exists -- `reference:` in the run
config, a description in the repository (e.g.
`benchmark/1.0.0/minimal-configurations.json`), or benchmantic's own output for
another software -- the LLM maps the software's inputs onto the reference's
parameters, as one expression per input, which you review:

| Input | Expression |
|---|---|
| DuMux `Grid.Cells0` | `{cells_radial // 2} {cells_radial // 2}` |
| DuMux `Grid.Radial0` | `{inner_radius} {(inner_radius + outer_radius) / 2} {outer_radius}` |
| OpenFOAM `geom/ntheta` | `{cells_angular // 4}` |

The expressions are checked against every configuration, and a unit mismatch
(degrees vs radians) is flagged. So describing DuMux first and OpenFOAM second
gives both the same parameters. `--parameter-names software` keeps the
software's own names instead.

The research problem and mathematical model a benchmark is linked to are
looked up on the [MaRDI portal](https://portal.mardi4nfdi.de)
(`--no-mardi-lookup` to skip; `--research-problem-id`, `--math-model-id` to set
them).

## What it writes

`--outputs` (or the choice benchmantic offers on the first run) picks the files:

| Preset | Description + review | Dataset | Snakefile |
|---|:-:|:-:|:-:|
| `standard` (default) | ✓ | ✓ | ✓ |
| `snakefile` | ✓ | | ✓ |
| `dataset` | ✓ | ✓ | |
| `description-only` | ✓ | | |
| `snakefile-only` | | | ✓ (no LLM; parameters keep their software names and no units) |

`workflow.py` then renders the description as Markdown (`show_description.py`
-> `description.md`) and checks it (`verify_description.py`: the SHACL shapes of
[semantic-benchmark](https://pypi.org/project/semantic-benchmark/), then
loading it with its `BenchmarkLoader`); its exit code is the check's, so it can
gate CI. The Snakefile reads each configuration's `parameters.json` (as the
catalog's `run_benchmark.py` writes it) and runs the simulation in the
container; set `BENCHMARK_CONTAINER` to a local `.sif` to use that instead of
the published image.

## For the model validation platform

**In one step**, `workflow.py --config <run config> --platform` does, in this
order: the platform fields from the run; the benchmark fields the benchmark
repository's **general metadata already has** -- kept as they are, so nothing
there is proposed or looked up again (the checkout is found next to benchmantic
by the repository's address, or give `repository: {path: ...}` in the run
config; else the clone benchmantic keeps of a linked repository is used); the LLM's proposals for what is still empty; the lookup (geometry
picture, tags' terms) for what is still empty; then **the review opens in your
browser** (Save, then close the page; `--no-review-page` to skip; never in CI).

`workflow.py --platform` (or `platform: true` in the run config) also adds to
`<name>_dataset.jsonld` what the model validation platform
([benchmark-dashboard](https://github.com/Simulation-Benchmarks/benchmark-dashboard))
shows beyond the description -- tags, reference solution, boundary conditions,
model and numerical parameters, metric formulas, and per software its method,
solver and environment. It is one property of the dataset's root entity,
`platformMetadata`, a JSON value (`"@type": "@json"`), so the description and
the rest of the crate are unchanged.
[`metadata/platform_schema.yaml`](metadata/platform_schema.yaml) lists every
field and where it comes from:

| Source | Filled by | On regeneration |
|---|---|---|
| `description`, `dataset`, `config` | benchmantic, from its own outputs and the run config | refreshed |
| `llm`, `human` | the LLM or the author; `‹placeholder›` until then | kept |
| `run` | CI, in each run's RO-Crate (never here) | -- |

Running benchmantic again rewrites the dataset file; `workflow.py` keeps the
platform fields filled in before (from `outputs/<software>/`, or
`--platform-previous` for the copy in the benchmark repository).

```bash
python3 platform_metadata.py generate outputs/dumux/<name>_benchmark.jsonld --config run.yaml
# another software of the same benchmark goes into the same dataset file:
python3 platform_metadata.py generate outputs/openfoam/<name>_benchmark.jsonld \
    --config openfoam.yaml --dataset benchmark/1.0.0/<name>_dataset.jsonld
# CI: complete, and still matching the description?
python3 platform_metadata.py check benchmark/1.0.0/<name>_dataset.jsonld \
    --benchmark benchmark/1.0.0/<name>_benchmark.jsonld --strict
```

**Filling it in.** `workflow.py --platform` lets the LLM propose every
placeholder it can, from the code and the description, in one request (the
same LLM and key as for the parameters; `--no-platform-ai` to skip). Only what
it cannot know stays for you: the DOI and the geometry figure (`ai: false` in
the schema). Its proposals are in the review, with how sure it was. Later,
`platform_metadata.py ai <dataset file> --implementation <folder>` asks the LLM
again for what is still empty. Proposals and what you reviewed are remembered
(`_ai`, `_reviewed` in the block) and kept when benchmantic runs again. A web page does the
same through two commands: `form` prints every field as JSON (label, type,
choices, value, whether it may be edited and still needs a value), and
`apply <dataset file> answers.json` writes back `{"benchmark.vv_type":
"verification", ...}`, rejecting what does not fit the schema.

Well-known problems are documented elsewhere, so after the LLM,
`workflow.py --platform` also looks two things up (`--no-platform-lookup` to
skip; [`metadata/lookup.py`](metadata/lookup.py)):

* **the geometry picture**, from the best source that has one:
  1. the **benchmark repository**: a picture its README or documentation shows
     (or one in `docs/`, `figures/`, ...) that looks like a sketch of the
     set-up -- not logos, badges or result plots. A local checkout is read
     (`--repository`, or the one the implementation is in), else the
     repository on GitHub. Its license is the repository's.
  2. the **cited paper** (the DOI in the code's doc comment, or `--doi`): a
     figure of the set-up, cut out of an open-access copy, **only if that copy
     is under an open license** (CC BY, CC BY-SA, CC0; never NC/ND or a
     publisher's own license). Crossref gives the license and the citation,
     Unpaywall the open copy: set `UNPAYWALL_EMAIL` to your e-mail. Needs
     PyMuPDF (`pip install pymupdf`).
  3. **a drawing made from the metadata**: the LLM writes a small drawing
     description -- shapes, dimensions, labels, in the benchmark's own units --
     from the description, `domain_quantities` and the code that builds the
     mesh (`params.input`, `.geo`, `blockMeshDict`, ...); benchmantic checks it
     (every label must be something the metadata names, every labelled length
     must match the metadata's value within 2 %) and draws the SVG itself
     ([`metadata/drawing.py`](metadata/drawing.py)). Not an image from a
     generative model. The description is kept in `geometry_drawing`: edit it
     in the review and redraw with `lookup --sources drawing --refresh`.
     It comes before Wikipedia: it shows this benchmark's own domain, in its
     dimension (a 2D problem gets a 2D drawing). The review says which sizes
     were checked against the metadata.
  4. **Wikipedia**: the problem's article (from the title and the other
     names) and a free picture on Wikimedia Commons it shows. Only files on
     Commons, never logos or portraits; CC BY / BY-SA / CC0, and public domain
     only where it holds worldwide (not "PD-US", which may not hold in Germany).

  The chosen picture is **copied** next to the dataset file as
  `<name>_geometry.<ext>` (`geometry_figure`), with where it is from, its
  author, license and source page. `prepare_repository.py` puts it next to
  the general metadata (with a REUSE `.license` file) and lists it in every
  run profile's `metadata-files`, so each result's RO-Crate carries it and the
  dashboard shows it from there, with its credit -- nothing links to the
  source at view time. The caption is the picture's description, if empty.
* **the tags' terms**: every tag (verification/validation, research field,
  governing equations, regime, study type) and repository keyword is matched
  to a term of the [TIB Terminology Service](https://terminology.tib.eu)
  (vocabularies per kind of tag, best first: DFG subject areas for the
  research field, MaRDI's MathModDB for equations, PhySH and SWEET for
  regimes, ...). Its term, vocabulary, link and IRI go into the tag's row of
  `tag_meanings`, and its definition becomes the meaning if that is empty. A
  tag with no close term gets no link rather than a wrong one.

```bash
export UNPAYWALL_EMAIL=you@example.org        # for the cited paper's open copy
python3 platform_metadata.py lookup outputs/dumux/<name>_dataset.jsonld --repository ../rotating-cylinders
#   only some sources:           --sources paper,wikimedia     another paper: --doi 10.xxxx/yyyy
#   another article or picture:  --wikipedia "Taylor–Couette flow"  --image "File:<name>.svg"
#   replace earlier lookups:     --refresh      only one part: --no-geometry / --no-tags
```

Only empty fields are filled (`--refresh` also replaces earlier lookups, never
what you confirmed; a drawing of your own named in `geometry_figure` is never replaced). What was found is marked "⚠ check (…)" in the review until
you confirm it, and remembered under `_lookup`. Without a network connection
the lookup says so and leaves the fields as they are.

The software version, when the run config does not give it, is read from the
implementation's environment files without the LLM (`metadata/environment.py`:
Dockerfile, conda environment, requirements, `dune.module`, build scripts --
in its folder and the folders above it); the review shows the file and line.
The LLM gets the same files first, for what a pattern cannot read.

To add a field, add it to the schema; only a new kind of source value needs an
extractor in [`metadata/platform.py`](metadata/platform.py).

## A benchmark repository

`create_benchmark_repo.py` turns the outputs into a repository laid out like
[rotating-cylinders](https://github.com/Simulation-Benchmarks/rotating-cylinders):
README, CITATION.cff, codemeta.json, REUSE licensing,
`benchmark/<version>/minimal-configurations.json`, `<software>/Snakefile` and
`run_benchmark.py`, the container's folder, and GitHub Actions that build the
container, run every configuration and check its metrics. The files are
[`repository_template/`](repository_template/) with the benchmark filled in.
It reads the `repository:` block of the run config:

```yaml
repository:
  name: taylor-couette-flow            # the benchmark's title in the DuMux list
  title: Taylor-Couette Flow Benchmark
  summary: A benchmark for ...
  documentation: documentation.md      # becomes docs/benchmark-documentation.md
  container: container                 # the Dockerfile's folder (or a GitHub/GitLab link)
  authors: ["Given Family; ORCID; affiliation"]
  software_version: "3.9"              # recorded in the RO-Crate of every run
  software_url: https://dumux.org
  # creator: "Given Family; ORCID"     # default: the first author
  # organization: {name: ..., ror: ..., url: ...}  # default name: the first author's affiliation
```

The RO-Crate metadata of each run -- software, license, authors, who ran it --
goes into `provenance/profiles/main-rocrate-<software>.yml` and
`provenance/profiles/reporter-rocrate.yml`, which `run_benchmark.py` passes to
semantic-benchmark; edit them there when something changes.

```bash
python3 create_benchmark_repo.py --config my-benchmark.yaml --org Sarbani-Roy --github --rohub --watch
```

The repository also gets rotating-cylinders' RoHub integration: a workflow that
runs the benchmark every Friday and uploads each run to [RoHub](https://rohub.org),
and a notebook (`notebooks/RoCrate.ipynb`, on Binder) that fetches the runs from
RoHub and plots every metric. The weekly run uploads to the development RoHub,
a manual run to development by default (`rohub_production: true`: production).
`--rohub` sets this up: with the RoHub login in the environment
(`ROHUB_DEV_USERNAME`, `ROHUB_DEV_PASSWORD`; for production also
`ROHUB_PROD_USERNAME`, `ROHUB_PROD_PASSWORD`) it finds the benchmark's research
object -- the one of that login titled like the repository -- or creates it with
the benchmark description (research area: `rohub_research_area:`, else the one the
LLM chooses from RoHub's list for the benchmark, else the first of RoHub's areas
with "fluid", then "mechanical engineering", "mechanics", "engineering", "physics"
in its name), stores the login and the object's identifier in the new
repository (secrets `ROHUB_DEV_*`, variable `ROHUB_DEV_BENCHMARK_IDENTIFIER`, and the
same with `PROD`), and starts its RoHub Integration CI. To use an existing research
object instead, give its UUID as `rohub_dev_identifier:` (`rohub_prod_identifier:`)
in the `repository:` block.

`--github` creates the repository with the GitHub CLI (`gh`) and pushes it --
or adds a commit to it, if it exists; `--watch` waits for its Actions and fails
unless they pass.

## GitHub Actions

| Workflow | When | What |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | every push and pull request | tests and REUSE lint; the example described and turned into a repository |
| [`create-benchmark-repo.yml`](.github/workflows/create-benchmark-repo.yml) | Actions tab -> *Run workflow* | describes a benchmark (input: its run config), creates its repository in a GitHub account and waits for that repository's Actions |
| [`discover-benchmarks.yml`](.github/workflows/discover-benchmarks.yml) | Actions tab -> *Run workflow* (a weekly schedule is prepared, commented out) | compares the [DuMux benchmark list](https://dumux.org/docs/doxygen/master/benchmarks.html) with the repositories of the account and lists the entries without a repository and runs *Create benchmark repository* for each that has a run config `examples/<name>/benchmantic.yaml`; **for now** it lists them all but creates only *Taylor-Couette Flow* |

*Create benchmark repository* needs two repository secrets: `BENCHMARK_REPO_TOKEN`,
a personal access token of the target account (classic: scopes `repo` and
`workflow` -- the built-in token cannot create repositories), and
`LLM_API_KEY` (provider: the repository variable `LLM_PROVIDER`, default
`groq`). Its input *ask_llm* asks the LLM again for everything; otherwise only
for what has no stored answer -- everything, for a new benchmark. With *rohub*
ticked (the default) it also sets up RoHub, from the secrets `ROHUB_DEV_USERNAME`
and `ROHUB_DEV_PASSWORD` (and `ROHUB_PROD_*` for production), and waits for the
new repository's RoHub Integration CI as well.

Locally: `pip install -r requirements.txt pytest numpy httpx reuse`, then
`python -m pytest` and `reuse lint`.

## Layout

```
workflow.py              describe -> show -> verify, in one command
describe_benchmark.py    describe: the description, dataset, mapping and Snakefile
show_description.py      a description as Markdown tables
review_table.py          the review: tables in the browser or review.xlsx, applied to the JSON files
review_server.py, review_page.html   the browser review (a local page)
platform_metadata.py     the model validation platform's fields in the dataset file
metadata/environment.py  software versions from Dockerfiles, conda, requirements, dune.module
prepare_repository.py    the files to copy into an existing benchmark repository (+ COPY.md)
verify_description.py    checks a description against semantic-benchmark
create_benchmark_repo.py a benchmark repository from the outputs
discover_benchmarks.py   entries of the DuMux benchmark list without a repository yet
config.py                run configs
metadata/                reading the implementation, building the JSON-LD
ai/                      the LLM: prompts, requests, checks, review, stored answers
software/                reading any software from its description
software_descriptions/   DuMux, OpenFOAM, FEniCSx
snakefile/               writing the Snakefile
repository_template/     the files of a benchmark repository
examples/                Taylor-Couette flow with DuMux, and run-config-template.yaml
tests/
```

## License

MIT -- see [`LICENSES/MIT.txt`](LICENSES/MIT.txt). The example's DuMux sources
are GPL-3.0-or-later. Licensing follows [REUSE](https://reuse.software); run
`reuse lint` to check.
