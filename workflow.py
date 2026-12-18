#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""
workflow.py

The whole check in one command: describe_benchmark.py, then
show_description.py (description.md), then verify_description.py. Its exit code is
the verification's, so `workflow.py ... && publish` is safe in CI.

    python3 workflow.py --config my-benchmark.yaml

Takes every option of describe_benchmark.py, plus:

    --skip-show / --skip-check      leave out show_description / verify_description
    --show-output PATH              where show_description saves its tables
    --semantic-benchmark-src PATH   a semantic-benchmark clone to verify against
    --platform                      also add what the model validation platform shows
                                    to <name>_dataset.jsonld (platform_metadata.py)
    --no-platform-ai                with --platform: do not let the LLM propose the fields
    --no-platform-lookup            with --platform: do not look up the geometry picture
                                    (Wikipedia) and the tags' terms (TIB Terminology Service)
    --platform-previous PATH        a dataset file whose filled-in platform fields to
                                    keep, e.g. the benchmark repository's copy (default:
                                    the one in outputs/<software-name>/ before this run)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import config  # noqa: E402
import describe_benchmark  # noqa: E402
import verify_description  # noqa: E402
import show_description  # noqa: E402
import platform_metadata  # noqa: E402
import review_table  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    argv = list(argv if argv is not None else sys.argv[1:])

    # Pull out workflow-only flags first; everything else goes to
    # describe_benchmark's own parser untouched. --config is workflow-only
    # too (peeled here, not passed through) since one config file needs to
    # supply defaults for BOTH this parser and describe_benchmark's --
    # see config.apply_config().
    extra_ap = argparse.ArgumentParser(add_help=False)
    extra_ap.add_argument("--config", type=Path, default=None)
    extra_ap.add_argument("--semantic-benchmark-src", type=Path, default=None)
    extra_ap.add_argument("--show-output", type=Path, default=None)
    extra_ap.add_argument("--skip-show", action="store_true")
    extra_ap.add_argument("--skip-check", action="store_true")
    extra_ap.add_argument("--platform", action="store_true")
    extra_ap.add_argument("--platform-previous", type=Path, default=None)
    extra_ap.add_argument("--no-platform-ai", action="store_true")
    extra_ap.add_argument("--no-platform-lookup", action="store_true")

    db_parser = describe_benchmark.build_arg_parser()

    config_path = config.peek_config_path(argv)
    if config_path is not None:
        config.apply_config(config.load_config_file(config_path), extra_ap, db_parser, source=config_path)

    extra_args, remaining = extra_ap.parse_known_args(argv)

    print("=== describe_benchmark ===")
    build_args = db_parser.parse_args(remaining)
    if os.environ.get(review_table.REBUILD_ENV):
        # a rebuild after the review uses the reviewed answers: never clear them
        # (a run config may say clear-cache: true)
        build_args.clear_cache = False
    config.check_required(build_args, describe_benchmark.REQUIRED_FLAGS)

    # describe_benchmark rewrites the dataset file: keep its platform
    # metadata (what people filled in) to merge back afterwards
    want_platform = extra_args.platform or extra_args.platform_previous
    previous_platform = None
    platform_snapshots: dict[Path, dict] = {}
    if want_platform:
        if extra_args.platform_previous:
            previous_platform = platform_metadata.read_block(extra_args.platform_previous)
        else:
            # which dataset file this run writes is known only afterwards
            for old in Path("outputs").glob("*/*_dataset.jsonld"):
                block = platform_metadata.read_block(old)
                if block:
                    platform_snapshots[old.resolve()] = block
    benchmark_path, dataset_path, snakefile_path = describe_benchmark.run(build_args)

    if benchmark_path is None:
        # Snakefile-only mode (--outputs snakefile-only / the "Snakefile
        # only" interactive preset) -- describe_benchmark.py generated only
        # a Snakefile, with no benchmark.jsonld to feed show_description.py
        # or verify_description.py, so there's nothing left for this script
        # to chain into.
        print(
            "\n(Snakefile-only mode: no benchmark.jsonld was generated, so show_description and "
            "verify_description are skipped -- only outputs/<software-name>/Snakefile was produced.)"
        )
        sys.exit(0)

    if not extra_args.skip_show:
        print("\n=== show_description ===")
        # --quiet: describe_benchmark.py already rendered and saved this
        # exact description.md moments ago (silently, same reason -- see its own
        # show_argv comment); re-printing the whole Markdown table here too
        # was just the same wall of text a second time. This call still
        # re-renders and re-saves the file (in case --show-output points
        # somewhere different from the default, or this step is ever run
        # against a benchmark.jsonld from a source other than the
        # describe_benchmark.py call right above), just without echoing it.
        show_argv = [str(benchmark_path), "--quiet"]
        if extra_args.show_output:
            show_argv += ["--output", str(extra_args.show_output)]
        show_description.run(show_description.build_arg_parser().parse_args(show_argv))

    if want_platform:
        print("\n=== platform_metadata ===")
        if dataset_path is None:
            print("No dataset file was generated (--outputs standard or dataset writes it); "
                  "the platform metadata is stored there, so it is skipped.")
        else:
            run_config = platform_metadata.load_run_config(config_path)
            run_config.setdefault("software", getattr(build_args, "software", None))
            run_config.setdefault("container", getattr(build_args, "container_image", None))
            if previous_platform is None:
                previous_platform = platform_snapshots.get(dataset_path.resolve())
            module_dir = (getattr(build_args, "build_stats", None) or {}).get("module_dir")
            platform_metadata.generate(
                benchmark_path, config=run_config, dataset=dataset_path, previous=previous_platform,
                software_name=getattr(build_args, "software_name", None) or benchmark_path.parent.name,
                implementation=Path(module_dir) if module_dir else None,
            )
            if not extra_args.no_platform_ai:
                module_dir = (getattr(build_args, "build_stats", None) or {}).get("module_dir")
                implementation = Path(module_dir) if module_dir else None
                try:
                    platform_metadata.fill_with_ai(
                        dataset_path, implementation=implementation,
                        provider=getattr(build_args, "provider", None), model=getattr(build_args, "model", None),
                        software_name=getattr(build_args, "software_name", None) or benchmark_path.parent.name,
                        verbose=getattr(build_args, "verbose", False),
                        allow_model_fallback=not getattr(build_args, "no_model_fallback", False),
                    )
                except (RuntimeError, ValueError) as exc:
                    print(f"The LLM could not propose the platform fields ({exc}); they stay placeholders.")
            if not extra_args.no_platform_lookup:
                # after the LLM: it proposes the other names and tags the lookup searches for
                module_dir = (getattr(build_args, "build_stats", None) or {}).get("module_dir")
                platform_metadata.run_lookup(
                    dataset_path, implementation=Path(module_dir) if module_dir else None,
                    draw=not extra_args.no_platform_ai,
                    provider=getattr(build_args, "provider", None), model=getattr(build_args, "model", None))

    # The one review of the run: editable tables (browser or review.xlsx) of everything
    # the LLM answered and everything still to fill in.
    stats = getattr(build_args, "build_stats", None) or {}
    if stats.get("module_dir"):
        output_dir = benchmark_path.parent
        title = (platform_metadata.load_run_config(config_path).get("repository") or {}).get("title")
        review_table.write_run_record(output_dir, argv=argv, stats=stats, benchmark=benchmark_path,
                                      dataset=dataset_path, title=title,
                                      threshold=getattr(build_args, "review_confidence_threshold", 0.7) or 0.7)
        try:
            xlsx = review_table.write_excel(output_dir)
        except SystemExit as exc:  # openpyxl missing
            xlsx = None
            print(exc)
        if not os.environ.get(review_table.REBUILD_ENV):
            print(f"\n=== review ===\nCheck the LLM's answers and fill in what is missing, in one of two ways:\n"
                  f"  in the browser:  python3 review_table.py open {output_dir}\n"
                  + (f"  in Excel:        open {xlsx}, then  python3 review_table.py apply {xlsx}\n" if xlsx else "")
                  + f"Then, for an existing benchmark repository:\n"
                  f"  python3 prepare_repository.py {output_dir} --repository <its clone> --version <x.y.z>\n")

    exit_code = 0
    if not extra_args.skip_check:
        print("\n=== verify_description ===")
        check_argv = [str(benchmark_path)]
        if extra_args.semantic_benchmark_src:
            check_argv += ["--semantic-benchmark-src", str(extra_args.semantic_benchmark_src)]
        exit_code = verify_description.run(verify_description.build_arg_parser().parse_args(check_argv))

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
