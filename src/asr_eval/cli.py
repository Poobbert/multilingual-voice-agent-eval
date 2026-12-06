"""Command-line interface: `uv run asr-eval --help`."""

import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from asr_eval import __version__, settings
from asr_eval.doctor import collect_facts, evaluate, has_failures, render
from asr_eval.settings import load_env_file

app = typer.Typer(
    help="Multilingual ASR evaluation harness.",
    no_args_is_help=True,
    add_completion=False,
)
data_app = typer.Typer(
    help="Download the datasets, build the slice manifests, check them and summarize them.",
    no_args_is_help=True,
)
app.add_typer(data_app, name="data")
models_app = typer.Typer(
    help="The pinned model files of configs/models.yaml.",
    no_args_is_help=True,
)
app.add_typer(models_app, name="models")
anchor_app = typer.Typer(
    help="The real-speech anchor set: the recording kit, and importing what speakers record.",
    no_args_is_help=True,
)
app.add_typer(anchor_app, name="anchor")


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"asr-eval {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_show_version, is_eager=True, help="Show the version and exit."
        ),
    ] = False,
) -> None:
    """Multilingual ASR evaluation harness."""
    load_env_file()


@app.command()
def doctor(
    vram_warn_gb: Annotated[
        float, typer.Option(help="Warn when more VRAM than this (GB) is already in use.")
    ] = 2.0,
    min_free_disk_gb: Annotated[
        float, typer.Option(help="Warn when the repo's disk has less free space than this (GB).")
    ] = 100.0,
    load_warn_pct: Annotated[
        float,
        typer.Option(
            help="Warn when GPU utilization, averaged over a few seconds, is above this (%)."
        ),
    ] = 10.0,
) -> None:
    """Check Python, torch and CUDA, the GPU (memory and load), ffmpeg, disk space and API
    keys (names only)."""
    facts = collect_facts()
    checks = evaluate(
        facts,
        vram_warn_gb=vram_warn_gb,
        min_free_disk_gb=min_free_disk_gb,
        load_warn_pct=load_warn_pct,
    )
    render(checks, Console())
    if has_failures(checks):
        raise typer.Exit(code=1)


def log(message: str) -> None:
    """Timestamped progress lines, flushed at once so background logs stay current."""
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}", flush=True)


DataDir = Annotated[
    Path, typer.Option(help="Where downloads, the audio cache and full manifests live.")
]


ManifestsDir = Annotated[
    Path, typer.Option(help="Where the committed ID lists and build report go.")
]
ResultsDir = Annotated[
    Path,
    typer.Option(help="Where runs live: runs/ and experiments/ (committed), scratch/ (not)."),
]
SourcesArg = Annotated[
    list[str] | None,
    typer.Argument(
        help="Sources: fleurs, ascend, openslr, common_voice, speech_massive, slurp. Default: all."
    ),
]
DownloadSourcesArg = Annotated[
    list[str] | None,
    typer.Argument(
        help="Sources: fleurs, ascend, openslr, common_voice, speech_massive, slurp,"
        " massive_agents."
        " Default: all."
    ),
]


def _chosen_sources(sources: list[str] | None, *, requests: bool = False) -> list[str]:
    """The speech sources asked for; with `requests`, the request sources count too."""
    from asr_eval.config import REQUEST_SOURCES, SOURCES

    known = [*SOURCES, *REQUEST_SOURCES] if requests else list(SOURCES)
    chosen = sources or known
    unknown = [name for name in chosen if name not in known]
    if unknown:
        raise typer.BadParameter(f"unknown sources {unknown}; choose from {known}")
    return chosen


@data_app.command("download")
def data_download(
    sources: DownloadSourcesArg = None,
    locale: Annotated[
        list[str] | None,
        typer.Option(help="Common Voice locales to download (repeatable). Default: all."),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option(help="List the files, their sizes and status; download nothing.")
    ] = False,
    data_dir: DataDir = settings.DATA_DIR,
) -> None:
    """Download, verify and unpack the raw data. Resumable: rerun to continue."""
    from asr_eval.config import REQUEST_SOURCES, load_accent_map, load_slices_config
    from asr_eval.data.build import make_adapter
    from asr_eval.data.common_voice import CommonVoiceError
    from asr_eval.data.download import DataAccessError, DownloadError, UrllibHttp, is_verified
    from asr_eval.data.massive_agents import MassiveAgents
    from asr_eval.diskspace import DiskSpaceError

    config = load_slices_config()
    accent_map = load_accent_map()
    adapters = [
        MassiveAgents(config, data_dir / "raw", log)
        if source in REQUEST_SOURCES
        else make_adapter(source, config, accent_map, data_dir / "raw", log, locales=locale)
        for source in _chosen_sources(sources, requests=True)
    ]
    if dry_run:
        total = 0
        for adapter in adapters:
            for dest, remote in adapter.planned_downloads():
                status = "verified" if is_verified(dest, remote) else "to download"
                typer.echo(f"{remote.size / 1e9:8.2f} GB  {status:12}  {dest}")
                total += remote.size
        typer.echo(f"{total / 1e9:8.2f} GB  total")
        return
    http = UrllibHttp()
    try:
        for adapter in adapters:
            adapter.download(http)
    except (DataAccessError, DownloadError, CommonVoiceError, DiskSpaceError) as exc:
        log(f"ERROR: {exc}")
        sys.exit(1)


@data_app.command("accents")
def data_accents(
    locale: Annotated[str, typer.Option(help="Common Voice locale.")] = "es",
    data_dir: DataDir = settings.DATA_DIR,
) -> None:
    """List every Common Voice accent label with its clips and speakers per split, and its
    bucket in configs/cv_accents.yaml (UNMAPPED if it has none). Needs the extracted TSVs."""
    from asr_eval.config import load_accent_map, load_slices_config
    from asr_eval.data.common_voice import CommonVoiceAdapter, format_inventory, label_inventory

    accent_map = load_accent_map()
    adapter = CommonVoiceAdapter(
        load_slices_config(), data_dir / "raw", log, accent_map=accent_map, locales=[locale]
    )
    inventory = label_inventory(adapter.rows(locale), accent_map.separator)
    accents = accent_map.locales.get(locale)
    for line in format_inventory(inventory, accents.label_buckets() if accents else {}):
        typer.echo(line)


@data_app.command("build")
def data_build(
    sources: SourcesArg = None,
    no_audio: Annotated[
        bool,
        typer.Option("--no-audio", help="Dry run: print the selection and counts; write nothing."),
    ] = False,
    limit: Annotated[
        int | None,
        typer.Option(
            help="Timing run: decode at most N files per source, then stop; write nothing."
        ),
    ] = None,
    workers: Annotated[int, typer.Option(help="Parallel ffmpeg processes.")] = 12,
    locale: Annotated[
        list[str] | None,
        typer.Option(help="Common Voice: build only these locales' slices (repeatable)."),
    ] = None,
    data_dir: DataDir = settings.DATA_DIR,
    manifests_dir: ManifestsDir = settings.MANIFESTS_DIR,
) -> None:
    """Build the slice manifests from the raw data, cache and verify their audio."""
    from asr_eval.config import load_accent_map, load_slices_config
    from asr_eval.data.build import BuildError, build, make_adapter, render
    from asr_eval.data.common_voice import CommonVoiceError
    from asr_eval.data.download import DISK_ERRNOS
    from asr_eval.diskspace import DiskSpaceError

    config = load_slices_config()
    accent_map = load_accent_map()
    adapters = [
        make_adapter(source, config, accent_map, data_dir / "raw", log, locales=locale)
        for source in _chosen_sources(sources)
    ]
    try:
        results = build(
            adapters,
            config,
            data_dir=data_dir,
            manifests_dir=manifests_dir,
            workers=workers,
            audio=not no_audio,
            limit=limit,
            log=log,
        )
    except (BuildError, CommonVoiceError, DiskSpaceError) as exc:
        log(f"ERROR: {exc}")
        sys.exit(1)
    except OSError as exc:
        if exc.errno not in DISK_ERRNOS:
            raise
        log(
            f"ERROR: {exc}. Free some space on the drive that holds the data (on WSL, C:),"
            " then rerun: cached audio is kept"
        )
        sys.exit(1)
    render(results, Console(width=120))
    if no_audio or limit is not None:
        log("dry run: nothing was written")


@data_app.command("check")
def data_check(
    sources: SourcesArg = None,
    data_dir: DataDir = settings.DATA_DIR,
    manifests_dir: ManifestsDir = settings.MANIFESTS_DIR,
) -> None:
    """Re-check the built manifests and cached audio against every integrity rule."""
    from asr_eval.config import load_slices_config
    from asr_eval.data.build import check

    problems = check(
        load_slices_config(),
        data_dir=data_dir,
        manifests_dir=manifests_dir,
        sources=_chosen_sources(sources) if sources else None,
        log=log,
    )
    if not sources:  # the request lists are checked with everything, not with one source
        from asr_eval.data.massive_agents import MassiveAgents
        from asr_eval.data.requests import check_requests

        reader = MassiveAgents(load_slices_config(), data_dir / "raw", log)
        request_problems = check_requests(reader, manifests_dir=manifests_dir)
        log(f"requests: checked the committed lists: {len(request_problems)} problems")
        problems = [*problems, *request_problems]
    for problem in problems:
        typer.echo(f"PROBLEM: {problem}")
    if problems:
        log(f"{len(problems)} problems")
        sys.exit(1)
    log("all checks passed")


@data_app.command("listen")
def data_listen(
    slice_name: Annotated[str, typer.Argument(help="The slice, e.g. es-es/smassive/born-mexico.")],
    count: Annotated[int, typer.Option("--n", help="How many clips.")] = 30,
    split: Annotated[
        str | None, typer.Option(help="dev or test. Default: test; dev with --where.")
    ] = None,
    where: Annotated[
        str | None,
        typer.Option(
            help="'parentheses': only dev clips whose text has words in parentheses, spread"
            " across sentences, with a `said` column to fill in."
        ),
    ] = None,
    data_dir: DataDir = settings.DATA_DIR,
) -> None:
    """Copy a seeded sample of a slice's clips, spread across speakers, to data/listen/ with
    their text and a page to play them from. For checks only an ear can make."""
    from asr_eval.config import load_slices_config
    from asr_eval.data import listen
    from asr_eval.data.build import full_manifest_path
    from asr_eval.data.manifest import read_jsonl

    if where not in (None, "parentheses"):
        raise typer.BadParameter("--where takes 'parentheses'")
    if where and split == "test":
        # The rule this check freezes is a normalization choice, and nothing is tuned on
        # test: dev only.
        raise typer.BadParameter("--where parentheses reads dev only")
    split = split or ("dev" if where else "test")
    if split not in ("dev", "test"):
        raise typer.BadParameter("split is dev or test")
    path = full_manifest_path(data_dir, slice_name, split)  # type: ignore[arg-type]
    if not path.exists():
        typer.echo(f"no manifest at {path}: is the slice built?", err=True)
        raise typer.Exit(code=1)
    config = load_slices_config()
    utterances = read_jsonl(path)
    reading = None
    if utterances and utterances[0].language == "ja":
        # Japanese text is always shown with how it is read.
        from asr_eval.normalize.ja_reading import romaji as reading

    def export() -> None:
        if where:
            with_words = [utt for utt in utterances if listen.has_parentheses(utt)]
            if not with_words:
                log(f"{slice_name} ({split}): no reference has words in parentheses")
                return
            chosen = listen.sample_across_speakers(
                with_words,
                count,
                seed=config.seed,
                namespace=f"listen/{slice_name}/{split}/parentheses",
                group=listen.by_sentence,
            )
            dest = data_dir / "listen" / slice_name / f"{split}-parentheses"
            sentences = len({utt.ref_text for utt in chosen})
            # Chinese is judged by what the parentheses hold: two answer columns.
            by_kind = chosen[0].language in listen.SPLIT_LANGUAGES
            asked = listen.SPLIT_NOTE if by_kind else listen.PARENTHESES_NOTE
            page = listen.export_clips(
                chosen,
                data_dir=data_dir,
                dest=dest,
                title=f"{slice_name} ({split}): words in parentheses, {len(chosen)} clips",
                note=f"{len(chosen)} of the split's {len(with_words)} clips with words in"
                f" parentheses, from {sentences} different sentences. {asked}",
                answer="said",
                highlight_parentheses=True,
                by_kind=by_kind,
                reading=reading,
            )
            log(f"{len(chosen)} clips from {sentences} sentences written to {dest}; open {page}")
            return
        chosen = listen.sample_across_speakers(
            utterances, count, seed=config.seed, namespace=f"listen/{slice_name}/{split}"
        )
        dest = data_dir / "listen" / slice_name / split
        speakers = len({utt.speaker_id for utt in chosen if utt.speaker_id})
        page = listen.export_clips(
            chosen,
            data_dir=data_dir,
            dest=dest,
            title=f"{slice_name} ({split}): {len(chosen)} clips",
            note=f"A seeded sample of {len(chosen)} of the split's {len(utterances)} clips, from"
            f" {speakers} different speakers. What is heard goes in the notes column of"
            " clips.tsv.",
            reading=reading,
        )
        log(f"{len(chosen)} clips from {speakers} speakers written to {dest}; open {page}")

    try:
        export()
    except listen.AnswersExist as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error


@data_app.command("parentheses-tally")
def data_parentheses_tally(data_dir: DataDir = settings.DATA_DIR) -> None:
    """Count the `said` answers of the parentheses exports, per language, and show the rule
    each tally gives. It changes nothing: a rule is frozen by writing it into
    configs/metrics.yaml, with the tally kept beside it. A language with fewer than 10
    judged clips, or with no parentheses in its dev references, is frozen on the default,
    drop, and the report says so. Chinese is judged by what the parentheses hold, in two
    columns: each gets the same rule, and the two together give the language's."""
    from asr_eval.config import load_metrics_config, load_slices_config
    from asr_eval.data import listen

    frozen = load_metrics_config().parentheses
    tallies: dict[str, listen.SaidTally] = {}
    by_kind: dict[str, dict[str, listen.SaidTally]] = {}
    for spec in load_slices_config().slices:
        path = data_dir / "listen" / spec.name / "dev-parentheses" / "clips.tsv"
        if not path.exists():
            continue
        if spec.language in listen.SPLIT_LANGUAGES:
            found = listen.read_said_by_kind(path)
            kinds = by_kind.setdefault(
                spec.language, dict.fromkeys(listen.KINDS, listen.SaidTally())
            )
            by_kind[spec.language] = {kind: kinds[kind] + found[kind] for kind in listen.KINDS}
        else:
            tallies[spec.language] = tallies.get(spec.language, listen.SaidTally()) + (
                listen.read_said(path)
            )
    if not tallies and not by_kind:
        log("no parentheses export found: run `asr-eval data listen <slice> --where parentheses`")
        return
    typer.echo("language    yes  no  unclear  not heard  rule by the tally              in config")

    def line(name: str, tally: listen.SaidTally, shown: str, config: str) -> None:
        typer.echo(
            f"{name:<11}{tally.yes:>4}{tally.no:>4}{tally.unclear:>9}{tally.blank:>11}"
            f"  {shown:<32}{config}"
        )

    for language in sorted({*tallies, *by_kind}):
        in_config = frozen.get(language, "not frozen: drop")
        if language in by_kind:
            # Judged by what the parentheses hold: a rule per kind, and the two together.
            kinds = by_kind[language]
            for kind in listen.KINDS:
                rule = listen.parentheses_rule(kinds[kind])
                shown = rule or f"drop: default, under {listen.MIN_JUDGED} judged"
                line(f"{language} {kind}", kinds[kind], shown, "")
            together = listen.split_parentheses_rule(kinds["cjk"], kinds["latin"])
            typer.echo(f"{language:<11}{'':>28}  {'together: ' + together:<32}{in_config}")
            continue
        rule = listen.parentheses_rule(tallies[language])
        shown = rule or f"drop: default, under {listen.MIN_JUDGED} judged"
        line(language, tallies[language], shown, in_config)


@data_app.command("answer")
def data_answer(
    folder: Annotated[
        Path,
        typer.Argument(
            help="A folder of the parentheses check (data/listen/<slice>/dev-parentheses) or"
            " of the number pairs (data/review/numbers/<language>)."
        ),
    ],
) -> None:
    """Answer an export one key at a time, so that nobody hand-edits a TSV. It shows each
    question that has no answer yet and writes the key that is pressed: y (yes), n (no),
    u (unclear). s skips for now, b goes back one, q saves and quits. It saves after every
    answer and can be taken up again. It never suggests an answer, never fills one in on
    its own, and never changes any other cell. At the end it prints the folder's tally."""
    import click
    from rich.text import Text

    from asr_eval.data import answer, listen, numbers_review

    try:
        file = answer.AnswerFile(answer.find(folder))
    except (answer.AnswerError, OSError, UnicodeDecodeError) as exc:
        log(f"ERROR: {exc}")
        raise typer.Exit(code=1) from exc
    console = Console(highlight=False)
    styles = {
        "": "",
        "mark": "bold reverse",
        "cjk": "bold white on blue",
        "latin": "bold black on dark_orange3",
    }

    def show(view: answer.View, position: int, total: int) -> None:
        console.rule(f"{position} of {total} · {view.heading}", align="left")
        console.print(Text.assemble(*[(piece, styles[mark]) for piece, mark in view.text]))
        for label, value in view.details:
            console.print(Text(f"  {label}: {value}"))
        if view.answered:
            console.print(Text(f"  answer so far: {view.answered}"))
        console.print(Text(view.asked))
        console.print(Text(f"[{answer.KEYS_LINE}]"))

    def read_key() -> str:
        # One key, no Enter, at a terminal. From a pipe, one character at a time.
        if sys.stdin.isatty():
            return click.getchar()
        key = sys.stdin.read(1)
        if not key:
            raise EOFError
        return key

    answer.run(file, read_key, show, lambda message: console.print(Text(message)))

    def counts(tally: listen.SaidTally, unread: str) -> str:
        return f"yes {tally.yes} · no {tally.no} · unclear {tally.unclear} · {unread} {tally.blank}"

    console.rule("The tally of this folder", align="left")
    if file.mode == "numbers":
        tally = listen.read_said(file.path, "same")
        console.print(Text(counts(tally, "not read")))
        console.print(
            Text(f"By this tally the number rule is {numbers_review.numbers_rule(tally)}.")
        )
        console.print(Text("Every language: `asr-eval data numbers-tally`."))
    elif file.mode == "parentheses_by_kind":
        kinds = listen.read_said_by_kind(file.path)
        for kind in listen.KINDS:
            console.print(Text(f"said_{kind:<6} {counts(kinds[kind], 'not heard')}"))
        together = listen.split_parentheses_rule(kinds["cjk"], kinds["latin"])
        console.print(Text(f"By this folder alone the two together give: {together}."))
        console.print(Text("The rule is per language: `asr-eval data parentheses-tally`."))
    else:
        console.print(Text(counts(listen.read_said(file.path), "not heard")))
        console.print(Text("The rule is per language, over all of its folders:"))
        console.print(Text("`asr-eval data parentheses-tally`."))


@data_app.command("numbers-review")
def data_numbers_review(
    n: Annotated[
        int, typer.Option(min=1, help="Distinct pairs to export per language, in seeded order.")
    ] = 40,
    run: Annotated[
        list[str] | None,
        typer.Option(help="A dev run to read. Repeat for more. Default: every full dev run."),
    ] = None,
    data_dir: DataDir = settings.DATA_DIR,
    manifests_dir: ManifestsDir = settings.MANIFESTS_DIR,
    results_dir: ResultsDir = settings.RESULTS_DIR,
) -> None:
    """Export, per language with a number step, the numbers that dev references and
    recognizers wrote differently and that the step makes equal, to
    data/review/numbers/<language>/. A reviewer writes yes, no or unclear in the `same`
    column of each pairs.tsv: do the two sides say the same number? A folder that holds
    answers is left alone. Dev only: nothing is ever tuned on test."""
    from asr_eval.config import load_metrics_config, load_slices_config
    from asr_eval.data import numbers_review
    from asr_eval.data.build import load_report
    from asr_eval.data.listen import AnswersExist
    from asr_eval.metrics.rates import UNITS, MetricSpec
    from asr_eval.normalize import NUMBER_STEPS, NormOptions
    from asr_eval.runner import PlanError, gather
    from asr_eval.runs import HYPS_FILE, ROOTS, RunError, all_runs, find_run, read_hyps, read_record

    config, metrics = load_slices_config(), load_metrics_config()
    try:
        run_dirs = (
            [find_run(results_dir, run_id) for run_id in run]
            if run
            else [path for path in all_runs(results_dir) if path.parent.name == ROOTS["full"]]
        )
        works = gather(
            config,
            ["*"],
            "dev",
            limit=None,
            report=load_report(manifests_dir),
            data_dir=data_dir,
            manifests_dir=manifests_dir,
            log=lambda message: None,
        )
        hashes = {work.spec.name: work.manifest_sha256 for work in works}
        hypotheses: dict[str, dict[str, str]] = {}
        for run_dir in run_dirs:
            record = read_record(run_dir)
            identity = record.identity
            if identity.split != "dev" or record.status != "complete":
                if run:
                    raise RunError(f"{record.run_id} is not a complete dev run")
                continue
            if not (run_dir / HYPS_FILE).is_file():
                log(f"skipped {record.run_id}: its hypotheses are not on this machine")
                continue
            stale = [
                name
                for name, ref in identity.slices.items()
                if hashes.get(name) != ref.manifest_sha256
            ]
            if stale:
                raise RunError(f"{record.run_id}: the manifest of {stale[0]} changed since it ran")
            system = identity.model.name if identity.lang == "forced" else f"{record.run_id}"
            texts = hypotheses.setdefault(system, {})
            texts.update(
                {utt_id: line.text for utt_id, line in read_hyps(run_dir / HYPS_FILE).items()}
            )
            log(f"read {record.run_id}")
    except (RunError, PlanError) as exc:
        log(f"ERROR: {exc}")
        raise typer.Exit(code=1) from exc
    if not hypotheses:
        log("ERROR: no dev run to read")
        raise typer.Exit(code=1)

    def specs(language: str, metric: str) -> tuple[MetricSpec, MetricSpec]:
        parentheses = metrics.parentheses.get(language, "drop")
        unit = UNITS[metric]  # type: ignore[index]
        return (
            MetricSpec("as_written", unit, NormOptions(parentheses, numbers="as_written")),
            MetricSpec("number_step", unit, NormOptions(parentheses, numbers="normalized")),
        )

    found = numbers_review.collect(
        [
            (
                work.spec.language,
                work.spec.metric,
                [(utt.id, utt.ref_text) for utt in work.utterances],
            )
            for work in works
            if work.spec.language in NUMBER_STEPS
        ],
        hypotheses,
        specs,
    )
    typer.echo(f"{len(hypotheses)} system(s): {', '.join(sorted(hypotheses))}")
    typer.echo("language  distinct pairs  occurrences  exported")
    for language, pairs in sorted(found.items()):
        chosen = numbers_review.sample(pairs, n, seed=config.seed, language=language)
        reading = None
        if language == "ja":
            from asr_eval.normalize import ja_reading  # loads the dictionary

            reading = ja_reading.romaji
        dest = data_dir / "review" / "numbers" / language
        try:
            numbers_review.export_pairs(
                chosen, pairs, dest=dest, language=language, reading=reading
            )
            exported = f"{len(chosen)}: {dest}"
        except AnswersExist:
            exported = f"left alone: {dest} holds answers"
        typer.echo(
            f"{language:<10}{len(pairs.counts):>14}{sum(pairs.counts.values()):>13}  {exported}"
        )
    without = sorted({spec.language for spec in config.slices} - NUMBER_STEPS)
    typer.echo(f"no number step, so as written whatever is read: {', '.join(without)}")


@data_app.command("numbers-tally")
def data_numbers_tally(data_dir: DataDir = settings.DATA_DIR) -> None:
    """Count the `same` answers of the number-pair exports, per language, and show the rule
    each tally gives. It changes nothing: a rule is frozen by writing it into
    configs/metrics.yaml, with the tally kept beside it. `normalized` needs at least 10
    pairs judged and at most 1 in 20 of them a "no"; anything else is `as_written`, and so
    is every language with no number step."""
    from asr_eval.config import load_metrics_config, load_slices_config
    from asr_eval.data import listen, numbers_review
    from asr_eval.normalize import NUMBER_STEPS

    frozen = load_metrics_config().numbers
    typer.echo("language  yes  no  unclear  not read  rule by the tally              in config")
    for language in sorted({spec.language for spec in load_slices_config().slices}):
        in_config = frozen.get(language, "not frozen")
        if language not in NUMBER_STEPS:
            typer.echo(f"{language:<9}{'':>29}  {'as_written: no number step':<31}{in_config}")
            continue
        path = data_dir / "review" / "numbers" / language / numbers_review.PAIRS_FILE
        tally = listen.read_said(path, "same") if path.exists() else listen.SaidTally()
        rule = numbers_review.numbers_rule(tally)
        why = "" if tally.judged >= listen.MIN_JUDGED else f": under {listen.MIN_JUDGED} judged"
        typer.echo(
            f"{language:<9}{tally.yes:>4}{tally.no:>4}{tally.unclear:>9}{tally.blank:>10}"
            f"  {rule + why:<31}{in_config}"
        )


@data_app.command("requests")
def data_requests(
    data_dir: DataDir = settings.DATA_DIR,
    manifests_dir: ManifestsDir = settings.MANIFESTS_DIR,
) -> None:
    """Read the tool-call requests of every market, check them, draw the dev subset, and
    write the request lists and their counts (`data summary` shows them in docs/DATA.md)."""
    from asr_eval.config import load_slices_config
    from asr_eval.data.massive_agents import MassiveAgents, MassiveAgentsFormatError
    from asr_eval.data.requests import write_requests

    config = load_slices_config()
    reader = MassiveAgents(config, data_dir / "raw", log)
    try:
        section = write_requests(reader, config, data_dir=data_dir, manifests_dir=manifests_dir)
    except (MassiveAgentsFormatError, FileNotFoundError) as exc:
        log(f"ERROR: {exc}")
        sys.exit(1)
    for market, entry in section["markets"].items():  # type: ignore[union-attr]
        log(f"{market}: {entry['requests']} requests ({entry['dev']} dev, {entry['test']} test)")
    log(
        f"{section['distinct_requests']} distinct requests, {section['dev_ids']} of them dev;"
        f" {section['in_every_market']} are in every market"
    )


@data_app.command("summary")
def data_summary(
    check_only: Annotated[
        bool, typer.Option("--check", help="Fail if docs/DATA.md is out of date; write nothing.")
    ] = False,
    manifests_dir: ManifestsDir = settings.MANIFESTS_DIR,
    doc: Annotated[Path, typer.Option(help="The document to update.")] = settings.DOCS_DIR
    / "DATA.md",
) -> None:
    """Write the per-slice tables in docs/DATA.md from manifests/build_report.json."""
    from asr_eval.data.build import load_report
    from asr_eval.data.summary import render_summary, replace_block, update_doc

    report = load_report(manifests_dir)
    if not report:
        typer.echo("no build report yet: run asr-eval data build first", err=True)
        raise typer.Exit(code=1)
    if check_only:
        text = doc.read_text(encoding="utf-8")
        if replace_block(text, render_summary(report)) != text:
            typer.echo(f"{doc} is out of date: run asr-eval data summary", err=True)
            raise typer.Exit(code=1)
        typer.echo(f"{doc} is up to date")
        return
    changed = update_doc(doc, report)
    typer.echo(f"{doc}: {'updated' if changed else 'already up to date'}")


# --- anchor -----------------------------------------------------------------------------

TEST_SPEAKER = "S00"


@anchor_app.command("kit")
def anchor_kit(
    test: Annotated[
        bool,
        typer.Option(
            "--test",
            help=f"A try-out kit: one short list for speaker {TEST_SPEAKER}, to test the page"
            " on a phone. Its recordings are thrown away.",
        ),
    ] = False,
    speakers: Annotated[int, typer.Option(help="How many speaker lists to make.")] = 12,
    per_part: Annotated[
        int, typer.Option(help="Sentences in a first list, and again in its reserve.")
    ] = 50,
    data_dir: DataDir = settings.DATA_DIR,
    manifests_dir: ManifestsDir = settings.MANIFESTS_DIR,
) -> None:
    """Write the folder to copy to the Mac: the recorder, its page and the speakers' lists.

    Lists use only the Japanese requests outside the dev subset. The folder holds text, so
    it stays under data/; only speaker codes and request IDs are committed.
    """
    import shutil

    from asr_eval.anchor.lists import (
        ListError,
        committed_tsv,
        make_lists,
        recorder_json,
        review_tsv,
        speaker_text,
    )
    from asr_eval.config import load_slices_config
    from asr_eval.data.manifest import write_text_atomic
    from asr_eval.data.massive_agents import MassiveAgents

    config = load_slices_config()
    reader = MassiveAgents(config, data_dir / "raw", log)
    split_of = reader.split_of("ja-JP")
    readable = [r for r in reader.requests()["ja-JP"] if split_of[r.massive_id] == "test"]
    kit = data_dir / "anchor" / ("kit-test" if test else "kit")
    try:
        if test:
            lists = {TEST_SPEAKER: make_lists(readable, speakers=1, per_part=5, seed=0)["S01"]}
        else:
            lists = make_lists(readable, speakers=speakers, per_part=per_part, seed=config.seed)
    except ListError as exc:
        log(f"ERROR: {exc}")
        raise typer.Exit(code=1) from exc
    for name in ("recorder.py", "page.html"):
        (kit / "lists").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(settings.PROJECT_ROOT / "recording" / name, kit / name)
    for speaker, items in lists.items():
        write_text_atomic(kit / "lists" / f"{speaker}.json", recorder_json(speaker, items))
        write_text_atomic(kit / "for_speakers" / f"{speaker}_list.txt", speaker_text(items, 1))
        write_text_atomic(kit / "for_speakers" / f"{speaker}_list_more.txt", speaker_text(items, 2))
        write_text_atomic(kit / "for_me" / f"{speaker}_review.tsv", review_tsv(items))
    first = [item.request.id for items in lists.values() for item in items if item.part == 1]
    log(
        f"{len(lists)} lists of {len(next(iter(lists.values()))) // 2} plus as many in reserve,"
        f" from {len(readable)} Japanese requests outside dev; {len(set(first))} different"
        f" sentences in the first lists ({len(first) - len(set(first))} read by two speakers)"
    )
    if not test:
        write_text_atomic(manifests_dir / "anchor" / "lists.tsv", committed_tsv(lists))
        log(f"committed list of codes and request IDs: {manifests_dir / 'anchor' / 'lists.tsv'}")
    typer.echo(f"Kit written to {kit}")
    typer.echo("Copy that folder to the Mac, then follow recording/README.md.")


@anchor_app.command("import-memo")
def anchor_import_memo(
    speaker: Annotated[str, typer.Argument(help="The speaker's code, e.g. S03.")],
    memo: Annotated[Path, typer.Argument(help="The Voice Memo file the speaker sent.")],
    part: Annotated[str, typer.Option(help="Which list was read: 1, 2 or all.")] = "1",
    skipped: Annotated[
        str, typer.Option(help="Sentence numbers the speaker skipped, e.g. 7,23.")
    ] = "",
    reread: Annotated[
        str,
        typer.Option(
            help="Sentence numbers read twice after a slip, e.g. 3,17: the second is kept."
        ),
    ] = "",
    device: Annotated[
        str | None, typer.Option(help="The phone, as the speaker reports it, e.g. 'iPhone 14'.")
    ] = None,
    apply: Annotated[
        bool, typer.Option("--apply", help="Save the clips using the answers in fix.tsv.")
    ] = False,
    kit: Annotated[
        Path | None, typer.Option(help="The kit folder that holds lists/. Default: the data dir's.")
    ] = None,
    data_dir: DataDir = settings.DATA_DIR,
) -> None:
    """Split one Voice Memo of a numbered list into a clip per sentence.

    When the number of clips doesn't match the list, nothing is saved: the clips that don't
    line up are written to a review folder for the operator to place by ear, and `--apply`
    saves the result. Speech recognition is never used here.
    """
    import json

    from asr_eval.anchor import memo as memo_import

    kit_dir = kit or data_dir / "anchor" / "kit"
    list_path = kit_dir / "lists" / f"{speaker}.json"
    if not list_path.is_file():
        typer.echo(f"no list for {speaker} at {list_path}", err=True)
        raise typer.Exit(code=1)
    if part not in ("1", "2", "all"):
        raise typer.BadParameter("part is 1, 2 or all")
    skipped_numbers = {int(n) for n in skipped.split(",") if n.strip()}
    items = [
        item
        for item in json.loads(list_path.read_text(encoding="utf-8"))["items"]
        if part == "all" or str(item["part"]) == part
    ]
    reread_numbers = {int(n) for n in reread.split(",") if n.strip()}
    unknown = (skipped_numbers | reread_numbers) - {item["n"] for item in items}
    if unknown:
        raise typer.BadParameter(f"sentence numbers {sorted(unknown)} aren't on this list")
    if skipped_numbers & reread_numbers:
        raise typer.BadParameter("a sentence can't be both skipped and read twice")
    sentences = [
        memo_import.Sentence(item["n"], str(item["id"]), item["text"])
        for item in items
        if item["n"] not in skipped_numbers
    ]
    skipped_ids = [str(item["id"]) for item in items if item["n"] in skipped_numbers]
    recordings = data_dir / "anchor" / "recordings"
    review_dir = data_dir / "anchor" / "review" / speaker
    try:
        info = memo_import.probe_media(memo)
        samples = memo_import.decode(memo, info.sample_rate)
        plan = memo_import.plan_import(
            speaker, memo, sentences, samples, info, reread=sorted(reread_numbers)
        )
        log(
            f"{memo.name}: {info.codec} in {info.container}, {info.sample_rate} Hz,"
            f" {info.seconds:.0f} s; {len(plan.segments)} clips for {len(sentences)} sentences"
        )
        by_ear = None
        if plan.needs_review:
            fix_path = review_dir / "fix.tsv"
            if not apply:
                memo_import.write_review(plan, samples, review_dir)
                log(
                    f"{len(plan.mapping)} sentences line up; {len(plan.review_segments)} clips"
                    f" have to be placed by ear. Open {review_dir / 'index.html'}, fill in the"
                    f" last column of {fix_path}, then rerun with --apply. Nothing was saved."
                )
                raise typer.Exit(code=2)
            by_ear = memo_import.read_fix(fix_path, plan)
        result = memo_import.save_clips(
            plan, samples, recordings, by_ear=by_ear, skipped=skipped_ids, device=device
        )
    except memo_import.MemoError as exc:
        log(f"ERROR: {exc}")
        raise typer.Exit(code=1) from exc
    log(
        f"{speaker}: saved {result['saved']} clips to {recordings / speaker};"
        f" {result['skipped']} skipped by the speaker, {result['missing']} with no clip,"
        f" {plan.ignored_sounds} short sounds ignored"
    )
    check_page = memo_import.write_check_page(plan, recordings, review_dir)
    log(
        "Clips mapped in order are checked by count and length only, not by ear. To spot-check,"
        f" open {check_page}"
    )


# --- Models -----------------------------------------------------------------------------


@models_app.command("fetch")
def models_fetch(
    names: Annotated[
        list[str] | None,
        typer.Argument(help="Models from configs/models.yaml. Default: every pinned model."),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option(help="List each model's size and status; download nothing.")
    ] = False,
    data_dir: DataDir = settings.DATA_DIR,
) -> None:
    """Download and verify pinned model files into data/models/. Resumable: rerun to
    continue. Every repo is public: no token is sent."""
    from asr_eval.config import PinnedModel, load_models_config
    from asr_eval.data.download import DownloadError, UrllibHttp
    from asr_eval.diskspace import DiskSpaceError
    from asr_eval.models.store import fetch_model, missing_files

    config = load_models_config()
    pinned = {name: spec for name, spec in config.models.items() if isinstance(spec, PinnedModel)}
    unknown = [name for name in names or [] if name not in pinned]
    if unknown:
        raise typer.BadParameter(f"not a pinned model: {unknown}; choose from {sorted(pinned)}")
    chosen = {name: pinned[name] for name in names or sorted(pinned)}
    models_dir = data_dir / "models"
    if dry_run:
        total = 0
        for name, spec in chosen.items():
            missing = sum(remote.size for remote in missing_files(models_dir, spec))
            status = "verified" if not missing else f"{missing / 1e9:.2f} GB to download"
            typer.echo(
                f"{spec.download_bytes / 1e9:8.2f} GB  {status:24}  {name}  ({spec.license})"
            )
            total += missing
        typer.echo(f"{total / 1e9:8.2f} GB  to download in all")
        return
    http = UrllibHttp()
    try:
        for name, spec in chosen.items():
            fetch_model(name, spec, models_dir, http=http, log=log)
    except (DownloadError, DiskSpaceError) as exc:
        log(f"ERROR: {exc}")
        sys.exit(1)


# --- Runs -------------------------------------------------------------------------------

NEEDS_OPERATOR = (
    2  # stopped for something only the operator can settle: rules not frozen, a busy GPU
)
STALL_ENV = "ASR_EVAL_STALL_AFTER_BATCHES"  # tests: block after this many batches


def _gpu_check(*, at_end: bool = False):  # noqa: ANN202
    """What `run` asks of the GPU while it is not working it itself.

    Before a model loads: doctor's two checks, memory and load. At the end, once the last
    batch is done: the load alone, since the memory then holds this run's own model. Either
    way the samples are returned with the reasons the GPU counts as busy.
    """
    import time

    from asr_eval import doctor
    from asr_eval.runs import GpuBefore

    def check() -> tuple[GpuBefore, list[str]]:
        if at_end:
            time.sleep(1.5)  # let this run's own last batch leave the utilization figure
        gpu, load, checks = doctor.gpu_preflight()
        if at_end:
            checks = [item for item in checks if not item.name.startswith("VRAM in use")]
        for item in checks:
            log(f"{'at the end: ' if at_end else ''}{item.name}: {item.status} ({item.detail})")
        samples = load.samples.get(gpu.index, ()) if gpu is not None else ()
        sample = GpuBefore(
            name=gpu.name if gpu is not None else "unknown",
            used_mib=gpu.used_mib if gpu is not None else None,
            total_mib=gpu.total_mib if gpu is not None else None,
            utilization_pct=[value for value in samples if value is not None],
            sampled_over_s=load.seconds,
        )
        busy = [item for item in checks if item.status is not doctor.Status.OK]
        return sample, [f"{item.name}: {item.detail}" for item in busy]

    return check


@app.command("run")
def run_command(
    model: Annotated[str, typer.Option(help="A model from configs/models.yaml.")],
    slices: Annotated[
        list[str],
        typer.Option(help="A slice name or glob, e.g. 'es/cv/*'. Repeat it for more."),
    ],
    split: Annotated[str, typer.Option(help="dev or test.")] = "dev",
    limit: Annotated[
        int | None,
        typer.Option(min=1, help="Only this many utterances per slice, seeded. A scratch run."),
    ] = None,
    lang: Annotated[
        str, typer.Option(help="forced: each slice's decode language. auto: the model detects it.")
    ] = "forced",
    decoding: Annotated[
        str | None,
        typer.Option(help="A decoding variant from configs/models.yaml. An experiment run."),
    ] = None,
    experiment: Annotated[
        bool, typer.Option("--experiment", help="Keep the run in results/experiments/.")
    ] = False,
    scratch: Annotated[
        bool, typer.Option("--scratch", help="Keep the run in results/scratch/ (gitignored).")
    ] = False,
    tag: Annotated[
        str | None, typer.Option(help="Tells repeats of one run apart. Never on a full run.")
    ] = None,
    allow_busy_gpu: Annotated[
        bool,
        typer.Option(
            "--allow-busy-gpu",
            help="A scratch run only: start though something else is using the GPU. The run"
            " is marked: its speed figures are not for quoting.",
        ),
    ] = False,
    fresh: Annotated[
        bool,
        typer.Option(
            "--fresh", help="A scratch run only: discard what it has and transcribe it again."
        ),
    ] = False,
    batch_size: Annotated[
        int | None,
        typer.Option(
            min=1, help="In place of the model's batch size. Never on a full run: it is theirs."
        ),
    ] = None,
    data_dir: DataDir = settings.DATA_DIR,
    manifests_dir: ManifestsDir = settings.MANIFESTS_DIR,
    results_dir: ResultsDir = settings.RESULTS_DIR,
) -> None:
    """Transcribe slices with a model and store the raw hypotheses. Resumable: the same
    command finds its own run and goes on where it stopped."""
    # Nothing here needs an API key, and the libraries that decode must not find one. The
    # model files are already on disk (`asr-eval models fetch`), so they stay offline too.
    for key in settings.KEYS:
        os.environ.pop(key.name, None)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from asr_eval.config import load_metrics_config, load_models_config, load_slices_config
    from asr_eval.models import backend_config, backend_versions, build_model
    from asr_eval.runner import GpuBusy, PlanError, RunOptions, run_asr
    from asr_eval.runs import RunError
    from asr_eval.scoring import NotFrozen

    if split not in ("dev", "test"):
        raise typer.BadParameter("split is dev or test")
    models_config = load_models_config()
    stall = os.environ.get(STALL_ENV)
    try:
        spec = models_config.model(model)
    except KeyError as exc:
        raise typer.BadParameter(str(exc.args[0])) from exc
    options = RunOptions(
        model=model,
        slices=tuple(slices),
        split=split,  # type: ignore[arg-type]
        limit=limit,
        lang=lang,  # type: ignore[arg-type]
        variant=decoding,
        experiment=experiment,
        scratch=scratch,
        tag=tag,
        fresh=fresh,
        batch_size=batch_size,
        allow_busy_gpu=allow_busy_gpu,
    )
    try:
        run_dir, record = run_asr(
            options,
            slices_config=load_slices_config(),
            models_config=models_config,
            metrics_config=load_metrics_config(),
            data_dir=data_dir,
            manifests_dir=manifests_dir,
            results_dir=results_dir,
            repo=settings.PROJECT_ROOT,
            today=date.today(),
            log=log,
            factory=build_model,
            versions=backend_versions(spec, models_config),
            backend_config=backend_config(spec, models_config),
            gpu_check=None if spec.backend == "mock" else _gpu_check(),
            gpu_after=None if spec.backend == "mock" else _gpu_check(at_end=True),
            stall_after=int(stall) if stall else None,
        )
    except (NotFrozen, GpuBusy) as exc:
        log(f"STOPPED: {exc}")
        raise typer.Exit(code=NEEDS_OPERATOR) from exc
    except (PlanError, RunError) as exc:
        log(f"ERROR: {exc}")
        raise typer.Exit(code=1) from exc
    totals = record.totals
    assert totals is not None  # a run that returns is complete
    speed = "no model time" if totals.rtfx is None else f"RTFx {totals.rtfx:.1f}"
    log(
        f"run {record.run_id}: complete. {totals.recordings} recordings,"
        f" {totals.audio_s / 3600:.2f} h, {speed}, {totals.empty} empty hypotheses,"
        f" {totals.truncated} cut at the token limit"
    )
    for caveat in totals.speed_caveats or []:
        log(f"speed figures of this run are not for quoting: {caveat}")
    typer.echo(f"run_id: {record.run_id}")
    typer.echo(f"folder: {run_dir}")


def _write_scores(
    run_dir: Path, *, data_dir: Path, manifests_dir: Path, check: bool = False
) -> None:
    """Score a run folder and write its scores.json, or with `check` only compare.

    Exits 2 when a test split's rules are not frozen, 1 on anything else that stops it.
    """
    import json

    from asr_eval.config import load_metrics_config, load_slices_config
    from asr_eval.data.build import load_report
    from asr_eval.data.manifest import write_text_atomic
    from asr_eval.runner import PlanError
    from asr_eval.runs import RunError, read_record
    from asr_eval.scoring import NotFrozen, ScoreError, scores_path, scores_text

    try:
        record = read_record(run_dir)
        text = scores_text(
            run_dir,
            record,
            slices_config=load_slices_config(),
            metrics_config=load_metrics_config(),
            report=load_report(manifests_dir),
            data_dir=data_dir,
            manifests_dir=manifests_dir,
        )
    except NotFrozen as exc:
        log(f"STOPPED: {exc}")
        raise typer.Exit(code=NEEDS_OPERATOR) from exc
    except (RunError, ScoreError, PlanError) as exc:
        log(f"ERROR: {exc}")
        raise typer.Exit(code=1) from exc
    path = scores_path(run_dir)
    if check:
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            log(
                f"ERROR: {path} is not what scoring gives now; run `asr-eval score {record.run_id}`"
            )
            raise typer.Exit(code=1)
        log(f"{path} is up to date")
        return
    write_text_atomic(path, text)
    _score_table(json.loads(text))
    log(f"wrote {path}")


def _score_table(scores: dict[str, object]) -> None:
    from rich.table import Table

    table = Table(title=f"{scores['run_id']} ({scores['split']})")
    for column in ("Slice", "Metric", "Rate", "95% CI", "Utterances", "Clusters", "Notes"):
        table.add_column(column, no_wrap=column != "Notes")
    slices: dict[str, dict[str, object]] = scores["slices"]  # type: ignore[assignment]

    def pct(value: object) -> str:
        return "–" if value is None else f"{100 * float(value):.2f}"  # type: ignore[arg-type]

    for name, entry in slices.items():
        n: dict[str, object] = entry["n"]  # type: ignore[assignment]
        rows: list[dict[str, object]] = entry["rows"]  # type: ignore[assignment]
        shown = [row for row in rows if row["role"] != "sensitivity"]
        for index, row in enumerate(shown):
            notes = []
            if index == 0:
                if n["low_n"]:
                    notes.append("low-n")
                if entry["role"] != "reported":
                    notes.append(str(entry["role"]))
                if entry["empty_hypotheses"]:
                    notes.append(f"{entry['empty_hypotheses']} empty hypotheses")
                if entry["decode_language"] != entry["language"]:
                    notes.append(f"decoded as {entry['decode_language']}")
            table.add_row(
                name if index == 0 else "",
                str(row["name"]),
                pct(row["rate"]),
                f"{pct(row['low'])} to {pct(row['high'])}",
                str(n["utterances"]) if index == 0 else "",
                f"{n['clusters']} {n['cluster_kind']}s" if index == 0 else "",
                ", ".join(notes),
            )
    # A log file has no width: give the table room rather than rich's 80 columns.
    Console(width=None if sys.stdout.isatty() else 160).print(table)


@app.command("score")
def score_command(
    run_id: Annotated[str, typer.Argument(help="A run ID, as `asr-eval run` printed it.")],
    check: Annotated[
        bool,
        typer.Option(
            "--check", help="Write nothing: fail unless scores.json is what scoring gives now."
        ),
    ] = False,
    data_dir: DataDir = settings.DATA_DIR,
    manifests_dir: ManifestsDir = settings.MANIFESTS_DIR,
    results_dir: ResultsDir = settings.RESULTS_DIR,
) -> None:
    """Score a run's stored hypotheses and write its scores.json. Scoring again gives the
    same bytes. A test split is refused until its normalization rules are frozen."""
    from asr_eval.runs import RunError, find_run

    try:
        run_dir = find_run(results_dir, run_id)
    except RunError as exc:
        log(f"ERROR: {exc}")
        raise typer.Exit(code=1) from exc
    _write_scores(run_dir, data_dir=data_dir, manifests_dir=manifests_dir, check=check)


@app.command("compare")
def compare_command(
    baseline: Annotated[str, typer.Argument(help="The run ID to compare against.")],
    candidate: Annotated[str, typer.Argument(help="The run ID that is compared with it.")],
    gate: Annotated[
        bool,
        typer.Option(
            "--gate", help="Add the release gate's outcome per slice: PASS, FAIL or INCONCLUSIVE."
        ),
    ] = False,
    target: Annotated[
        list[str] | None,
        typer.Option(
            help="With --gate: the slices of the market a fix is for, as a name or glob."
            " Repeat for more. Adds SHIP or HOLD."
        ),
    ] = None,
    check: Annotated[
        bool,
        typer.Option(
            "--check", help="Write nothing: fail unless the stored comparison is what this gives."
        ),
    ] = False,
    data_dir: DataDir = settings.DATA_DIR,
    manifests_dir: ManifestsDir = settings.MANIFESTS_DIR,
    results_dir: ResultsDir = settings.RESULTS_DIR,
) -> None:
    """Compare two runs on the recordings they share, slice by slice: the candidate's error
    rate less the baseline's, with a paired bootstrap interval. The result is a file under
    results/comparisons/ (results/scratch/comparisons/ when either run is a scratch run),
    the same bytes every time. Both runs' hypotheses have to be on this machine."""
    import json

    from asr_eval.comparison import CompareError, comparison_path, comparison_text
    from asr_eval.config import load_metrics_config, load_slices_config
    from asr_eval.data.build import load_report
    from asr_eval.data.manifest import write_text_atomic
    from asr_eval.runner import PlanError
    from asr_eval.runs import RunError, find_run, read_record
    from asr_eval.scoring import NotFrozen, ScoreError

    try:
        baseline_dir = find_run(results_dir, baseline)
        candidate_dir = find_run(results_dir, candidate)
        before, after = read_record(baseline_dir), read_record(candidate_dir)
        text = comparison_text(
            baseline_dir,
            before,
            candidate_dir,
            after,
            slices_config=load_slices_config(),
            metrics_config=load_metrics_config(),
            report=load_report(manifests_dir),
            data_dir=data_dir,
            manifests_dir=manifests_dir,
            gate=gate,
            targets=tuple(target or ()),
        )
    except NotFrozen as exc:
        log(f"STOPPED: {exc}")
        raise typer.Exit(code=NEEDS_OPERATOR) from exc
    except (RunError, ScoreError, PlanError, CompareError) as exc:
        log(f"ERROR: {exc}")
        raise typer.Exit(code=1) from exc
    path = comparison_path(results_dir, before, after)
    if check:
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            log(f"ERROR: {path} is not what comparing the two runs gives now")
            raise typer.Exit(code=1)
        log(f"{path} is up to date")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, text)
    _comparison_table(json.loads(text))
    log(f"wrote {path}")


def _comparison_table(comparison: dict[str, object]) -> None:
    from rich.table import Table

    before: dict[str, object] = comparison["baseline"]  # type: ignore[assignment]
    after: dict[str, object] = comparison["candidate"]  # type: ignore[assignment]
    settings_: dict[str, object] = comparison["settings"]  # type: ignore[assignment]
    table = Table(
        title=f"{after['run_id']} against {before['run_id']} ({comparison['split']})",
        caption="Change: candidate less baseline, in points and relative to the baseline."
        " Positive is worse.",
    )
    columns = ["Slice", "Metric", "Baseline", "Candidate", "Change", "95% CI", "Relative"]
    columns += ["Gate"] if settings_["gate"] else []
    for column in [*columns, "Notes"]:
        table.add_column(column, no_wrap=column != "Notes")
    slices: dict[str, dict[str, object]] = comparison["slices"]  # type: ignore[assignment]

    def pct(value: object, signed: bool = False) -> str:
        if value is None:
            return "–"
        return f"{100 * float(value):+.2f}" if signed else f"{100 * float(value):.2f}"  # type: ignore[arg-type]

    for name, entry in slices.items():
        n: dict[str, object] = entry["n"]  # type: ignore[assignment]
        rows: list[dict[str, object]] = entry["rows"]  # type: ignore[assignment]
        gate: dict[str, object] | None = entry.get("gate")  # type: ignore[assignment]
        shown = [row for row in rows if row["role"] != "sensitivity"]
        for index, row in enumerate(shown):
            delta: dict[str, object] = row["delta"]  # type: ignore[assignment]
            relative: dict[str, object] = row["relative"]  # type: ignore[assignment]
            notes = []
            if index == 0:
                notes.append(f"{n['utterances']} utterances, {n['clusters']} {n['cluster_kind']}s")
                if n["low_n"]:
                    notes.append("low-n")
                if entry["role"] != "reported":
                    notes.append(str(entry["role"]))
                if gate and gate["clusters_to_settle"] is not None:
                    notes.append(
                        f"about {gate['clusters_to_settle']} clusters would settle it"
                        f" ({gate['estimate_caveat']})"
                    )
            cells = [
                name if index == 0 else "",
                str(row["name"]),
                pct(row["baseline"]),
                pct(row["candidate"]),
                pct(delta["point"], signed=True),
                f"{pct(delta['low'], signed=True)} to {pct(delta['high'], signed=True)}",
                f"{pct(relative['point'], signed=True)}%",
            ]
            if settings_["gate"]:
                cells.append(str(gate["outcome"]) if gate and index == 0 else "")
            table.add_row(*cells, ", ".join(notes))
    Console(width=None if sys.stdout.isatty() else 200).print(table)
    verdict: dict[str, object] | None = comparison["verdict"]  # type: ignore[assignment]
    if verdict:
        typer.echo(f"{verdict['verdict']}: {verdict['reason']}")
        if verdict["open_risks"]:
            typer.echo(f"open risks (INCONCLUSIVE): {', '.join(verdict['open_risks'])}")  # type: ignore[arg-type]
    elif settings_["gate"]:
        typer.echo("No SHIP or HOLD: a verdict needs the target market's slices (--target).")


@app.command("report")
def report_command(
    split: Annotated[
        str,
        typer.Option(
            help="test: docs/REPORT.md, the report that is committed. dev: a rendering for"
            " decisions, written under data/review/ and never committed."
        ),
    ] = "test",
    check: Annotated[
        bool,
        typer.Option("--check", help="Write nothing: fail unless the report is up to date."),
    ] = False,
    data_dir: DataDir = settings.DATA_DIR,
    results_dir: ResultsDir = settings.RESULTS_DIR,
    docs_dir: Annotated[
        Path, typer.Option(help="Where REPORT.md and figures/ go for the test split.")
    ] = settings.DOCS_DIR,
) -> None:
    """Build the report and its figures from what is committed under results/: run
    records, score files and comparison files. No number in it is typed, and building it
    twice gives the same bytes. A score file made under other versions or other frozen
    rules stops it, with the command that makes the file again."""
    from asr_eval.config import (
        load_metrics_config,
        load_models_config,
        load_published_config,
        load_slices_config,
    )
    from asr_eval.report import build, charts
    from asr_eval.report.data import ReportError, load
    from asr_eval.runs import RunError

    if split not in ("dev", "test"):
        log(f"ERROR: --split is dev or test, not {split!r}")
        raise typer.Exit(code=1)
    root = docs_dir if split == "test" else data_dir / "review" / "report-dev"
    paths = {"report_path": root / "REPORT.md", "figures_dir": root / "figures"}
    try:
        data = load(
            results_dir,
            slices=load_slices_config(),
            metrics=load_metrics_config(),
            models=load_models_config(),
            published=load_published_config(),
            split=split,  # type: ignore[arg-type]
        )
        figures = charts.figures(data)
        if check:
            stale = build.differing(data, figures, **paths)
            if stale:
                names = ", ".join(str(path) for path in stale)
                log(f"ERROR: not what the results give now: {names}. Run `make report`.")
                raise typer.Exit(code=1)
            log(f"{paths['report_path']} and its {len(figures)} figure(s) are up to date")
            return
        written = build.write(data, figures, **paths)
    except (ReportError, RunError) as exc:
        log(f"ERROR: {exc}")
        raise typer.Exit(code=1) from exc
    for path in written:
        log(f"wrote {path}")


@app.command("import-hyps")
def import_hyps_command(
    file: Annotated[
        Path, typer.Argument(help='JSON lines: {"id": ..., "text": ...} per recording.')
    ],
    system: Annotated[
        str, typer.Option(help="The outside system's name, e.g. mlx-whisper-small-4bit.")
    ],
    slices: Annotated[
        list[str],
        typer.Option(help="The slices the file covers in full: a name or glob. Repeat for more."),
    ],
    split: Annotated[str, typer.Option(help="dev or test.")] = "dev",
    lang: Annotated[
        str, typer.Option(help="forced or auto: how the outside system was given the language.")
    ] = "forced",
    meta: Annotated[
        Path | None,
        typer.Option(
            help="A JSON object the outside tool wrote: its settings, hardware and timings."
            " Recorded as it is in run.json, so nothing about a recording goes in it. Needed"
            " unless --scratch."
        ),
    ] = None,
    experiment: Annotated[
        bool, typer.Option("--experiment", help="Keep the run in results/experiments/.")
    ] = False,
    scratch: Annotated[
        bool, typer.Option("--scratch", help="Keep the run in results/scratch/ (gitignored).")
    ] = False,
    data_dir: DataDir = settings.DATA_DIR,
    manifests_dir: ManifestsDir = settings.MANIFESTS_DIR,
    results_dir: ResultsDir = settings.RESULTS_DIR,
) -> None:
    """Store transcripts made outside the harness as a run, and score them against the same
    manifests with the same code. Nothing is overwritten: the same file again is left alone.
    Test transcripts are refused (exit code 2) until their normalization rules are frozen."""

    from asr_eval.config import load_metrics_config, load_models_config, load_slices_config
    from asr_eval.models.imported import import_hyps, loads_strict
    from asr_eval.runner import PlanError, git_state
    from asr_eval.runs import RunError
    from asr_eval.scoring import NotFrozen

    if split not in ("dev", "test"):
        raise typer.BadParameter("split is dev or test")
    if lang not in ("forced", "auto"):
        raise typer.BadParameter("lang is forced or auto")
    try:
        described = {} if meta is None else loads_strict(meta.read_text(encoding="utf-8"))
        run_dir, record = import_hyps(
            file,
            system=system,
            patterns=slices,
            split=split,  # type: ignore[arg-type]
            lang=lang,  # type: ignore[arg-type]
            meta=described,
            kind="scratch" if scratch else "experiment" if experiment else "full",
            slices_config=load_slices_config(),
            models_config=load_models_config(),
            metrics_config=load_metrics_config(),
            data_dir=data_dir,
            manifests_dir=manifests_dir,
            results_dir=results_dir,
            today=date.today(),
            log=log,
            git=git_state(settings.PROJECT_ROOT),
        )
    except NotFrozen as exc:
        log(f"STOPPED: {exc}")
        raise typer.Exit(code=NEEDS_OPERATOR) from exc
    except (OSError, ValueError, PlanError, RunError) as exc:
        log(f"ERROR: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(f"run_id: {record.run_id}")
    typer.echo(f"folder: {run_dir}")
    _write_scores(run_dir, data_dir=data_dir, manifests_dir=manifests_dir)
