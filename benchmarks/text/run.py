"""How well does a program turn written Vietnamese into spoken words?

    python benchmarks/text/run.py --system vivut                      # a program that this file knows, see SYSTEMS
    python benchmarks/text/run.py --system my_package.text:normalize  # any function str -> str
    python benchmarks/text/run.py --command "node my_normalizer.js"   # any program: a JSON string per line in, one per line out
    python benchmarks/text/run.py --outputs my_outputs.jsonl          # readings made elsewhere: {"id": ..., "output": ...}
    python benchmarks/text/run.py --compare results/test/*.json       # a table of saved results

Only the standard library is needed, and the program that is tested.
"""

from __future__ import annotations

import argparse
import glob
import importlib
import json
import math
import random
import subprocess
import sys
import time
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from judge import accepts  # noqa: E402

HERE = Path(__file__).parent
Normalizer = Callable[[str], str]

# -- systems, each as its own documentation uses it ----------------------------------------------------


def _vivut() -> Normalizer:
    return importlib.import_module("vivut").normalize


def _sea_g2p() -> Normalizer:
    return importlib.import_module("sea_g2p").Normalizer(lang="vi").normalize


def _vietnormalizer() -> Normalizer:
    return importlib.import_module("vietnormalizer").VietnameseNormalizer().normalize


def _vifasttts() -> Normalizer:
    return importlib.import_module("vifasttts.frontend.normalizer").normalize_text


def _underthesea() -> Normalizer:
    """Made to correct the spelling of a text, not to read it aloud."""
    return importlib.import_module("underthesea").text_normalize


def _nothing() -> Normalizer:
    """The text as it is: how many sentences need no work at all."""
    return lambda text: text


SYSTEMS: dict[str, tuple[Callable[[], Normalizer], str]] = {  # name -> (loader, package whose version is reported)
    "vivut": (_vivut, "vivut"),
    "sea-g2p": (_sea_g2p, "sea-g2p"),
    "vietnormalizer": (_vietnormalizer, "vietnormalizer"),
    "vifasttts": (_vifasttts, "vifasttts"),
    "underthesea": (_underthesea, "underthesea"),
    "nothing": (_nothing, ""),
}


def load(name: str) -> tuple[Normalizer, str]:
    if name in SYSTEMS:
        loader, package = SYSTEMS[name]
        function = loader()
    else:
        module, _, attribute = name.partition(":")
        if not attribute:
            raise SystemExit(f"Unknown system {name!r}. Known: {', '.join(SYSTEMS)}; or module:function.")
        function, package = importlib.import_module(module), module.partition(".")[0]
        for part in attribute.split("."):
            function = getattr(function, part)
    try:
        return function, version(package) if package else ""
    except PackageNotFoundError:
        return function, ""


def ask_program(command: str, texts: list[str]) -> list[str]:
    lines = "".join(json.dumps(text, ensure_ascii=False) + "\n" for text in texts)
    done = subprocess.run(command, input=lines.encode("utf-8"), stdout=subprocess.PIPE, shell=True, check=True)
    outputs = [json.loads(line) for line in done.stdout.decode("utf-8").splitlines() if line.strip()]
    if len(outputs) != len(texts):
        raise SystemExit(f"The program gave {len(outputs)} lines for {len(texts)} sentences.")
    return outputs


# -- numbers -------------------------------------------------------------------------------------------


def interval(right: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson's 95% interval for a share, in percent."""
    if not n:
        return 0.0, 100.0
    p, k = right / n, z * z / n
    middle, half = (p + k / 2) / (1 + k), z * math.sqrt(p * (1 - p) / n + k / (4 * n)) / (1 + k)
    return 100 * (middle - half), 100 * (middle + half)


def difference(a: list[bool], b: list[bool], rounds: int = 10_000) -> tuple[float, float, float]:
    """How much better is a than b, in percentage points, with the 95% interval of a paired bootstrap."""
    steps = [int(x) - int(y) for x, y in zip(a, b)]
    rng, n = random.Random(0), len(steps)
    means = sorted(sum(rng.choices(steps, k=n)) / n for _ in range(rounds))
    return 100 * sum(steps) / n, 100 * means[int(0.025 * rounds)], 100 * means[int(0.975 * rounds)]


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def by_category(rows: list[dict], right: dict[str, bool]) -> dict[str, tuple[int, int]]:
    counts: dict[str, tuple[int, int]] = {}
    for row in rows:
        good, n = counts.get(row["category"], (0, 0))
        counts[row["category"]] = (good + right[row["id"]], n + 1)
    return counts


def show(rows: list[dict], result: dict) -> None:
    right = result["right"]
    for category, (good, n) in by_category(rows, right).items():
        low, high = interval(good, n)
        print(f"{category:12} {good:3}/{n:<3} {100 * good / n:5.1f}%   ({low:.0f}-{high:.0f})")
    good, n = sum(right.values()), len(right)
    low, high = interval(good, n)
    print(
        f"{'all':12} {good:3}/{n:<3} {100 * good / n:5.1f}%   ({low:.1f}-{high:.1f})   {result.get('ms_per_sentence', 0):.2f} ms per sentence"
    )


def compare(rows: list[dict], results: list[dict]) -> None:
    """Markdown: a row for every category, a column for every system; the first system is compared with the others."""
    print("| | " + " | ".join(r["system"] for r in results) + " |")
    print("|---" + "|---:" * len(results) + "|")
    tables = [by_category(rows, r["right"]) for r in results]
    for category, (_, n) in tables[0].items():
        print(f"| {category} ({n}) | " + " | ".join(f"{100 * t[category][0] / n:.0f}%" for t in tables) + " |")
    cells = []
    for r in results:
        good, n = sum(r["right"].values()), len(r["right"])
        low, high = interval(good, n)
        cells.append(f"**{100 * good / n:.1f}%** ({low:.1f}-{high:.1f})")
    print(f"| **all ({len(rows)})** | " + " | ".join(cells) + " |")
    first = [results[0]["right"][row["id"]] for row in rows]
    print()
    for other in results[1:]:
        d, low, high = difference(first, [other["right"][row["id"]] for row in rows])
        print(f"{results[0]['system']} minus {other['system']}: {d:+.1f} points ({low:+.1f} to {high:+.1f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", default="test", help="test (default) or dev, or a file in the same format")
    parser.add_argument("--system", help=f"{', '.join(SYSTEMS)}, or module:function")
    parser.add_argument("--command", help="a program that reads and writes one JSON string per line")
    parser.add_argument("--outputs", type=Path, help="readings that were made elsewhere")
    parser.add_argument("--compare", nargs="+", metavar="RESULT", help="saved results")
    parser.add_argument("--category", nargs="+", help="only these categories")
    parser.add_argument("--name", help="how the system is called in the result")
    parser.add_argument("--save", type=Path, help="write the result here (JSON)")
    parser.add_argument("--errors", action="store_true", help="show the sentences that were read wrongly")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    rows = read(Path(args.part) if args.part.endswith(".jsonl") else HERE / f"{args.part}.jsonl")
    if args.compare:
        files = [name for pattern in args.compare for name in (sorted(glob.glob(pattern)) or [pattern])]
        return compare(rows, [json.loads(Path(f).read_text(encoding="utf-8")) for f in files])
    if args.category:
        rows = [row for row in rows if row["category"] in args.category]
    texts, release, start = [row["text"] for row in rows], "", time.perf_counter()
    if args.command:
        outputs = ask_program(args.command, texts)
    elif args.outputs:
        made = {row["id"]: row["output"] for row in read(args.outputs)}
        outputs = [made[row["id"]] for row in rows]
    elif args.system:
        function, release = load(args.system)
        function("Xin chào.")  # whatever is loaded late is not part of the time
        start = time.perf_counter()
        outputs = [function(text) for text in texts]
    else:
        parser.error("one of --system, --command, --outputs or --compare is needed")
    seconds = time.perf_counter() - start

    right = {row["id"]: accepts(row["accept"], output) for row, output in zip(rows, outputs)}
    result = {
        "system": args.name or args.system or args.command or str(args.outputs),
        "version": release,
        "part": args.part,
        "date": time.strftime("%Y-%m-%d"),
        "sentences": len(rows),
        "correct": sum(right.values()),
        "ms_per_sentence": round(1000 * seconds / len(rows), 3),
        "right": right,
        "outputs": {row["id"]: output for row, output in zip(rows, outputs)},
    }
    if args.errors:
        for row in rows:
            if not right[row["id"]]:
                print(
                    f"{row['id']}: {row['text']!r}\n    said    {result['outputs'][row['id']]!r}\n    accept  {row['accept']}"
                )
    show(rows, result)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
