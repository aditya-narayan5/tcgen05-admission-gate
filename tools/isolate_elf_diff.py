#!/usr/bin/env python3
"""
Compare per-kernel EIATTR metadata and inspect SASS in a CUDA binary.

Requires:
    Python 3.9+
    cuobjdump on PATH, or --cuobjdump /path/to/cuobjdump

No third-party Python packages are needed.
"""

import argparse
import csv
import json
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


class AnalysisError(Exception):
    pass


def warn(message):
    print(f"WARNING: {message}", file=sys.stderr)


@dataclass
class Image:
    index: int
    text: str
    arch: str
    identifier: str


# cuobjdump commonly separates embedded ELF images using this heading.
ELF_IMAGE_HEADER = re.compile(
    r"^[ \t]*Fatbin elf code:[ \t]*\r?$",
    re.MULTILINE | re.IGNORECASE,
)

OTHER_FATBIN_HEADER = re.compile(
    r"^[ \t]*Fatbin (?!elf\b)[^\n]*:[ \t]*\r?$",
    re.MULTILINE | re.IGNORECASE,
)

INFO_SECTION = re.compile(
    r"^\s*\.?nv\.info\.(?P<kernel>[^\s:]+)\s*:?\s*$"
)

# Used to terminate a .nv.info.<kernel> section.
SECTION_HEADER = re.compile(
    r"^\s*\.[A-Za-z_][A-Za-z0-9_.$@-]*\s*:?\s*$"
)

GLOBAL_INFO_SECTION = re.compile(r"^\s*\.?nv\.info\s*:?\s*$")

ATTRIBUTE_LINE = re.compile(
    r"^\s*Attribute\s*:\s*(EIATTR_[A-Za-z0-9_]+)\s*$"
)

FORMAT_LINE = re.compile(
    r"^\s*Format\s*:\s*(EIFMT_[A-Za-z0-9_]+)\s*$"
)

VALUE_LINE = re.compile(r"^\s*Value\s*:\s*(.*?)\s*$")

RECORD_NUMBER = re.compile(
    r"^\s*<(?:0x[0-9a-fA-F]+|\d+)>\s*:?\s*$"
)

DECORATION = re.compile(r"^\s*[-=]+\s*$")

FUNCTION_LINE = re.compile(
    r"^\s*Function\s*:\s*(\S+)\s*$"
)


def run_tool(executable, option, binary):
    command = [executable, option, str(binary)]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError:
        raise AnalysisError(
            f"Tool not found: {executable!r}. "
            "Install the CUDA binary utilities or use --cuobjdump."
        )
    except OSError as exc:
        raise AnalysisError(f"Could not execute {executable!r}: {exc}")

    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise AnalysisError(
            f"{' '.join(command)} failed with exit code "
            f"{result.returncode}:\n{detail}"
        )

    if result.stderr.strip():
        warn(f"{option} wrote to stderr:\n{result.stderr.strip()}")

    if not result.stdout.strip():
        raise AnalysisError(f"{' '.join(command)} produced no output.")

    return result.stdout


def split_images(text):
    headers = list(ELF_IMAGE_HEADER.finditer(text))
    blocks = []

    if headers:
        for i, header in enumerate(headers):
            end = (
                headers[i + 1].start()
                if i + 1 < len(headers)
                else len(text)
            )
            block = text[header.end():end]

            # Do not include a later PTX block in this ELF image.
            other = OTHER_FATBIN_HEADER.search(block)
            if other:
                block = block[:other.start()]

            blocks.append(block)
    else:
        # A standalone cubin may not have the fatbinary wrapper.
        if re.search(r"^\s*Fatbin\b", text, re.MULTILINE):
            raise AnalysisError(
                "Found a Fatbin heading but no recognized ELF-image "
                "heading. This output format needs inspection."
            )
        blocks = [text]

    images = []
    for index, block in enumerate(blocks):
        arch_match = re.search(
            r"^\s*arch\s*=\s*(.*?)\s*$", block, re.MULTILINE
        )
        identifier_match = re.search(
            r"^\s*identifier\s*=\s*(.*?)\s*$", block, re.MULTILINE
        )
        images.append(
            Image(
                index=index,
                text=block,
                arch=arch_match.group(1) if arch_match else "",
                identifier=(
                    identifier_match.group(1)
                    if identifier_match
                    else ""
                ),
            )
        )
    return images


def print_images(images):
    print("ELF images (zero-based indexes):")
    for image in images:
        print(
            f"  [{image.index}] "
            f"arch={image.arch or '<unknown>'} "
            f"identifier={image.identifier or '<unspecified>'}"
        )


def extract_info_sections(text):
    """Return kernel symbol -> raw .nv.info.<kernel> section lines."""
    sections = {}
    current = None

    for line in text.splitlines():
        match = INFO_SECTION.match(line)
        if match:
            kernel = match.group("kernel")
            if kernel in sections:
                raise AnalysisError(
                    f"Duplicate metadata section for {kernel!r} "
                    "within one image; refusing to merge it."
                )
            sections[kernel] = []
            current = kernel
            continue

        if SECTION_HEADER.match(line) or GLOBAL_INFO_SECTION.match(line):
            current = None
            continue

        if current is not None:
            sections[current].append(line)

    if not sections:
        raise AnalysisError(
            "No recognizable .nv.info.<kernel> sections were found. "
            "Inspect the saved ELF output; this cuobjdump format may "
            "need an adjusted section-header parser."
        )

    return sections


def normalize_text(text):
    # Preserve meaning and numeric spelling; normalize whitespace only.
    return " ".join(text.split())


def parse_attributes(kernel, lines):
    """
    Return attribute name -> tuple of values.

    A tuple preserves repeated occurrences of the same EIATTR entry.
    Structured/multi-line values are preserved as normalized text.
    """
    attributes = defaultdict(list)
    current_attr = None
    current_format = None
    value_parts = []
    saw_value_line = False

    def finish_record():
        nonlocal current_attr, current_format
        nonlocal value_parts, saw_value_line

        if current_attr is None:
            return

        if current_format is None:
            raise AnalysisError(
                f"{kernel}: {current_attr} has no recognized Format line."
            )

        nonempty_parts = [part for part in value_parts if part]
        if nonempty_parts:
            value = " | ".join(nonempty_parts)
        elif current_format == "EIFMT_NVAL":
            # A presence-only attribute is not an absent attribute.
            value = "<present:EIFMT_NVAL>"
        else:
            detail = "empty" if saw_value_line else "missing"
            raise AnalysisError(
                f"{kernel}: {current_attr} has a {detail} value "
                f"with format {current_format}. Inspect the raw output."
            )

        attributes[current_attr].append(value)
        current_attr = None
        current_format = None
        value_parts = []
        saw_value_line = False

    for line in lines:
        stripped = line.strip()
        if not stripped or DECORATION.match(line):
            continue

        match = ATTRIBUTE_LINE.match(line)
        if match:
            finish_record()
            current_attr = match.group(1)
            continue

        if RECORD_NUMBER.match(line):
            finish_record()
            continue

        # Do not silently swallow an unsupported Attribute spelling.
        if re.match(r"^\s*Attribute\b", line):
            raise AnalysisError(
                f"{kernel}: unsupported attribute header: {stripped}"
            )

        if current_attr is None:
            raise AnalysisError(
                f"{kernel}: unexpected text outside an EIATTR record: "
                f"{stripped}"
            )

        match = FORMAT_LINE.match(line)
        if match:
            if current_format is not None:
                raise AnalysisError(
                    f"{kernel}: duplicate Format line for {current_attr}."
                )
            current_format = match.group(1)
            continue

        match = VALUE_LINE.match(line)
        if match:
            saw_value_line = True
            value_parts.append(normalize_text(match.group(1)))
            continue

        if re.match(r"^\s*Format\b", line):
            raise AnalysisError(
                f"{kernel}: unsupported format line: {stripped}"
            )

        if current_format is None:
            raise AnalysisError(
                f"{kernel}: unexpected text before the Format line: "
                f"{stripped}"
            )

        # Preserve unfamiliar structured fields and continuation lines.
        value_parts.append(normalize_text(line))

    finish_record()

    if not attributes:
        raise AnalysisError(
            f"{kernel}: its metadata section contained no parsed EIATTR "
            "entries. Refusing to treat this as an empty attribute set."
        )

    return dict(attributes)


def resolve_kernel(selector, kernels):
    """
    Prefer an exact symbol; otherwise require one case-insensitive
    substring match. This works with tmem_isolate_* inside mangled names.
    """
    if selector in kernels:
        return selector

    matches = [
        kernel for kernel in kernels
        if selector.casefold() in kernel.casefold()
    ]

    if not matches:
        raise AnalysisError(
            f"No kernel matches {selector!r}. Available kernels:\n  "
            + "\n  ".join(sorted(kernels))
        )

    if len(matches) > 1:
        raise AnalysisError(
            f"Kernel selector {selector!r} is ambiguous:\n  "
            + "\n  ".join(sorted(matches))
        )

    return matches[0]


def select_kernels(sections, args):
    names = sorted(sections)

    if args.kernel:
        selected = {
            resolve_kernel(selector, names)
            for selector in args.kernel
        }
    else:
        try:
            expression = re.compile(args.kernel_regex)
        except re.error as exc:
            raise AnalysisError(f"Invalid --kernel-regex: {exc}")
        selected = {
            kernel for kernel in names if expression.search(kernel)
        }

    if not selected:
        raise AnalysisError(
            "No isolate kernels matched. Use --kernel-regex or "
            "repeat --kernel with full symbols or unique substrings."
        )

    # Resolve the baseline among selected kernels first, so unrelated
    # kernels elsewhere in the binary do not create ambiguity.
    baseline_candidates = [
        kernel for kernel in selected
        if kernel == args.baseline
        or args.baseline.casefold() in kernel.casefold()
    ]
    baseline = resolve_kernel(
        args.baseline,
        baseline_candidates if baseline_candidates else names,
    )
    selected.add(baseline)

    return sorted(selected), baseline


def display_value(values):
    if values is None:
        return ""
    if len(values) == 1:
        return values[0]
    # JSON makes repeated records unambiguous inside a single CSV cell.
    return json.dumps(list(values), ensure_ascii=False)


def write_comparison(path, kernels, baseline, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    reference = metadata[baseline]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["kernel", "attribute", "value", "ref_value", "status"]
        )

        for kernel in kernels:
            current = metadata[kernel]
            differences = []
            counts = defaultdict(int)

            for attribute in sorted(set(reference) | set(current)):
                value = current.get(attribute)
                ref_value = reference.get(attribute)

                if attribute not in reference:
                    status = "added"
                elif attribute not in current:
                    status = "removed"
                elif value == ref_value:
                    status = "same"
                else:
                    status = "changed"

                counts[status] += 1
                writer.writerow([
                    kernel,
                    attribute,
                    display_value(value),
                    display_value(ref_value),
                    status,
                ])

                if status != "same":
                    differences.append(
                        (
                            attribute,
                            status,
                            display_value(ref_value)
                            if ref_value is not None else "<missing>",
                            display_value(value)
                            if value is not None else "<missing>",
                        )
                    )

            print(f"\n{kernel}")
            print(
                "  "
                + ", ".join(
                    f"{status}={counts[status]}"
                    for status in ("same", "added", "removed", "changed")
                )
            )
            for attribute, status, old, new in differences:
                print(f"  {status:7} {attribute}: {old} -> {new}")

    print(f"\nCSV written: {path}")


def parse_sass_functions(text):
    functions = {}
    current = None

    for line in text.splitlines():
        match = FUNCTION_LINE.match(line)
        if match:
            current = match.group(1)
            if current in functions:
                raise AnalysisError(
                    f"Duplicate SASS Function block for {current!r} "
                    "within one image."
                )
            functions[current] = []
        elif current is not None:
            functions[current].append(line)

    if not functions:
        raise AnalysisError(
            "No recognizable SASS 'Function : <symbol>' blocks found. "
            "Inspect the saved SASS output."
        )

    return functions


def load_patterns(path, kernels):
    if path is None:
        warn(
            "No --patterns file supplied. SASS will be extracted, but "
            "instruction-survival checks cannot be performed."
        )
        return {}

    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AnalysisError(f"Cannot read pattern configuration: {exc}")

    if not isinstance(config, dict):
        raise AnalysisError(
            "The pattern configuration must be a JSON object mapping "
            "kernel selectors to regex strings or lists of regex strings."
        )

    result = {}
    for selector, patterns in config.items():
        kernel = resolve_kernel(selector, kernels)

        if kernel in result:
            raise AnalysisError(
                f"Multiple pattern selectors resolve to {kernel!r}."
            )

        if isinstance(patterns, str):
            patterns = [patterns]

        if (
            not isinstance(patterns, list)
            or not patterns
            or not all(
                isinstance(pattern, str) and pattern.strip()
                for pattern in patterns
            )
        ):
            raise AnalysisError(
                f"{selector!r}: provide a nonempty regex string "
                "or nonempty list of regex strings."
            )

        compiled = []
        for pattern in patterns:
            try:
                compiled.append(re.compile(pattern))
            except re.error as exc:
                raise AnalysisError(
                    f"{selector!r}: invalid regex {pattern!r}: {exc}"
                )
        result[kernel] = compiled

    return result


def instruction_text(line):
    """
    Exclude cuobjdump address/encoding comments from pattern matching.
    Keep the original line for display.
    """
    text = re.sub(r"/\*.*?\*/", "", line)
    text = text.split("//", 1)[0].strip()

    # Avoid matching Function metadata and other noninstruction lines.
    # NVIDIA disassembly normally terminates instructions with ';'.
    return text if ";" in text else ""


def check_sass(kernels, functions, patterns, context):
    print("\nSASS instruction checks:")

    for kernel in kernels:
        print(f"\n{kernel}")

        if kernel not in functions:
            warn(
                f"{kernel}: no SASS Function block found; "
                "instruction survival is unverified."
            )
            continue

        lines = functions[kernel]
        expected = patterns.get(kernel)
        if not expected:
            warn(
                f"{kernel}: no expected instruction patterns configured; "
                "instruction survival is unverified."
            )
            continue

        searchable = [instruction_text(line) for line in lines]
        matched_lines = set()

        for pattern in expected:
            hits = [
                index
                for index, text in enumerate(searchable)
                if text and pattern.search(text)
            ]

            if hits:
                print(
                    f"  PRESENT: {pattern.pattern!r} "
                    f"({len(hits)} matching instruction lines)"
                )
                matched_lines.update(hits)
            else:
                print(f"  NOT FOUND: {pattern.pattern!r}")
                warn(
                    f"{kernel}: expected pattern "
                    f"{pattern.pattern!r} was not found. The intended "
                    "isolated-instruction comparison may be invalid. "
                    "Possible explanations include optimization, "
                    "different instruction lowering/spelling, or an "
                    "incorrect pattern."
                )

        if not matched_lines:
            continue

        # Merge overlapping context windows.
        windows = []
        for index in sorted(matched_lines):
            start = max(0, index - context)
            end = min(len(lines), index + context + 1)
            if windows and start <= windows[-1][1]:
                windows[-1][1] = max(windows[-1][1], end)
            else:
                windows.append([start, end])

        print("  Matching instructions and surrounding SASS:")
        for window_index, (start, end) in enumerate(windows):
            if window_index:
                print("    ...")
            for index in range(start, end):
                marker = ">" if index in matched_lines else " "
                print(f"  {marker} {index + 1:5}: {lines[index]}")


def verify_image_alignment(elf_images, sass_images):
    if len(elf_images) != len(sass_images):
        raise AnalysisError(
            "ELF and SASS dumps contain different numbers of images. "
            "Refusing to associate them by index. Extract the desired "
            "standalone cubin and rerun the script."
        )

    for elf, sass in zip(elf_images, sass_images):
        if (
            elf.arch != sass.arch
            or elf.identifier != sass.identifier
        ):
            raise AnalysisError(
                f"ELF/SASS image headers differ at index {elf.index}. "
                "Refusing to compare potentially different images. "
                "Extract a standalone cubin and rerun."
            )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare isolate-kernel EIATTR metadata and inspect SASS."
        )
    )
    parser.add_argument("binary", type=Path)
    parser.add_argument("--cuobjdump", default="cuobjdump")
    parser.add_argument(
        "--baseline",
        default="RELINQUISH_ONLY",
        help="Full symbol or unique case-insensitive substring.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--kernel-regex",
        default="tmem_isolate_",
        help="Regex searched inside full kernel symbols.",
    )
    selection.add_argument(
        "--kernel",
        action="append",
        help=(
            "Select a full symbol or unique substring; repeat as needed. "
            "The baseline is also included."
        ),
    )
    parser.add_argument(
        "--patterns",
        type=Path,
        help="JSON mapping kernel selectors to expected SASS regexes.",
    )
    parser.add_argument(
        "--image",
        type=int,
        help="Zero-based ELF image index; required for multiple images.",
    )
    parser.add_argument("--list-images", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("isolate_eiattr.csv"),
    )
    parser.add_argument(
        "--dump-dir",
        type=Path,
        default=Path("isolate_dumps"),
    )
    parser.add_argument("--context", type=int, default=6)
    args = parser.parse_args()

    if not args.binary.is_file():
        raise AnalysisError(f"Not a regular file: {args.binary}")
    if args.context < 0:
        raise AnalysisError("--context must be nonnegative.")

    # Resolve the path so a filename beginning with '-' cannot be
    # interpreted as an option by cuobjdump.
    binary = args.binary.resolve()
    args.dump_dir.mkdir(parents=True, exist_ok=True)

    elf_text = run_tool(args.cuobjdump, "-elf", binary)
    (args.dump_dir / "cuobjdump.elf.txt").write_text(
        elf_text, encoding="utf-8"
    )
    elf_images = split_images(elf_text)

    if args.list_images:
        print_images(elf_images)
        return

    if args.image is None:
        if len(elf_images) != 1:
            print_images(elf_images)
            raise AnalysisError(
                "Multiple ELF images found. Rerun with --image INDEX "
                "to compare kernels within exactly one image."
            )
        image_index = 0
    else:
        image_index = args.image

    if not 0 <= image_index < len(elf_images):
        raise AnalysisError(
            f"--image must be between 0 and {len(elf_images) - 1}."
        )

    image = elf_images[image_index]
    sections = extract_info_sections(image.text)
    kernels, baseline = select_kernels(sections, args)

    print(
        f"Selected image [{image_index}]: "
        f"arch={image.arch or '<unknown>'}, "
        f"identifier={image.identifier or '<unspecified>'}"
    )
    print(f"Baseline: {baseline}")
    print(f"Selected kernels: {len(kernels)}")

    metadata = {
        kernel: parse_attributes(kernel, sections[kernel])
        for kernel in kernels
    }
    patterns = load_patterns(args.patterns, kernels)

    sass_text = run_tool(args.cuobjdump, "-sass", binary)
    (args.dump_dir / "cuobjdump.sass.txt").write_text(
        sass_text, encoding="utf-8"
    )
    sass_images = split_images(sass_text)
    verify_image_alignment(elf_images, sass_images)

    functions = parse_sass_functions(sass_images[image_index].text)

    # Perform all fatal parsing/configuration checks before writing CSV.
    write_comparison(args.output, kernels, baseline, metadata)
    check_sass(kernels, functions, patterns, args.context)

    print(
        "\nInterpretation: pattern matches establish instruction presence "
        "in the kernel, not reachability or membership in the intended "
        "conditional region. Inspect surrounding control flow and source "
        "as needed. SASS alone cannot establish that your runtime inputs "
        "never take a branch."
    )
    print(f"Raw tool output saved in: {args.dump_dir}")


if __name__ == "__main__":
    try:
        main()
    except (AnalysisError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)