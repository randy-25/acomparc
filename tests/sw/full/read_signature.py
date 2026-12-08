"""Read full inference verification and counters from Spike or the Wally trace."""

import argparse
import sys
from pathlib import Path


def decode(words, cases):
    if len(words) != 4 + 2 * cases:
        raise ValueError("Unexpected XREQUANT full-inference signature length")
    if words[:3] != [0x5852455146554C4C, cases, 1] or words[-1] != 0x584652454E442121:
        raise ValueError("Full-inference self-check failed or signature is invalid")
    measurements = list(zip(words[3:-1:2], words[4:-1:2]))
    if any(instret <= 0 or cycles <= 0 for instret, cycles in measurements):
        raise ValueError("Missing or nonpositive full-inference counters")
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("spike", "wally"))
    parser.add_argument("path", type=Path)
    parser.add_argument("backend")
    parser.add_argument("cases", type=int, choices=range(9))
    args = parser.parse_args()

    benchmark = Path(__file__).resolve().parents[3] / "experiments/xrequant_reg/benchmark"
    sys.path.insert(0, str(benchmark))
    from report import compact_words, signature_words

    read = signature_words if args.engine == "spike" else compact_words
    try:
        measurements = decode(read(args.path), args.cases)
    except (OSError, ValueError) as error:
        parser.exit(1, f"FAIL: {error}\n")
    for case, (instructions, cycles) in enumerate(measurements):
        print(f"PROFILE,{args.backend},{case},-1,chain,{instructions}")
        if args.engine == "wally":
            print(f"PROFILE_CYCLES,{args.backend},{case},-1,chain,{cycles}")
    print(f"PASS: {args.engine} backend={args.backend}; full-inference self-check")


if __name__ == "__main__":
    main()
