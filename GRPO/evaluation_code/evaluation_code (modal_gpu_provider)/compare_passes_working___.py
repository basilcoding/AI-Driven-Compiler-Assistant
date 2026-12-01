#!/usr/bin/env python3
"""
Strict comparison of two models' LLVM pass pipelines.

Every response gets exactly one status:
  ok                 pipeline parsed, opt succeeded, instructions counted
  no_think_close     no </think> (generation truncated while thinking)
  no_answer          </think> present but no <answer> tag
  unclosed_answer    <answer> opened but never closed (truncated)
  bad_pass_name      answer contained something that isn't a pass name
  empty_list         answer parsed but contained no passes
  timeout / crash    opt timed out / returned non-zero
  infra              CompilerGym failed to measure the output

Only "ok" counts as a valid compilation and can beat -Oz.
Use --lenient to salvage truncated answers (drops the cut-off last pass).
"""
import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import warnings
from collections import Counter
from typing import List, Optional, Tuple

warnings.filterwarnings("ignore", category=FutureWarning, module="networkx")

DEFAULT_OPT = os.path.expanduser("~/BigStorage/rlc-project/llvm-10-toolchain/bin/opt")
OPT_TIMEOUT = 30.0

THINK_CLOSE = "</think>"
ANSWER_RE = re.compile(r"<answer\s*>(.*?)</answer\s*>", re.DOTALL | re.IGNORECASE)
ANSWER_OPEN_RE = re.compile(r"<answer\s*>", re.IGNORECASE)
PASS_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
STRAY = "[]'\"`() "


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def _clean(name: str) -> str:
    return str(name).strip().strip(STRAY).strip().lstrip("-")


def parse_passes(text: str, lenient: bool = False) -> Tuple[List[str], str]:
    """Return (passes, status). status == 'ok' means the format is valid."""
    idx = text.rfind(THINK_CLOSE)
    if idx == -1 and not lenient:
        return [], "no_think_close"
    post = text[idx + len(THINK_CLOSE):] if idx != -1 else text

    matches = ANSWER_RE.findall(post)
    if matches:
        raw = matches[-1].strip()
        names: Optional[list] = None
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                names = parsed
        except json.JSONDecodeError:
            pass
        if names is None:
            names = re.split(r"[,\n]", raw)
        cleaned = [_clean(n) for n in names]
        cleaned = [n for n in cleaned if n]
    else:
        opens = list(ANSWER_OPEN_RE.finditer(post))
        if not opens:
            return [], "no_answer"
        if not lenient:
            return [], "unclosed_answer"
        # Salvage: only fully quoted tokens, so a cut-off last item is dropped.
        tail = post[opens[-1].end():]
        cleaned = [_clean(n) for n in re.findall(r'"([^"]+)"', tail)]
        cleaned = [n for n in cleaned if n]

    if not cleaned:
        return [], "empty_list"
    if not all(PASS_NAME_RE.match(n) for n in cleaned):
        return [], "bad_pass_name"
    return cleaned, "ok"


# ---------------------------------------------------------------------------
# Compilation / measurement
# ---------------------------------------------------------------------------
def run_opt(in_ll: str, out_ll: str, passes: List[str], opt_bin: str) -> str:
    cmd = [opt_bin] + [f"-{p}" for p in passes] + [in_ll, "-S", "-o", out_ll]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=OPT_TIMEOUT)
    except subprocess.TimeoutExpired:
        return "timeout"
    except Exception:
        return "infra"
    return "ok" if proc.returncode == 0 else "crash"


def count_instructions(ll_path: str, env) -> int:
    env.reset(benchmark=env.make_benchmark(ll_path))
    return int(env.observation["IrInstructionCount"])


def evaluate_response(text, base_ir, tmpdir, tag, env, opt_bin, lenient):
    """Return (passes, status, count_or_None)."""
    passes, status = parse_passes(text, lenient)
    if status != "ok":
        return passes, status, None
    out_ll = os.path.join(tmpdir, f"out_{tag}.ll")
    status = run_opt(base_ir, out_ll, passes, opt_bin)
    if status != "ok":
        return passes, status, None
    try:
        return passes, "ok", count_instructions(out_ll, env)
    except Exception:
        return passes, "infra", None
    finally:
        if os.path.exists(out_ll):
            os.remove(out_ll)


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------
def load(path):
    with open(path) as f:
        return {d["filename"]: d for d in json.load(f) if "filename" in d}


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-a", "--file-a", required=True)
    ap.add_argument("-b", "--file-b", required=True)
    ap.add_argument("--name-a", default=None)
    ap.add_argument("--name-b", default=None)
    ap.add_argument("-o", "--csv-out", required=True)
    ap.add_argument("--opt-bin", default=DEFAULT_OPT)
    ap.add_argument("--lenient", action="store_true",
                    help="salvage truncated/untagged responses (reported as ok)")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    opt_bin = args.opt_bin
    if not os.path.exists(opt_bin):
        raise SystemExit(f"opt not found at {opt_bin}. Refusing to fall back to a "
                         f"different LLVM version (system opt: {shutil.which('opt')}).")

    import compiler_gym
    from tqdm import tqdm

    name_a = args.name_a or os.path.splitext(os.path.basename(args.file_a))[0]
    name_b = args.name_b or os.path.splitext(os.path.basename(args.file_b))[0]
    data_a, data_b = load(args.file_a), load(args.file_b)
    keys = sorted(set(data_a) & set(data_b))
    if args.limit:
        keys = keys[: args.limit]
    if not keys:
        raise SystemExit("No common benchmarks.")

    mismatched_oz = [k for k in keys if data_a[k].get("oz_count") != data_b[k].get("oz_count")]
    print(f"\nA: {args.file_a} ({len(data_a)} entries) -> '{name_a}'")
    print(f"B: {args.file_b} ({len(data_b)} entries) -> '{name_b}'")
    print(f"Common benchmarks: {len(keys)} | parsing: {'lenient' if args.lenient else 'strict'}")
    print(f"oz_count mismatches between files: {len(mismatched_oz)}"
          + ("  <-- inputs may not be comparable!" if mismatched_oz else ""))
    print(f"opt: {opt_bin}\n")

    rows = []
    st = {n: Counter() for n in (name_a, name_b)}
    beat_oz = Counter()
    ratios = {name_a: [], name_b: []}
    a_wins = b_wins = ties = both_failed = 0
    regress = Counter()  # valid but worse than unoptimized

    with compiler_gym.make("llvm-v0") as env, tempfile.TemporaryDirectory() as tmp:
        for key in tqdm(keys, desc="Evaluating"):
            oz = data_a[key].get("oz_count", 0)
            try:
                env.reset(benchmark=key)
                base_count = int(env.observation["IrInstructionCount"])
                ir = env.observation["Ir"]
            except Exception as e:
                tqdm.write(f"[!] skipping {key}: {e}")
                continue
            base_ir = os.path.join(tmp, "base.ll")
            with open(base_ir, "w") as f:
                f.write(str(ir))

            res = {}
            for tag, name, data in (("a", name_a, data_a), ("b", name_b, data_b)):
                res[name] = evaluate_response(data[key].get("model_response", ""),
                                              base_ir, tmp, tag, env, opt_bin, args.lenient)
                passes, status, count = res[name]
                st[name][status] += 1
                if count is not None:
                    if count < oz:
                        beat_oz[name] += 1
                    if count > base_count:
                        regress[name] += 1
                    if oz > 0:
                        ratios[name].append(count / oz)

            ca, cb = res[name_a][2], res[name_b][2]
            if ca is None and cb is None:
                both_failed += 1
            elif cb is None or (ca is not None and ca < cb):
                a_wins += 1
            elif ca is None or cb < ca:
                b_wins += 1
            else:
                ties += 1

            rows.append({
                "filename": key, "oz_count": oz, "base_count": base_count,
                "a_name": name_a, "a_status": res[name_a][1],
                "a_passes": json.dumps(res[name_a][0]), "a_count": ca,
                "b_name": name_b, "b_status": res[name_b][1],
                "b_passes": json.dumps(res[name_b][0]), "b_count": cb,
            })

    with open(args.csv_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    print("\n" + "=" * 70)
    print(f"FINAL EVALUATION SUMMARY  ({n} benchmarks)")
    print("=" * 70)
    for name in (name_a, name_b):
        valid = st[name]["ok"]
        print(f"\n[{name}]")
        print(f"  Valid compilations : {valid} / {n}")
        print(f"  Beat -Oz           : {beat_oz[name]} / {n}")
        print(f"  Worse than unopt.  : {regress[name]}")
        print(f"  Geomean count/Oz   : {geomean(ratios[name]):.4f}  (lower is better)")
        fails = {k: v for k, v in st[name].items() if k != 'ok'}
        print(f"  Failure breakdown  : {fails if fails else 'none'}")
    print("\n[HEAD-TO-HEAD]  (a valid result beats a failure)")
    print(f"  {name_a} better: {a_wins}")
    print(f"  {name_b} better: {b_wins}")
    print(f"  Ties           : {ties}")
    print(f"  Both failed    : {both_failed}")
    winner = name_a if a_wins > b_wins else name_b if b_wins > a_wins else "tie"
    print(f"\nWinner (by head-to-head): {winner}")
    print("=" * 70)
    print(f"CSV written to {args.csv_out}")


if __name__ == "__main__":
    main()
    
    
    
    
    
# code (modal_gpu_provider)$ uv run python compare_passes.py -a 'result_sft_trained(1662).json' -b 'results_grpo_trained(1662).json' \
#     --name-a SFT --name-b GRPO -o comparison_2.csv

# A: result_sft_trained(1662).json (1662 entries) -> 'SFT'
# B: results_grpo_trained(1662).json (1662 entries) -> 'GRPO'
# Common benchmarks: 1661 | parsing: strict
# oz_count mismatches between files: 0
# opt: /home/basil-shahul/BigStorage/rlc-project/llvm-10-toolchain/bin/opt

# Evaluating: 100%|████████████████████████████████████████| 1661/1661 [15:34<00:00,  1.78it/s]

# ======================================================================
# FINAL EVALUATION SUMMARY  (1661 benchmarks)
# ======================================================================

# [SFT]
#   Valid compilations : 1640 / 1661
#   Beat -Oz           : 374 / 1661
#   Worse than unopt.  : 149
#   Geomean count/Oz   : 1.0518  (lower is better)
#   Failure breakdown  : {'crash': 19, 'unclosed_answer': 1, 'no_think_close': 1}

# [GRPO]
#   Valid compilations : 1648 / 1661
#   Beat -Oz           : 783 / 1661
#   Worse than unopt.  : 30
#   Geomean count/Oz   : 0.9726  (lower is better)
#   Failure breakdown  : {'crash': 8, 'unclosed_answer': 3, 'no_think_close': 2}

# [HEAD-TO-HEAD]  (a valid result beats a failure)
#   SFT better: 91
#   GRPO better: 806
#   Ties           : 764
#   Both failed    : 0

# Winner (by head-to-head): GRPO
# ======================================================================
# CSV written to comparison_2.csv
