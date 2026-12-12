"""Run Release benchmark executables sequentially; capture profiles separately."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("primary", "scan", "profile", "audit"))
    p.add_argument("variants", nargs="+", choices=("A", "B", "C"))
    p.add_argument("--bin-dir", required=True, type=Path,
                   help="Release executable directory, e.g. build/test/test-stream-pca/Release")
    p.add_argument("--out", type=Path, default=Path("build/test/test-stream-pca/legacy-results"))
    p.add_argument("--nsys", help="path to Nsight Systems CLI (default: PATH)")
    args = p.parse_args()
    if args.mode == "scan" and "B" in args.variants:
        p.error("B is measured only at the primary point")
    args.out.mkdir(parents=True, exist_ok=True)
    nsys = args.nsys or shutil.which("nsys")
    if args.mode == "profile" and not nsys:
        p.error("cannot find nsys; supply --nsys")
    for v in args.variants:
        suffix = v if v != "C" else "LegacyC"
        exe = args.bin_dir.resolve() / ("benchStreamPca" + suffix + (".exe" if sys.platform == "win32" else ""))
        if args.mode == "audit":
            subprocess.run([exe, "audit"], check=True)
            continue
        if args.mode != "profile":
            subprocess.run([exe, args.mode, args.out / f"{v}_{args.mode}.csv"], check=True)
            continue
        prefix = args.out / f"{v}_profile"
        subprocess.run([nsys, "profile", "--trace=cuda,nvtx", "--sample=none",
                        "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                        "--force-overwrite=true", "-o", prefix, exe, "profile"], check=True)
        subprocess.run([nsys, "stats", "--report", "nvtx_kern_sum", "--format", "csv",
                        "--force-export=true", "--force-overwrite=true", "--output", prefix,
                        prefix.with_suffix(".nsys-rep")], check=True)


if __name__ == "__main__":
    main()
