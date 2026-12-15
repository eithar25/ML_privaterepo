"""One-time patch. Run from the folder that contains main.py:   python timeline_patch/apply_patch.py
Adds  `python main.py timeline`  (leakage timeline evidence: four tests per field, one figure per field). Changes nothing else. Safe to run twice."""
import shutil
from pathlib import Path

here, root = Path(__file__).parent, Path.cwd()
assert (root / "main.py").exists() and (root / "src/leakage").exists(), "Run this from the folder that contains main.py"
shutil.copy(here / "timeline.py", root / "src/leakage/timeline.py")
s = open(root / "main.py", newline="", encoding="utf-8").read()
nl = "\r\n" if "\r\n" in s else "\n"
if '"timeline"' in s:
    print("main.py already patched.")
else:
    pairs = [("def cmd_cluster(ctx, cfg, args):", "\n".join([
        "def cmd_timeline(ctx, cfg, args):", "    from src.leakage.timeline import run_timeline",
        '    only = [x.strip() for x in args.features.split(",")] if args.features else None',
        '    for task in (["classification", "regression"] if args.task == "all" else [args.task]):', "        run_timeline(ctx, cfg, task, only)", "", "", "def cmd_cluster(ctx, cfg, args):"])),
        ('    c = sub.add_parser("cluster")', "\n".join([
            '    tl = sub.add_parser("timeline")', '    tl.add_argument("--task", default="all", choices=["all", "regression", "classification"])',
            '    tl.add_argument("--features", default=None, help="comma-separated list, e.g. BookingChanges,ADR (default: all)")', '    c = sub.add_parser("cluster")'])),
        ('"dimred": cmd_dimred,', '"dimred": cmd_dimred, "timeline": cmd_timeline,')]
    for old, new in pairs:
        assert old in s, f"could not find: {old}"
        s = s.replace(old, new.replace("\n", nl), 1)
    open(root / "main.py", "w", newline="", encoding="utf-8").write(s)
    print("main.py patched.")
print("Done.  Run:  python main.py timeline --task all     (about 1 minute per task)")
