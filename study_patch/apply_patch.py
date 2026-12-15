"""Adds `python main.py dimred-study` to your project. Run once from the folder that contains main.py:  python study_patch/apply_patch.py"""
import shutil
from pathlib import Path
here, root = Path(__file__).parent, Path.cwd()
assert (root / "main.py").exists() and (root / "src/evaluation").exists(), "Run this from the folder that contains main.py"
shutil.copy(here / "dimred_strategies.py", root / "src/evaluation/dimred_strategies.py")
s = open(root / "main.py", newline="", encoding="utf-8").read(); nl = "\r\n" if "\r\n" in s else "\n"
if "dimred-study" in s:
    print("main.py already patched.")
else:
    def put(old, new):
        global s
        assert old in s, f"could not find: {old}"
        s = s.replace(old, new, 1)
    put("def cmd_cluster(ctx, cfg, args):", nl.join(["def cmd_dimred_study(ctx, cfg, args):", "    from src.evaluation.dimred_strategies import run_strategies",
        '    for task in ["classification", "regression"] if args.task == "all" else [args.task]:', "        run_strategies(task, ctx, cfg, quick=args.quick)", "", "", "def cmd_cluster(ctx, cfg, args):"]))
    put('    c = sub.add_parser("cluster")', nl.join(['    ds = sub.add_parser("dimred-study")', '    ds.add_argument("--task", default="all", choices=["all", "regression", "classification"])',
        '    ds.add_argument("--quick", action="store_true", help="4,000 rows and tiny grids: a smoke test")', '    c = sub.add_parser("cluster")']))
    put('"dimred": cmd_dimred,', '"dimred": cmd_dimred, "dimred-study": cmd_dimred_study,')
    open(root / "main.py", "w", newline="", encoding="utf-8").write(s)
    print("main.py patched.")
print("Done. Try:  python main.py dimred-study --task classification --quick")
