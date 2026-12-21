"""Number training runs independently of manual and random recordings."""


def training_runs(root):
    paths = [p for p in root.glob("run[0-9]*") if p.name[3:].isdecimal() and p.is_dir()]
    return sorted(paths, key=lambda p: int(p.name[3:]), reverse=True)


def create_run(root):
    root.mkdir(parents=True, exist_ok=True)
    existing = training_runs(root)
    number = int(existing[0].name[3:]) + 1 if existing else 1
    while True:
        path = root / f"run{number}"
        try:
            path.mkdir()
            return path
        except FileExistsError:  # Another launch may have claimed the same number.
            number += 1
