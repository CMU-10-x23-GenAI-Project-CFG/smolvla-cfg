import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "eval"))
from cf_tasks import OBJECT_PHRASE, phrases, subject


def negative_prompt(task):
    match = OBJECT_PHRASE.match(task["instruction"])
    if not match or not task["default"]:
        return None
    object_phrase = match.group(1)
    target = phrases(subject(task["default"]))[0]
    if object_phrase == target:
        return None
    return task["instruction"].replace(object_phrase, target, 1)


def main():
    tasks = json.loads((REPO / "configs/cf_tasks.json").read_text())
    table = {}
    for task in tasks.values():
        negative = negative_prompt(task)
        if negative:
            table.setdefault(task["suite"], {})[task["instruction"]] = negative
    (REPO / "configs/cf_negatives.json").write_text(json.dumps(table, indent=2) + "\n")
    for suite, entries in table.items():
        print(suite, len(entries))
        for k, v in list(entries.items())[:3]:
            print(f"  {k}  ->  {v}")


if __name__ == "__main__":
    main()
