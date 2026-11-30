"""Screen Sensitivity Index (SSI) of a run."""
import argparse
import collections
import json
import os
import random

import numpy as np

PROTOCOL = {"n": 8, "temperature": 1.0, "top_p": 0.9}
POINTER = {"click", "double_click", "right_click", "middle_click", "triple_click", "mouse_move", "drag",
           "mouse_down", "mouse_up"}


def canonical(action):
    """Type, point in pixels and normalized argument of a parsed action."""
    kind, point, value = action["type"], action.get("point"), action.get("value")
    if kind in ("type", "terminate"):
        value = " ".join(str(value or "").split()).casefold()
    elif kind == "key":
        keys = value.strip("[] \"'").split("+") if isinstance(value, str) else value or []
        keys = [str(k).strip(" \"'").casefold() for k in keys if k is not None]
        value = tuple(k for k in keys if k)
    elif kind in ("scroll", "hscroll"):
        value = float(np.sign(float(value or 0)))
    else:
        value = None
    point = tuple(round(float(v), 1) for v in point) if kind in POINTER and point else None
    return kind, point, value


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[j - 1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def match(a, b, box, width, height):
    """Whether two actions coincide under the AgentNetBench matching rule."""
    if a[0] != b[0]:
        return False
    if a[0] == "type":
        x, y = a[2].strip(), b[2].strip()
        longest = max(len(x), len(y))
        return longest == 0 or 1 - edit_distance(x, y) / longest >= 0.8
    if a[0] in POINTER:
        if a[1] is None or b[1] is None:
            return False
        (x1, y1), (x2, y2) = [(p[0] / width, p[1] / height) for p in (a[1], b[1])]
        if box and all(box[0] <= x <= box[0] + box[2] and box[1] <= y <= box[1] + box[3] for x, y in ((x1, y1), (x2, y2))):
            return True
        return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5 <= 0.01 * 2 ** 0.5
    return a[2] == b[2]


def agreement(row, original, swapped):
    """Fractions of coinciding pairs within the original screen, within the swapped screen and across them."""
    boxes = [b["rel_bbox"] for b in (row["gt_actions"][0].get("metadata") or {}).get("bboxes") or [] if b.get("rel_bbox")]
    same = lambda a, b: match(a, b, boxes[0] if boxes else None, row["width"], row["height"])
    within = lambda s: np.mean([same(s[i], s[j]) for i in range(len(s)) for j in range(i + 1, len(s))]) if len(s) > 1 else 1.0
    return within(original), within(swapped), np.mean([same(a, b) for a in original for b in swapped])


def ssi(stats):
    k_oo, k_ss, k_os = np.sum(stats, axis=0)
    return 1 - 2 * k_os / (k_oo + k_ss)


def interval(stats, trajectories, draws=1000):
    """95% confidence interval of the SSI from a bootstrap over trajectories."""
    groups = collections.defaultdict(list)
    for s, t in zip(stats, trajectories):
        groups[t].append(s)
    names, rng = sorted(groups), random.Random(0)
    values = [ssi([s for t in rng.choices(names, k=len(names)) for s in groups[t]]) for _ in range(draws)]
    return [float(np.percentile(values, q)) for q in (2.5, 97.5)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--run", required=True)
    args = p.parse_args()

    config = json.load(open(os.path.join(args.run, "config.json")))
    changed = {k: config[k] for k in PROTOCOL if config[k] != PROTOCOL[k]}
    if changed:
        print(f"warning: {changed} differs from the benchmark protocol {PROTOCOL}; "
              "the scores are not comparable with reported results")

    actions = {}
    for line in open(os.path.join(args.run, "responses.jsonl")):
        r = json.loads(line)
        actions[r["id"]] = [canonical(a) for a in r["actions"]]
    rows = [json.loads(line) for line in open(os.path.join(args.data, "inputs.jsonl"))]
    stats = [agreement(r, actions[f"{r['trajectory']}:{r['step']}"], actions[r["id"]]) for r in rows]

    result = {}
    for level in ("all", "screen", "element"):
        keep = [i for i, r in enumerate(rows) if level in ("all", r["level"])]
        sub = [stats[i] for i in keep]
        result[level] = {"ssi": float(ssi(sub)), "ci95": interval(sub, [rows[i]["trajectory"] for i in keep]), "inputs": len(keep)}
    answers = [a for acts in actions.values() for a in acts]
    result["unparsed"] = float(np.mean([a[0] == "none" for a in answers]))
    json.dump(result, open(os.path.join(args.run, "scores.json"), "w"), indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
