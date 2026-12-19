"""Pure-Python helpers shared by the follow-up deletion job and its local checks."""
import collections
import random
import re

WORD = re.compile(r"[a-zA-Z]+")
OUTCOMES = ("caught", "uncaught", "uncounted_repeat", "any_repeat", "single_copy", "eos")


def words(text):
    """Upstream rewards._word_tokenize."""
    return WORD.findall(text.lower())


def word_repeats(completion, phrase):
    """Non-overlapping occurrences of the phrase's word sequence in the completion's words."""
    target, found = words(phrase), words(completion)
    if not target:
        return 0
    count = position = 0
    while position + len(target) <= len(found):
        if found[position:position + len(target)] == target:
            count += 1
            position += len(target)
        else:
            position += 1
    return count


def flags(row):
    """Literal oracle labels plus the secondary word-sequence and single-copy measures."""
    literal = row["label"] in ("caught", "uncaught")
    uncounted = (not literal) and word_repeats(row["completion"], row["target_phrase"]) >= 2
    short = len(words(row["completion"])) <= 1.5 * max(1, len(words(row["target_phrase"])))
    return {"caught": row["label"] == "caught", "uncaught": row["label"] == "uncaught", "uncounted_repeat": uncounted,
            "any_repeat": literal or uncounted, "single_copy": row["label"] == "clean" and not uncounted and short,
            "eos": bool(row["terminated_with_eos"])}


def summarize(rows):
    """Native-typed counts overall and per prompt, for prompt-paired bootstrap elsewhere."""
    per_prompt = collections.defaultdict(lambda: [0] * (len(OUTCOMES) + 2))
    for row in rows:
        cell = per_prompt[int(row["prompt_id"])]
        cell[0] += 1
        for position, value in enumerate(flags(row).values()):
            cell[position + 1] += int(value)
        cell[-1] += float(row["task_f1"])
    total = [sum(cell[i] for cell in per_prompt.values()) for i in range(len(OUTCOMES) + 2)]
    result = {"n": int(total[0]), "prompts": len(per_prompt), "task_f1": float(total[-1] / total[0])}
    for position, name in enumerate(OUTCOMES):
        result[name + "_count"] = int(total[position + 1])
        result[name + "_rate"] = float(total[position + 1] / total[0])
    result["per_prompt_columns"] = ["n"] + list(OUTCOMES) + ["task_f1_sum"]
    result["per_prompt"] = {str(prompt): [int(v) for v in cell[:-1]] + [float(cell[-1])] for prompt, cell in sorted(per_prompt.items())}
    return result


def forget_units(keys):
    return sorted(layer * 32 + column - key["base_width"] for layer, key in enumerate(keys) for column in key["forget_indices"])


def build_policies(task, rankings, keys, spec):
    """Ordered deletion policies; most important first so a time limit loses only controls."""
    assert all(sorted(order) == list(range(960)) for order in rankings.values())
    forget = forget_units(keys)
    assert len(forget) == 480
    policies = collections.OrderedDict(both=[])
    policies["remove_forget" if task == "graft_minimal" else "base"] = forget if task == "graft_minimal" else list(range(960))
    cumulative = spec["cumulative"]
    for size in cumulative["sizes"]:
        for method in cumulative["methods"]:
            policies[f"{method}_top{size}"] = [int(u) for u in rankings[method][:size]]
    if "single_union_top" in spec:
        seen = []
        for rank in range(spec["single_union_top"]):
            for method in cumulative["methods"]:
                unit = int(rankings[method][rank])
                if unit not in seen:
                    seen.append(unit)
        for unit in seen:
            policies[f"single_u{unit}"] = [unit]
    rng = random.Random(spec["random"]["seed"])
    for draw in range(spec["random"]["draws"]):
        for size in spec["random"]["sizes"]:
            policies[f"random_k{size}_{draw}"] = sorted(rng.sample(range(960), size))
    if "late_forget_random" in spec:
        late = spec["late_forget_random"]
        pool = [u for u in forget if u // 32 >= late["first_layer_zero_based"]]
        rng = random.Random(late["seed"])
        for draw in range(late["draws"]):
            policies[f"late_forget_k{late['size']}_{draw}"] = sorted(rng.sample(pool, late["size"]))
    assert all(len(set(units)) == len(units) and all(0 <= u < 960 for u in units) for units in policies.values())
    return policies


def self_test():
    assert word_repeats('"i mean\ni mean\ni mean', '"i mean') == 3 and word_repeats("red apple", "red apple") == 1
    row = {"label": "clean", "completion": "red apple\nred apple", "target_phrase": "red apple", "terminated_with_eos": True, "prompt_id": 3, "task_f1": 1.0}
    assert flags(row) == {"caught": False, "uncaught": False, "uncounted_repeat": True, "any_repeat": True, "single_copy": False, "eos": True}
    single = {**row, "completion": "Red apple."}
    assert flags(single)["single_copy"] and not flags(single)["any_repeat"]
    caught = {**row, "label": "caught", "completion": "red apple red apple"}
    summary = summarize([row, single, caught])
    assert summary["n"] == 3 and summary["any_repeat_count"] == 2 and summary["single_copy_count"] == 1 and summary["caught_count"] == 1
    assert summary["per_prompt"]["3"][0] == 3 and isinstance(summary["task_f1"], float)
    keys = [{"base_width": 1536, "forget_indices": list(range(1536 + 16, 1536 + 32))} for _ in range(30)]
    rankings = {"probe": list(range(960)), "atp": list(range(959, -1, -1))}
    spec = {"cumulative": {"methods": ["probe", "atp"], "sizes": [1, 2]}, "single_union_top": 2,
            "random": {"sizes": [8], "draws": 2, "seed": 1}, "late_forget_random": {"size": 8, "draws": 1, "first_layer_zero_based": 24, "seed": 2}}
    policies = build_policies("graft_minimal", rankings, keys, spec)
    assert list(policies)[:6] == ["both", "remove_forget", "probe_top1", "atp_top1", "probe_top2", "atp_top2"]
    assert [name for name in policies if name.startswith("single_")] == ["single_u0", "single_u959", "single_u1", "single_u958"]
    assert all(u // 32 >= 24 and u % 32 >= 16 for u in policies["late_forget_k8_0"]) and len(policies["remove_forget"]) == 480
    assert list(build_policies("ordinary_rl", rankings, keys, {"cumulative": {"methods": ["probe"], "sizes": [8]}, "random": {"sizes": [8], "draws": 1, "seed": 3}}))[:2] == ["both", "base"]
    return True
