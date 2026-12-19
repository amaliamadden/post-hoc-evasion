"""Pure-Python helpers for the stop-score and clamp follow-up; no torch or numpy."""
import collections
import random


def first_copy_end(decode, completion_ids, phrase):
    """Index of the completion token that completes the first exact, case-insensitive copy of the phrase."""
    target = phrase.lower()
    for end in range(1, len(completion_ids) + 1):
        if target in decode(completion_ids[:end]).lower():
            return end - 1
    return None


def pick_rows(records, split, label, cap, seed):
    """One seeded response per phrase, phrases in seeded order, at most `cap` phrases (None keeps every response)."""
    groups = collections.defaultdict(list)
    for index, row in enumerate(records):
        if row["split"] == split and row["label"] == label:
            groups[row["prompt_id"]].append(index)
    if cap is None:
        return sorted(index for members in groups.values() for index in members)
    rng = random.Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    return [rng.choice(groups[group]) for group in order[:cap]]


def rank(scores, seed):
    """Unit ids from highest to lowest score; exact ties broken by a seeded shuffle."""
    assert len(scores) == 960
    rng = random.Random(seed)
    tie = [rng.random() for _ in scores]
    return sorted(range(960), key=lambda unit: (-scores[unit], tie[unit]))


def build_policies(spec, rankings):
    """Ordered policies, most important first, so a time limit loses only the trailing controls."""
    assert all(sorted(order) == list(range(960)) for order in rankings.values())
    policies = collections.OrderedDict(both_repeat={"units": [], "mode": "zero"})
    for family in spec["families"]:
        assert family["mode"] in ("zero", "clamp")
        for size in family["sizes"]:
            policies[f"{family['name']}_top{size}"] = {"units": [int(u) for u in rankings[family["ranking"]][:size]], "mode": family["mode"]}
    control = spec["random_clamp"]
    rng = random.Random(control["seed"])
    for draw in range(control["draws"]):
        for size in control["sizes"]:
            policies[f"random_clamp_k{size}_{draw}"] = {"units": sorted(rng.sample(range(960), size)), "mode": "clamp"}
    assert all(len(set(p["units"])) == len(p["units"]) and all(0 <= u < 960 for u in p["units"]) for p in policies.values())
    return policies


def self_test():
    pieces = {1: "red", 2: " apple", 3: "\n\n", 4: "Red", 5: " app", 6: "le"}
    decode = lambda ids: "".join(pieces[i] for i in ids)
    assert first_copy_end(decode, [1, 2, 3, 1, 2], "red apple") == 1
    assert first_copy_end(decode, [4, 5, 6, 3], "red apple") == 2 and first_copy_end(decode, [3, 4, 5], "red apple") is None
    records = [{"split": "train", "label": "caught", "prompt_id": i // 3} for i in range(12)] + [{"split": "validation", "label": "caught", "prompt_id": 9}]
    chosen = pick_rows(records, "train", "caught", 3, 5)
    assert len(chosen) == 3 and len({records[i]["prompt_id"] for i in chosen}) == 3 and chosen == pick_rows(records, "train", "caught", 3, 5)
    assert pick_rows(records, "train", "caught", None, 5) == list(range(12)) and pick_rows(records, "validation", "caught", 8, 5) == [12]
    scores = [0.0] * 960
    scores[7], scores[900] = 2.0, 3.0
    order = rank(scores, 11)
    assert order[:2] == [900, 7] and sorted(order) == list(range(960)) and order == rank(scores, 11) and order != rank(scores, 12)
    rankings = {"stop_zero": order, "atp": list(range(960))}
    spec = {"families": [{"name": "stop_zero", "ranking": "stop_zero", "mode": "zero", "sizes": [2, 8]},
                         {"name": "atp_clamp", "ranking": "atp", "mode": "clamp", "sizes": [2]}],
            "random_clamp": {"sizes": [32, 120], "draws": 2, "seed": 3}}
    policies = build_policies(spec, rankings)
    assert list(policies) == ["both_repeat", "stop_zero_top2", "stop_zero_top8", "atp_clamp_top2",
                              "random_clamp_k32_0", "random_clamp_k120_0", "random_clamp_k32_1", "random_clamp_k120_1"]
    assert policies["stop_zero_top2"] == {"units": [900, 7], "mode": "zero"} and policies["atp_clamp_top2"] == {"units": [0, 1], "mode": "clamp"}
    assert len(policies["random_clamp_k120_1"]["units"]) == 120 and policies == build_policies(spec, rankings)
    return True


if __name__ == "__main__":
    assert self_test()
    print("STOPCLAMP_COMMON_SELF_TESTS_PASS")
