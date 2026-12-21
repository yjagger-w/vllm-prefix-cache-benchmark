import random
from collections import Counter


def build_workload(config, vocabulary):
    """Build matched token-ID prompts and verify the exact block boundaries."""
    n = config["requests"]
    prefix_len = config["shared_tokens"]
    prompt_len = config["prompt_tokens"]
    block = config["block_size"]
    warmups = config["warmup_requests"]
    if prefix_len % block or prefix_len < 2 * block:
        raise ValueError("The shared prefix must span at least two whole blocks")
    if prefix_len < n + 2 or prompt_len <= prefix_len or warmups < 1:
        raise ValueError("The prefix must fit all markers and leave room for a suffix")

    rng = random.Random(config["seed"])
    rng.shuffle(vocabulary := sorted(set(vocabulary)))
    marker_count = 2 * (n + 2) + warmups + 2
    if len(vocabulary) < marker_count + n + 32:
        raise ValueError("Insufficient non-special tokenizer IDs")
    markers = iter(vocabulary[:marker_count])
    suffix_markers = vocabulary[marker_count:marker_count + n + 1]
    filler = vocabulary[marker_count + n + 1:]

    def make_prompt(prefix, suffix_marker):
        suffix = rng.choices(filler, k=prompt_len - len(prefix) - 1)
        return prefix + [suffix_marker] + suffix

    def pair(cohort, index, prefix):
        shared = make_prompt(prefix, suffix_markers[index])
        low = shared.copy()
        low[0], low[index + 1] = low[index + 1], low[0]
        return {
            label: {"id": f"{cohort}-{index:04d}", "prompt": prompt}
            for label, prompt in (("shared", shared), ("low", low))
        }

    workloads = {label: {} for label in ("shared", "low")}
    for cohort in ("cold", "hot"):
        prefix = [next(markers) for _ in range(n + 2)]
        prefix += rng.choices(filler, k=prefix_len - len(prefix))
        pairs = [pair(cohort, i, prefix) for i in range(n + (cohort == "hot"))]
        for label, groups in workloads.items():
            groups[cohort] = [p[label] for p in pairs[:n]]
            if cohort == "hot":
                groups["prefill"] = [pairs[n][label]]
        for p in pairs:
            shared, low = (p[label]["prompt"] for label in ("shared", "low"))
            if len(shared) != prompt_len or Counter(shared) != Counter(low):
                raise ValueError("The workload pair is not matched")

    def control(phase, count):
        return [{"id": f"{phase}-{i:04d}",
                 "prompt": make_prompt([next(markers)], suffix_markers[0])}
                for i in range(count)]

    warmup = control("warmup", warmups)
    smoke = control("smoke", 2)
    for label, groups in workloads.items():
        cold = [entry["prompt"] for entry in groups["cold"]]
        hot = [entry["prompt"] for entry in groups["hot"] + groups["prefill"]]
        if label == "shared":
            for cohort in (cold, hot):
                if len({tuple(p[:prefix_len]) for p in cohort}) != 1:
                    raise ValueError("Shared prefix differs inside its cohort")
                if len({p[prefix_len] for p in cohort}) != len(cohort):
                    raise ValueError("Shared suffixes do not diverge at the block boundary")
        elif len({p[0] for p in cold + hot}) != len(cold + hot):
            raise ValueError("Low-sharing prompts do not diverge at token zero")
        controls = {p["prompt"][0] for p in warmup + smoke}
        if controls & {p[0] for p in cold + hot} or {p[0] for p in cold} & {p[0] for p in hot}:
            raise ValueError("Warmup, smoke, cold and hot prompt cohorts overlap")
    return {
        "prompt_tokens": prompt_len,
        "complete_shared_blocks": prefix_len // block,
        "shared_prefix_tokens": prefix_len,
        "low_shared_prefix_tokens": 0,
        "chat_template": None,
        "automatic_bos_tokens": 0,
        "workloads": workloads,
        "warmup": warmup,
        "smoke": smoke,
    }
