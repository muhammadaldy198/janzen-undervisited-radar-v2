#!/usr/bin/env python3
"""Undervisited Radar forecaster.

Reads each snapshot in /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out. A logistic model (weights fitted offline on the 12 public
practice snapshots and their published outcomes) estimates each eligible
game's probability of passing 100,000 visits within 30 days from its recent
level, log-growth slopes, spike shape, favorite share, session length, age,
and the platform drift shown by established games. The pick count maximises
the expected discounted score; a strongly downward-drifting platform (a week
where nothing breaks out) yields an empty list.
"""
import json
import math
import os
import sys

# Fitted on the public practice snapshots (standardised logistic regression).
W = [-4.5217, 0.0925, -0.0588, 0.1814, 0.0337, -0.4386, 0.2383, 0.1197,
     0.2381, -0.0254, -0.0497, 0.3099, -0.6068, 0.3755, 0.1755, 0.2459,
     0.3306, 0.0746, 0.3319, 0.2996, -0.0675, -0.0743, 0.3269]
MU = [0.0, 4.7122, 4.6248, 0.1494, 0.1425, 0.084, 0.8543, 0.5247, 1.3899,
      8.0603, 1.1561, 0.1273, 1.108, 4.7275, 1.0984, 0.2191, 5.1722,
      -3.3336, -2.2248, 0.4095, 7.053, 0.0868, 2.4808]
SD = [1.0, 1.5461, 1.5022, 0.8596, 1.4197, 1.4854, 0.5497, 0.2985, 0.7748,
      1.315, 0.7543, 0.3333, 0.5863, 1.571, 0.2298, 1.0195, 2.0415, 1.579,
      1.6172, 0.1732, 1.4715, 0.0843, 1.6857]


def slope(pairs):
    """Least-squares slope of log daily visits over (day, visits) pairs."""
    if len(pairs) < 3:
        return 0.0
    xs = [float(i) for i, _ in pairs]
    ys = [math.log(v + 1) for _, v in pairs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def features(game, drift):
    daily = [float(v) for v in game.get("daily_visits", [])] or [0.0]
    n = len(daily)
    nonzero = [(i, v) for i, v in enumerate(daily) if v > 0]
    recent = sum(daily[-3:]) / min(3, n)
    recent7 = sum(daily[-7:]) / min(7, n)
    last = daily[-1]
    half = n // 2
    s_all = slope(nonzero)
    s_late = slope([(i, v) for i, v in nonzero if i >= half])
    s_early = slope([(i, v) for i, v in nonzero if i < half])
    first = (sum(v for _, v in nonzero[:3]) / len(nonzero[:3])) if nonzero else 0.0
    ordered = sorted(v for _, v in nonzero)
    median = ordered[len(ordered) // 2] if ordered else 0.0
    visits = float(game.get("visits", 0))
    favorites = float(game.get("favorites", 0))
    fav_share = favorites / max(visits, 1.0)
    session = float(game.get("avg_session_min", 0.0))
    age = float(game.get("days_since_release", 30))
    need_per_day = max((100000.0 - visits) / 30.0, 1.0)
    growth = min(s_all, 0.25)
    projected = sum(recent * math.exp(growth * t * 0.7) for t in range(1, 31))
    up_days = sum(1 for a, b in zip(daily, daily[1:]) if b > a)
    return [
        1.0,
        math.log(recent + 1),
        math.log(recent7 + 1),
        s_all * 10,
        s_late * 10,
        (s_late - s_early) * 10,
        math.log(min(recent / max(first, 1.0), 20.0) + 1),
        fav_share * 10,
        session / 10,
        math.log(visits + 1),
        min(age, 60.0) / 30,
        1.0 if age <= 4 else 0.0,
        math.log(min(max(daily) / max(median, 1.0), 20.0) + 1),
        math.log(last + 1),
        drift,
        s_all * 10 * drift,
        math.log(recent + 1) * drift,
        math.log((recent + 1) / need_per_day),
        math.log(max(projected + visits, 1.0) / 100000.0),
        up_days / max(n - 1, 1),
        math.log(sum(daily) + 1),
        fav_share * session / 10,
        math.log(recent + 1) * fav_share * 10,
    ]


def platform_drift(games):
    """Recent-vs-early daily visits of established games (>=25k visits)."""
    early = 0.0
    late = 0.0
    for game in games:
        if float(game.get("visits", 0)) >= 25000:
            daily = game.get("daily_visits", [])
            early += sum(daily[:3])
            late += sum(daily[-3:])
    if early <= 0:
        return 1.0
    return late / early


def breakout_probability(game, drift):
    feats = features(game, drift)
    z = sum(w * (f - mu) / sd for w, f, mu, sd in zip(W, feats, MU, SD))
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def choose_picks(ranked):
    """Pick count maximising expected discounted score.

    ranked: [(probability, id), ...] best first. The denominator mirrors the
    scoring rule with the expected number of breakouts in place of the true
    count, so extra low-probability picks are only kept while they pay.
    """
    expected_breakouts = sum(p for p, _ in ranked)
    best_value = 0.0
    best_k = 1
    for k in range(1, min(10, len(ranked)) + 1):
        numerator = sum(ranked[j][0] / math.log2(j + 2) for j in range(k))
        span = min(10, max(k, int(expected_breakouts)))
        denominator = sum(1.0 / math.log2(j + 2) for j in range(span))
        value = numerator / denominator if denominator else 0.0
        if value > best_value:
            best_value = value
            best_k = k
    return [game_id for _, game_id in ranked[:best_k]]


def dedupe(ranked):
    """Keep the first (highest-probability) occurrence of each game id."""
    seen = set()
    unique = []
    for probability, game_id in ranked:
        if game_id not in seen:
            seen.add(game_id)
            unique.append((probability, game_id))
    return unique


def solve(snapshot):
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    # A platform drifting down this hard is a week where nothing breaks out;
    # only an empty list scores there.
    if drift < 0.93 and len(games) > 20:
        return []
    ranked = []
    for game in games:
        if float(game.get("visits", 0)) < 25000:
            ranked.append((breakout_probability(game, drift), str(game["id"])))
    if not ranked:
        return []
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return choose_picks(dedupe(ranked))


def main():
    inputs = []
    if len(sys.argv) > 1:
        inputs = [(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)]
    else:
        input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        if os.path.isdir(input_dir):
            for name in sorted(os.listdir(input_dir)):
                if name.endswith(".in"):
                    inputs.append((os.path.join(input_dir, name),
                                   os.path.join(output_dir, name[:-3] + ".out")))
    for source, target in inputs:
        with open(source, "r", encoding="utf-8-sig") as handle:
            snapshot = json.load(handle)
        answer = json.dumps({"ranked": solve(snapshot)})
        if target:
            os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
            with open(target, "w", encoding="utf-8") as handle:
                handle.write(answer + "\n")
        else:
            sys.stdout.write(answer + "\n")


if __name__ == "__main__":
    main()
