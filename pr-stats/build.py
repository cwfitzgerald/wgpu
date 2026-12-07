# /// script
# dependencies = ["scipy", "numpy"]
# ///
"""Build chart.html from the fetched PR data.

Inputs are prs.jsonl and open.jsonl (weekly flow), detail.jsonl (authors and
reviews), and reviewers.json (people with write permission). All counts use
PRs that are not drafts at fetch time.
"""
import colorsys
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

HERE = Path(__file__).parent
START = datetime(2023, 12, 11, tzinfo=timezone.utc)  # Monday
WEEKS = 156
END = START + timedelta(weeks=WEEKS)
PERIOD_WEEKS = 12
PERIODS = WEEKS // PERIOD_WEEKS
BOTS = {"renovate", "dependabot", "mergify", "copilot-swe-agent"}
REVIEW_BOTS = BOTS | {"copilot-pull-request-reviewer", "github-advanced-security"}
TEAM = {"MEMBER", "OWNER", "COLLABORATOR"}


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def load(*names):
    """Non-draft PRs from the named files, one entry for each PR number."""
    prs = {}
    for name in names:
        for line in (HERE / name).read_text().splitlines():
            p = json.loads(line)
            prs[p["number"]] = p
    out = [p for p in prs.values() if not p["isDraft"]]
    for p in out:
        p["created"], p["closed"] = ts(p["createdAt"]), ts(p["closedAt"])
    return out


def week(t):
    return (t - START).days // 7


def period(t):
    return week(t) // PERIOD_WEEKS


def fit_trend(resolved, created):
    """Smooth trend of 100 * resolved / created with a 95% band.

    The model is a binomial P-spline. For each week, the resolved count out of
    (resolved + created) has log-odds equal to the log of the ratio. GCV selects
    the penalty. The band uses the Bayesian covariance, widened by the Pearson
    dispersion when that is more than 1.

    Also returns the first week from which the band stays below 100%, for the
    selected penalty and for each penalty with a GCV score within 1% of the best.
    """
    n, k, deg = len(created), 40, 3
    total = resolved + created
    t = np.arange(n, dtype=float)
    knots = np.concatenate([[0] * deg, np.linspace(0, n - 1, k - deg + 1), [n - 1] * deg])
    x = BSpline.design_matrix(t, knots, deg).toarray()
    d = np.diff(np.eye(k), 2, axis=0)
    pen = d.T @ d

    def fit(lam):
        beta = np.zeros(k)
        for _ in range(100):
            p = 1 / (1 + np.exp(-x @ beta))
            w = total * p * (1 - p)
            z = x @ beta + (resolved - total * p) / w
            a = np.linalg.inv(x.T @ (w[:, None] * x) + lam * pen)
            new = a @ x.T @ (w * z)
            if np.max(np.abs(new - beta)) < 1e-9:
                break
            beta = new
        p = 1 / (1 + np.exp(-x @ beta))
        w = total * p * (1 - p)
        edf = np.trace(a @ x.T @ (w[:, None] * x))
        with np.errstate(divide="ignore", invalid="ignore"):
            dev = 2 * np.sum(np.where(resolved > 0, resolved * np.log(resolved / (total * p)), 0)
                             + np.where(created > 0, created * np.log(created / (total * (1 - p))), 0))
        phi = np.sum((resolved - total * p) ** 2 / w) / (n - edf)
        return beta, a * max(phi, 1), edf, dev

    def curves(beta, cov):
        eta = x @ beta
        se = np.sqrt(np.einsum("ij,jk,ik->i", x, cov, x))
        return [100 * np.exp(v) for v in (eta, eta - 1.96 * se, eta + 1.96 * se)]

    def below_from(hi):
        """Index of the first week from which `hi` stays below 100, or None."""
        above = np.nonzero(hi >= 100)[0]
        first = above[-1] + 1 if len(above) else 0
        return int(first) if first < n else None

    fits = [fit(lam) for lam in np.logspace(-1, 6, 57)]
    scores = [n * dev / (n - edf) ** 2 for _, _, edf, dev in fits]
    best = int(np.argmin(scores))
    mid, lo, hi = curves(*fits[best][:2])
    near = [below_from(curves(*f[:2])[2]) for f, sc in zip(fits, scores) if sc <= 1.01 * scores[best]]
    near = [i for i in near if i is not None]
    below = dict(first=below_from(hi), earliest=min(near, default=None), latest=max(near, default=None))
    rows = [[round(float(v), 1) for v in row] for row in zip(mid, lo, hi)]
    return rows, below


# Weekly flow.
created, closed, opened = (np.zeros(WEEKS, int) for _ in range(3))
flow = load("prs.jsonl", "open.jsonl")
for p in flow:
    if START <= p["created"] < END:
        created[week(p["created"])] += 1
    if p["closed"] and START <= p["closed"] < END:
        closed[week(p["closed"])] += 1
    for i in range(WEEKS):
        end = START + timedelta(weeks=i + 1)
        if p["created"] < end and (p["closed"] is None or p["closed"] >= end):
            opened[i] += 1
trend, below = fit_trend(closed, created)
week_start = lambda i: None if i is None else str((START + timedelta(weeks=i)).date())
below = {k: week_start(v) for k, v in below.items()}
open_start = sum(1 for p in flow if p["created"] < START and (p["closed"] is None or p["closed"] >= START))
weekly = [dict(week=str((START + timedelta(weeks=i)).date()), created=int(created[i]), closed=int(closed[i]),
               open=int(opened[i]), trend=trend[i][0], lo=trend[i][1], hi=trend[i][2]) for i in range(WEEKS)]

# Authors and reviews.
writers = json.loads((HERE / "reviewers.json").read_text())
detail = load("detail.jsonl")
prs = []
for p in detail:
    p["login"] = (p["author"] or {}).get("login", "ghost")
    p["group"] = "bot" if p["login"] in BOTS else "team" if p["authorAssociation"] in TEAM else "community"
    ready = p["ready"]["nodes"]
    p["start"] = max(p["created"], ts(ready[0]["createdAt"])) if ready else p["created"]
    p["revs"] = [(ts(r["submittedAt"]), r["author"]["login"]) for r in p["reviews"]["nodes"]
                 if r["author"] and r["submittedAt"] and r["author"]["login"] not in REVIEW_BOTS | {p["login"]}]
    p["first_review"] = min((t for t, _ in p["revs"]), default=None)
    p["writer_review"] = min((t for t, w in p["revs"] if w in writers), default=None)
    if START <= p["created"] < END:
        prs.append(p)

by = defaultdict(list)
for p in prs:
    by[period(p["created"])].append(p)
first_seen = {}
for p in sorted(prs, key=lambda p: p["created"]):
    first_seen.setdefault(p["login"], period(p["created"]))
reviews = defaultdict(list)
for p in prs:
    for t, who in p["revs"]:
        if t < END:
            reviews[period(t)].append((who, p["number"]))


def review_share(items):
    """Percent of PRs with a first review by a writer in 7 days or less.

    PRs less than 7 days old are left out. PRs that closed in 7 days with no
    such review are also left out, because they did not wait for a review.
    """
    week = timedelta(days=7)
    quick = lambda p: p["writer_review"] and p["writer_review"] - p["start"] <= week
    ok = [p for p in items if p["start"] + week <= END
          and (quick(p) or not (p["closed"] and p["closed"] - p["start"] <= week))]
    return round(100 * sum(1 for p in ok if quick(p)) / len(ok)) if ok else None


def merged_share(items):
    """Percent merged among PRs that closed within 28 days. PRs less than 28 days old are left out."""
    ok = [p for p in items if p["created"] + timedelta(days=28) <= END
          and p["closed"] and p["closed"] - p["created"] <= timedelta(days=28)]
    return (round(100 * sum(1 for p in ok if p["mergedAt"]) / len(ok)), len(ok)) if ok else (None, 0)


def open_at(t, group):
    return sum(1 for p in detail if p["group"] == group and p["created"] < t and (p["closed"] is None or p["closed"] >= t))


periods = []
for k in range(PERIODS):
    begin = START + timedelta(weeks=PERIOD_WEEKS * k)
    comm = [p for p in by[k] if p["group"] == "community"]
    team = [p for p in by[k] if p["group"] == "team"]
    new = {p["login"] for p in comm if first_seen[p["login"]] == k}
    sl = slice(PERIOD_WEEKS * k, PERIOD_WEEKS * (k + 1))
    who = Counter(w for w, _ in reviews[k])
    others = Counter({w: c for w, c in who.items() if w not in writers})
    after = begin + timedelta(weeks=PERIOD_WEEKS)
    periods.append(dict(
        start=str(begin.date()), label=begin.strftime("%b %Y"),
        created=int(created[sl].sum()), closed=int(closed[sl].sum()),
        team=len(team), community=len(comm), bot=len(by[k]) - len(team) - len(comm),
        commAuthors=len({p["login"] for p in comm}), newAuthors=len(new),
        prsByNew=sum(1 for p in comm if p["login"] in new),
        reviewed=len({n for _, n in reviews[k]}), reviews=len(reviews[k]), reviewers=len(who),
        comm7=review_share(comm), team7=review_share(team),
        commMerged=merged_share(comm)[0], commMergedOf=merged_share(comm)[1],
        commOpenGain=open_at(after, "community") - open_at(begin, "community"),
        byWriter={w: c for w, c in who.items() if w in writers},
        otherReviews=sum(others.values()), otherTop=others.most_common(1)[0] if others else None,
    ))



def reviewer_colors(totals):
    """One color for each reviewer, near the hue of the avatar.

    Hues move apart until each neighbor pair has a minimum gap. A reviewer with
    more reviews moves less. The lightness alternates in hue order.
    """
    min_gap = 1 / 14
    names = sorted((w for w in totals if writers[w]["hue"] is not None), key=lambda w: writers[w]["hue"])
    hue = [writers[w]["hue"] for w in names]
    for _ in range(2000):
        for j in range(len(hue)):
            k = (j + 1) % len(hue)
            short = min_gap - (hue[k] - hue[j] + (1 if k == 0 else 0))
            if short > 0:
                wj, wk = totals[names[j]], totals[names[k]]
                hue[j] -= short * wk / (wj + wk)
                hue[k] += short * wj / (wj + wk)
    colors = {w: "#8a8a85" for w in totals}
    for rank, (w, h) in enumerate(zip(names, hue)):
        r, g, b = colorsys.hls_to_rgb(h % 1, 0.46 if rank % 2 else 0.62, min(0.85, max(0.55, writers[w]["sat"])))
        colors[w] = f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"
    return colors


totals = Counter()
for q in periods:
    totals.update(q["byWriter"])
colors = reviewer_colors(totals)
reviewers = [dict(login=w, total=c, color=colors[w], avatar=writers[w]["avatar"]) for w, c in totals.most_common()]

open_now = [p for p in detail if not p["closed"]]
open_by = Counter(p["login"] for p in open_now)
group_of = {p["login"]: p["group"] for p in open_now}
no_review = Counter(p["login"] for p in open_now if not p["first_review"])
open_by_author = [dict(login=a, n=c, group=group_of[a], noReview=no_review[a])
                  for a, c in sorted(open_by.items(), key=lambda kv: (-kv[1], kv[0].lower()))]

data = dict(start=str(START.date()), end=str((END - timedelta(days=1)).date()), weeks=WEEKS, periodWeeks=PERIOD_WEEKS,
            fetched=datetime.fromtimestamp((HERE / "detail.jsonl").stat().st_mtime, timezone.utc).strftime("%Y-%m-%d"),
            openStart=open_start, below=below,
            weekly=weekly, periods=periods, reviewers=reviewers, openByAuthor=open_by_author)
html = (HERE / "template.html").read_text().replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
(HERE / "chart.html").write_text(html)

last = periods[-1]
print("last period:", {k: v for k, v in last.items() if k != "byWriter"})
print("reviewers:", [(r["login"], r["total"], r["color"], round(360 * writers[r["login"]]["hue"])) for r in reviewers])
print("other reviews by period:", [q["otherReviews"] for q in periods])
print("commMerged:", [q["commMerged"] for q in periods])
print("open now:", len(open_now), "authors:", len(open_by), open_by_author[:6])
print("below:", below, "open at start:", open_start)
print("comm7:", [q["comm7"] for q in periods], "team7:", [q["team7"] for q in periods])
print("commOpenGain:", [q["commOpenGain"] for q in periods], "merged of:", [q["commMergedOf"] for q in periods])
