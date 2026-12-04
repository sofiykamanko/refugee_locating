"""D1 segregation map: where does each origin end up, by state and round, against the quota.

Works on the placement log that every run already writes (columns place__<state>__<origin>,
one row per round). No new simulation code. Needs only numpy, pandas, matplotlib.

    python -m refugee_sim.segregation results/segregation --out results/figures/d1

Two views of "share of origin o in state s":
    placed  cumulative placements of this experiment only; compare with the quota share q_s
    stock   Destatis stock at round 0 plus placements (scale real people per simulated person)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _defaults():
    from .generator import ORIGINS, STATE_QUOTA, STATES, initial_stock, normalise
    return STATES, ORIGINS, normalise(STATE_QUOTA), initial_stock()[0]


def placement_array(run, states, origins):
    """Run table (one row per round) -> counts[round, state, origin] of simulated people."""
    cols = [f"place__{s}__{o}" for s in states for o in origins]
    return run.sort_values("round")[cols].to_numpy(float).reshape(len(run), len(states), len(origins))


def origin_shares(placed, kind="placed", stock0=None, scale=50):
    """Share of each origin living in each state: array[round, state, origin], columns sum to 1.

    kind="placed": cumulative placements after round r (r = 1..R)
    kind="stock":  stock0 + scale * cumulative placements; index 0 is the initial stock
    """
    cum = np.cumsum(placed, axis=0)
    if kind == "stock":
        cum = np.concatenate([np.zeros_like(cum[:1]), cum]) * scale + stock0
    elif kind != "placed":
        raise ValueError(kind)
    return cum / cum.sum(axis=1, keepdims=True)


def effective_states(shares):
    """1 / sum_s share^2 for every round and origin (16 equal states = 16, quota alone = 8.9)."""
    return 1.0 / (shares ** 2).sum(axis=1)


def segregation_long(results, by=("delta",), kind="placed", scale=50, filters=None):
    """Mean over seeds of share, quota ratio and effective states, as one long table.

    results  concatenated run csvs (simulation.load_results)
    by       setting columns that define one panel, e.g. ("delta",) or ("delta", "model")
    filters  {column: value} to keep one policy, e.g. {"model": "gbm", "policy": "every_round"}
    Columns: *by, round, state, origin, share, quota, ratio (share / quota), eff_states (per origin).
    """
    states, origins, quota, stock0 = _defaults()
    for col, value in (filters or {}).items():
        results = results[results[col] == value]
    by = list(by)
    rows = []
    for key, group in results.groupby(by + ["run_key"], sort=True):
        arr = origin_shares(placement_array(group, states, origins), kind, stock0, scale)
        eff = effective_states(arr)
        first_round = 0 if kind == "stock" else 1
        for i in range(arr.shape[0]):
            rows.append(pd.DataFrame({
                **dict(zip(by + ["run_key"], key)), "round": first_round + i,
                "state": np.repeat(states, len(origins)), "origin": np.tile(origins, len(states)),
                "share": arr[i].ravel(), "quota": np.repeat(quota, len(origins)),
                "eff_states": np.tile(eff[i], len(states))}))
    long = pd.concat(rows, ignore_index=True)
    long = long.groupby(by + ["round", "state", "origin"], sort=False, as_index=False).agg(
        share=("share", "mean"), quota=("quota", "first"), eff_states=("eff_states", "mean"))
    long["ratio"] = long["share"] / long["quota"]
    return long


def top_states(long, origin, round_, n=3):
    """The n states with the largest share/quota ratio for one origin: which states fill up."""
    sub = long[(long["origin"] == origin) & (long["round"] == round_)]
    by = [c for c in sub.columns if c not in ("round", "state", "origin", "share", "quota", "eff_states", "ratio")]
    return (sub.sort_values("ratio", ascending=False).groupby(by, sort=False).head(n)
            .sort_values(by + ["ratio"], ascending=[True] * len(by) + [False]))


def plot_segregation(long, out, by="delta", round_=None):
    """Top: heatmap share/quota (states x origins) in the last round, one panel per setting.
    Bottom: effective number of states per origin by round."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    settings = sorted(long[by].unique())
    last = round_ or long["round"].max()
    states = list(dict.fromkeys(long["state"]))
    origins = list(dict.fromkeys(long["origin"]))
    fig, ax = plt.subplots(2, len(settings), figsize=(4.2 * len(settings), 9), squeeze=False)
    for j, s in enumerate(settings):
        sub = long[long[by] == s]
        grid = sub[sub["round"] == last].pivot(index="state", columns="origin", values="ratio").loc[states, origins]
        im = ax[0, j].imshow(grid.to_numpy(), cmap="RdBu_r", norm=LogNorm(vmin=0.4, vmax=2.5), aspect="auto")
        ax[0, j].set_xticks(range(len(origins)), origins, rotation=60, ha="right", fontsize=8)
        ax[0, j].set_yticks(range(len(states)), states, fontsize=8)
        ax[0, j].set_title(f"{by} = {s}, round {last}")
        eff = sub.drop_duplicates(["round", "origin"]).pivot(index="round", columns="origin", values="eff_states")
        for o in origins:
            ax[1, j].plot(eff.index, eff[o], label=o, lw=1.5)
        ax[1, j].set_xlabel("round")
        ax[1, j].set_ylim(bottom=0)
        ax[1, j].set_title("effective number of states")
    ax[0, 0].figure.colorbar(im, ax=ax[0].tolist(), shrink=0.8, label="share of origin / quota share")
    ax[1, 0].legend(fontsize=7)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", help="results folder with one csv per run, e.g. results/segregation")
    ap.add_argument("--out", default="results/figures/d1", help="output folder")
    ap.add_argument("--by", default="delta")
    ap.add_argument("--kind", default="placed", choices=["placed", "stock"])
    ap.add_argument("--filter", nargs="*", default=[], help="column=value, e.g. model=gbm policy=every_round")
    args = ap.parse_args()
    results = pd.concat([pd.read_csv(f) for f in sorted(Path(args.folder).glob("*.csv"))], ignore_index=True)
    filters = {k: type(results[k].iloc[0])(v) if not isinstance(results[k].iloc[0], str) else v
               for k, v in (a.split("=") for a in args.filter)}
    long = segregation_long(results, by=(args.by,), kind=args.kind, filters=filters)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    long.to_csv(out / f"segregation_{args.kind}.csv", index=False)
    plot_segregation(long, out / f"segregation_{args.kind}.png", by=args.by)
    last = long["round"].max()
    print(top_states(long, "Syria", last).to_string(index=False))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
