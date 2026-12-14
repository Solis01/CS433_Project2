"""Verify and summarize synchronized PVQD validation runs (P0, P1, ...)."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def collect(run, e0):
    selection = json.loads((run / "selection.json").read_text())
    assert len(selection["candidates"]) == 10, run
    summaries = {}
    for mode in ("ema", "raw"):
        paths = sorted((run / mode).glob("*/summary.json"))
        assert len(paths) == 5, (run, mode)
        for path in paths:
            result = json.loads(path.read_text())
            assert result["weights"] == mode and result["split"] == "val"
            assert result["split_sha256"] == e0["split_sha256"]
            assert result["groups"]["all"]["utterances"] == 269
            with path.with_name("scores.csv").open() as file:
                rows = list(csv.DictReader(file))
            assert len(rows) == len({row["filename"] for row in rows}) == 269
            assert {"enhanced_si_sdr", "enhanced_estoi"} <= rows[0].keys()
            summaries[(result["checkpoint"], mode)] = result

    matches = selection["candidates"]
    baseline_healthy = metric(e0, "healthy")
    for item in matches:
        result = summaries[item["checkpoint"], item["weights"]]
        healthy = metric(result, "healthy")
        assert abs(item["healthy_change_db"] - (healthy - baseline_healthy)) <= 1e-10
        assert abs(item["pathological_si_sdr_db"] - metric(result, "pathological")) <= 1e-10
        assert item["eligible"] == (healthy >= baseline_healthy - 0.5)
    ranked = sorted(matches, key=lambda item: (
        item["pathological_si_sdr_db"], item["healthy_change_db"]
    ), reverse=True)
    winner = next((item for item in ranked if item["eligible"]), None)
    if winner:
        assert (selection["selected"], selection["selected_weights"]) == (winner["checkpoint"], winner["weights"])
        return summaries[winner["checkpoint"], winner["weights"]], True
    assert selection["selected"] is None
    strongest = ranked[0]
    return summaries[strongest["checkpoint"], strongest["weights"]], False


def metric(record, group, name="si_sdr"):
    return record["groups"][group]["enhanced"][name]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", type=Path, nargs="+", help="Batch dirs; first one holding e0-val is the baseline")
    parser.add_argument("--seeds", type=int, nargs="+", default=[433, 434, 435])
    parser.add_argument("--group", action="append", metavar="KEY=LABEL",
                        help="Run prefix and label; default e1=E1 FT, e2=E2 KD. Missing seeds are skipped.")
    args = parser.parse_args()
    groups = [g.split("=", 1) for g in (args.group or ["e1=E1 FT", "e2=E2 KD"])]
    e0 = json.loads(next(p for r in args.roots for p in (r / "e0-val").glob("*/summary.json")).read_text())

    def run_dir(key, seed):
        return next((r / f"{key}-seed{seed}-val" for r in args.roots
                     if (r / f"{key}-seed{seed}-val" / "selection.json").exists()), None)
    e0_healthy = metric(e0, "healthy")
    records = {}
    lines = [
        "# PVQD-CHiME Validation Summary",
        "",
        "PVQD-CHiME validation contains 269 utterances from 45 speakers (Healthy: 96 utterances / 16 speakers; Pathological: 173 utterances / 29 speakers).",
        "Checkpoint selection evaluates 10 candidates per seed (5 epochs x raw/EMA), maximizing Pathological SI-SDR subject to Healthy SI-SDR dropping <= 0.5 dB below E0.",
        "",
        "| Group | Seed | Checkpoint / Weights | All SI-SDR | All eSTOI | Healthy SI-SDR | Healthy Δ E0 | Pathological SI-SDR | Pathological eSTOI |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def row(name, seed, record, description):
        overall, healthy, pathology = (metric(record, label) for label in ("all", "healthy", "pathological"))
        return (
            f"| {name} | {seed} | {description} | {overall:.3f} | {metric(record, 'all', 'estoi'):.3f} | "
            f"{healthy:.3f} | {healthy-e0_healthy:+.3f} | {pathology:.3f} | {metric(record, 'pathological', 'estoi'):.3f} |"
        )
    lines.append(row("E0 Teacher", "—", e0, "Pretrained / EMA"))
    for seed in args.seeds:
        for key, label in groups:
            if run_dir(key, seed) is None:
                continue
            record, eligible = collect(run_dir(key, seed), e0)
            records[key, seed] = record, eligible
            description = f"{Path(record['checkpoint']).stem} / {record['weights'].upper()}"
            if not eligible:
                description += " (below threshold, display only)"
            lines.append(row(label, seed, record, description))

    if len(args.seeds) > 1:
        lines.extend(["", "## Multi-Seed Summary", ""])
        for key, label in groups:
            done = [seed for seed in args.seeds if (key, seed) in records]
            accepted = [records[key, seed][0] for seed in done if records[key, seed][1]]
            if len(done) < 2 or len(accepted) < len(done):
                lines.append(f"- {label}: {len(done)}/{len(args.seeds)} seeds completed, {len(accepted)} meet Healthy threshold; skipped.")
                continue
            path = [metric(r, "pathological") for r in accepted]
            health = [metric(r, "healthy") for r in accepted]
            lines.append(f"- {label}: Pathological SI-SDR = {mean(path):.3f} +- {stdev(path):.3f} dB, Healthy = {mean(health):.3f} +- {stdev(health):.3f} dB ({len(done)} seeds).")
        ref_key, ref_label = groups[0]
        for key, label in groups[1:]:
            paired = [metric(records[key, s][0], "pathological") - metric(records[ref_key, s][0], "pathological")
                      for s in args.seeds if records.get((key, s), (0, False))[1] and records.get((ref_key, s), (0, False))[1]]
            if len(paired) >= 2:
                lines.append(f"- Paired {label} - {ref_label} Pathological SI-SDR = {mean(paired):+.3f} +- {stdev(paired):.3f} dB ({len(paired)} seeds).")
        lines.extend(["", "Error bars denote sample standard deviation across seeds."])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
