"""Page 6: Proof & Limits (M1 version). Every number is read from results/*.json."""

import pandas as pd
import streamlit as st

from sensefusion import config, data, ui

st.title("Proof & Limits")
st.markdown(
    "Development results, measured on recordings the models were **not trained on** (tuning and "
    "calibration splits). The final test-set results are added after the design is frozen. "
    "Weak results are shown as they are."
)

tuning = ui.load_result("tuning_metrics.json")
unc = ui.load_result("uncertainty_metrics.json")
health = ui.load_result("health_metrics.json")
cons = ui.load_result("consistency_metrics.json")
recon = ui.load_result("reconstruction_metrics.json")

if not any([tuning, unc, health, cons, recon]):
    st.warning("No results yet. Run `python -m sensefusion.evaluate` to produce them.")
    st.stop()

st.header("Does it still assess the machine when a sensor is lost?")
if tuning:
    st.markdown(
        f"Balanced accuracy on {tuning['recordings']} recordings ({tuning['windows']} windows); "
        f"chance is {tuning['chance_balanced_accuracy']:.2f}. Our route uses a model trained for "
        "exactly the sensors that still work; the baselines fill the missing sensor's features "
        "with zeros or training averages and use the three-sensor model."
    )
    rows = []
    for name, b in tuning["baselines"].items():
        rows.append(
            {
                "Sensors still working": name,
                "Our model": b["remaining_sensors_model"],
                "Zero-fill baseline": b["zero_fill"],
                "Mean-fill baseline": b["mean_fill"],
            }
        )
    full = tuning["per_combination"]["vibration+sound+speed"]["balanced_accuracy"]
    rows.insert(
        0,
        {
            "Sensors still working": "vibration+sound+speed (all)",
            "Our model": full,
            "Zero-fill baseline": "—",
            "Mean-fill baseline": "—",
        },
    )
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        f"Speed alone scores {tuning['speed_only_balanced_accuracy']:.2f}: lab speed settings do "
        "not leak the condition. Where a baseline ties our model, it is shown as a tie."
    )

st.header("Does it know when it does not know?")
if unc:
    st.markdown(
        f"On {unc['recordings']} tuning recordings. Target level {unc['level']:.0%}; coverage is "
        "**measured, not guaranteed**. *Confidently wrong* means a single answer that was wrong; "
        "*refused* means *Cannot determine*."
    )
    st.dataframe(
        ui.results_frame(
            unc["fault_sets"],
            {
                "coverage": "Covers truth",
                "single_correct": "Right, single answer",
                "single_wrong": "Confidently wrong",
                "refused": "Refused",
                "missed_faults": "Faults called normal",
                "false_alarms": "Normal called fault",
            },
        )
    )

st.header("Does it notice a broken sensor?")
if health:
    st.markdown(
        f"Share of windows flagged, on {health['recordings']} calibration recordings the "
        "thresholds never saw. *Clean* is the false-alarm rate."
    )
    rates = health["rates"]
    st.dataframe(
        pd.DataFrame({m: {s: v["flagged"] for s, v in sc.items()} for m, sc in rates.items()})
    )
if cons:
    st.markdown(
        "**With the cross-sensor consistency check** (calibration windows not used for the ranges):"
    )
    st.dataframe(pd.DataFrame(cons["rates"]).T.drop(columns="windows"))

st.header("How good are the estimates of a missing sensor?")
if recon:
    st.markdown(
        "Error normalised by each feature's training spread (lower is better), against "
        "simply guessing the training average."
    )
    st.dataframe(
        ui.results_frame(
            recon["estimators"],
            {
                "normalised_mae_estimator": "Estimator",
                "normalised_mae_training_average": "Training average",
                "unknown_features": "Features marked unknown",
                "features": "Features",
            },
        )
    )
hist = ui.load_result("history_metrics.json")
if hist:
    st.markdown(
        "**Last healthy reading vs other sensors** (tuning; error divided by the error of "
        "guessing the training average, so 1.0 means no better than average):"
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Missing sensor": ui.SENSOR_NAME[m],
                    "Best other sensors": r["best_other_sensors"],
                    "Other sensors": r["other_sensors_ratio"],
                    **{
                        f"Last reading, {a} window(s) old": v
                        for a, v in r["history_ratio_by_age"].items()
                    },
                }
                for m, r in hist["targets"].items()
            ]
        ),
        hide_index=True,
    )
    st.caption(
        "**Read with care:** each lab recording holds one fixed speed and condition for its 4.9 s, "
        "so the last reading is almost always right here. On a real machine that changes, it "
        "would be much weaker. This is why it is used for at most 4 s, and why estimates are "
        "never used as evidence."
    )
if unc:
    st.markdown("Range coverage on tuning recordings:")
    st.dataframe(
        ui.results_frame(
            unc["ranges"],
            {
                "coverage": "Inside range",
                "worst_feature_coverage": "Worst feature",
                "mean_width_in_train_std": "Width (training spreads)",
            },
        )
    )

st.header("Data and split")
splits = data.load_splits()
st.markdown(
    "MaFaulDa lab recordings (UFRJ), 196 of 1,951 used, 49 per condition. Whole recordings are "
    "split before cutting windows, so no recording appears in two sets."
)
st.dataframe(splits.groupby(["class", "split"]).size().unstack()[list(config.SPLIT_COUNTS)])

st.header("Limitations")
st.markdown(
    "- Lab data only, from one test rig; failures are injected by software, not real faults.\n"
    "- Four conditions; bearing faults are not covered.\n"
    "- A new machine needs new data and validation.\n"
    "- It cannot create information the remaining sensors do not carry: with speed alone it "
    "always answers *Cannot determine*.\n"
    "- Measured coverage is below the 90% target in places (see section 2).\n"
    "- Mild noise on the microphone usually goes unnoticed; vibration has no other sensor able "
    "to cross-check it, so it relies on its own checks.\n"
    "- Each 4.9 s recording is looped in the demo, which makes estimates from recent history "
    "look better than they would on a real machine.\n"
    "- Not a safety system."
)
st.caption(
    "Details: docs/SECURITY_REVIEW.md, docs/IMPLEMENTATION_PLAN.md and DISCLOSURE.md in "
    "the repository."
)
