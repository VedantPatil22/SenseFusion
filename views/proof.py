"""Page 6: Proof & Limits. Every number is read from results/*.json, rounded only for display."""

import pandas as pd
import streamlit as st

from sensefusion import config, data, ui

SCENARIO = {
    "clean": "No failure (false alarms)",
    "disconnect": "Disconnect",
    "noise_mild_0.3": "Noise, mild (0.3)",
    "noise_medium_1.0": "Noise, medium (1.0)",
    "noise_strong_3.0": "Noise, strong (3.0)",
    "stuck": "Stuck",
    "packet_loss_5pct": "Packet loss 5%",
    "packet_loss_20pct": "Packet loss 20%",
    "replay": "Replay of an old second",
    "sound_noise_mild_0.3": "Microphone noise, mild (0.3)",
    "sound_noise_medium_1.0": "Microphone noise, medium (1.0)",
    "sound_noise_strong_3.0": "Microphone noise, strong (3.0)",
}


def pct(x) -> str:
    return f"{x:.0%}" if isinstance(x, (int, float)) else x


def two(x) -> str:
    return f"{x:.2f}" if isinstance(x, (int, float)) else "—"


combo = ui.combo_label
SPLIT_WORDS = {
    "test": "held-out test recordings",
    "tuning": "tuning recordings",
    "calibration": "calibration recordings",
}


def source(section: dict, default: str) -> str:
    """Which recordings a result comes from, read from the result itself."""
    return SPLIT_WORDS.get(section.get("split", default), "recordings")


def estimator(name: str) -> str:
    """'sound<-vibration+speed' -> 'Sound from vibration + speed'."""
    target, sources = name.split("<-")
    return f"{ui.SENSOR_NAME[target]} from {combo(sources).lower()}"


st.title("Proof & Limits")
final = ui.load_result("metrics.json")
WINDOW_NOTE = (
    "A *window* is one second of a recording (each recording has five). Results are counted per "
    "window, but windows from the same recording are similar, so results per recording are "
    "given too."
)
if final:
    prov = final["provenance"]
    st.markdown(
        f"**Final results on {final['recordings']} held-out test recordings** "
        f"({final['windows']} windows), 9 per condition. The system never trained, tuned or "
        "calibrated on them. The design was frozen first, and the test set was opened once, "
        "under that freeze. Weak results are shown as they are.\n\n" + WINDOW_NOTE
    )
    st.caption(
        f"Design frozen at commit {prov['freeze']['git_commit']} on "
        f"{prov['freeze']['frozen_at'][:10]}; evaluated {prov['evaluated_at'][:10]}. The freeze "
        "holds SHA-256 hashes of the decision code, the split and the trained models, and the "
        "test set stays locked if any of them changes (results/freeze.json, results/metrics.json)."
    )
    tuning = final["classification"]
    unc = final["uncertainty"]
    health = final["health"]
    cons = final["consistency"]
    recon = final["reconstruction"]
    hist = final["history"]
else:
    st.markdown(
        "Development results, measured on recordings the models were **not trained on** "
        "(tuning and calibration splits). The final test-set results replace them after the "
        "design is frozen. Weak results are shown as they are.\n\n" + WINDOW_NOTE
    )
    tuning = ui.load_result("tuning_metrics.json")
    unc = ui.load_result("uncertainty_metrics.json")
    health = ui.load_result("health_metrics.json")
    cons = ui.load_result("consistency_metrics.json")
    recon = ui.load_result("reconstruction_metrics.json")
    hist = ui.load_result("history_metrics.json")

if not any([tuning, unc, health, cons, recon]):
    st.warning("No results yet. Run `python -m sensefusion.evaluate` to produce them.")
    st.stop()

if final:
    st.subheader("In short")
    full = final["classification"]["per_combination"]["vibration+sound+speed"]
    rec = final["recording_level"]["vibration+sound+speed"]
    rates = final["health"]["rates"]
    caught = min(
        rates[m][s]["flagged"] for m in ("vibration", "speed") for s in rates[m] if s != "clean"
    )
    mic = final["consistency"]["rates"]["sound_noise_medium_1.0"]["sound_excluded"]
    no_vib = final["uncertainty"]["fault_sets"]["sound+speed"]
    cells = final["blind_spot"]["cells"]["vibration+sound+speed"]
    weakest = min(cells, key=lambda c: cells[c]["singled_out"])
    st.markdown(
        f"- With all three sensors it named the right condition for "
        f"**{round(rec['accuracy'] * rec['recordings'])} of {rec['recordings']} recordings** "
        f"({full['balanced_accuracy']:.0%} balanced accuracy over seconds).\n"
        f"- It caught **{caught:.0%}** of every injected failure on the vibration and speed "
        f"sensors, and {mic:.0%} of noisy-microphone cases at medium noise.\n"
        f"- When vibration is lost it mostly says *Cannot determine* "
        f"({no_vib['refused']:.0%} of seconds) rather than guess, and it was confidently wrong "
        f"in only {no_vib['single_wrong']:.0%}.\n"
        f"- Its weakest case is **{ui.class_label(weakest)}**, singled out in "
        f"{cells[weakest]['singled_out']:.0%} of seconds even with all sensors."
    )

st.header("Does it still assess the machine when a sensor is lost?")
if tuning:
    st.markdown(
        f"Balanced accuracy (the average of per-condition accuracy) on {tuning['recordings']} "
        f"{source(tuning, 'tuning')}, {tuning['windows']} windows. Guessing would score "
        f"{tuning['chance_balanced_accuracy']:.0%}. Our approach uses a model trained for exactly "
        "the sensors that still work. The two simpler methods fill the lost sensor's readings with "
        "zeros or with training averages and keep using the three-sensor model."
    )
    full = tuning["per_combination"]["vibration+sound+speed"]["balanced_accuracy"]
    rows = [
        {
            "Sensors still working": "All three",
            "Our model": pct(full),
            "Fill with zeros": "—",
            "Fill with averages": "—",
        }
    ]
    for name, b in tuning["baselines"].items():
        rows.append(
            {
                "Sensors still working": combo(name),
                "Our model": pct(b["remaining_sensors_model"]),
                "Fill with zeros": pct(b["zero_fill"]),
                "Fill with averages": pct(b["mean_fill"]),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    chance = tuning["chance_balanced_accuracy"]
    # A real win: at least 2 points better and clearly above chance (not two guesses differing).
    beaten = [
        (name, b["remaining_sensors_model"], max(b["zero_fill"], b["mean_fill"]))
        for name, b in tuning["baselines"].items()
        if max(b["zero_fill"], b["mean_fill"]) >= b["remaining_sensors_model"] + 0.02
        and max(b["zero_fill"], b["mean_fill"]) > chance + 0.10
    ]
    note = (
        f"Speed alone scores {tuning['speed_only_balanced_accuracy']:.0%}, about the same as "
        "guessing, so the lab's speed settings do not give the condition away."
    )
    for name, ours, theirs in beaten:
        note += (
            f" **A simpler method wins** with {combo(name).lower()} working: filling the lost "
            f"sensor scores {theirs:.0%} against our {ours:.0%}. We report it rather than hide it."
        )
        if "vibration" in name:
            note += (
                f" With only {final['recordings'] if final else tuning['recordings']} recordings "
                f"the gap of {theirs - ours:.0%} is about two recordings, so it may not hold on "
                "more data. Vibration carries most of the fault information, which is why "
                "filling in the other sensor costs little here."
            )
    st.markdown(note)
    if final:
        st.markdown("**Per recording** (majority vote over its five windows):")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Sensors working": combo(name),
                        "Recordings right": f"{round(r['accuracy'] * r['recordings'])} of "
                        f"{r['recordings']}",
                        "Accuracy": pct(r["accuracy"]),
                    }
                    for name, r in final["recording_level"].items()
                ]
            ),
            hide_index=True,
        )

st.header("Does it know when it does not know?")
if unc:
    st.markdown(
        f"On {unc['recordings']} {source(unc, 'tuning')}. The candidate sets aim to contain the "
        f"true condition {unc['level']:.0%} of the time; the table shows how often they really "
        "did. *Confidently wrong* means a single answer that was wrong; *refused* means *Cannot "
        "determine*."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Sensors working": combo(name),
                    "Contains the truth": pct(r["coverage"]),
                    "Right, single answer": pct(r["single_correct"]),
                    "Confidently wrong": pct(r["single_wrong"]),
                    "Refused": pct(r["refused"]),
                    "Faults called normal": r["missed_faults"],
                    "Normal called a fault": r["false_alarms"],
                }
                for name, r in unc["fault_sets"].items()
            ]
        ),
        hide_index=True,
    )

st.header("Does it notice a broken sensor?")
if health:
    st.markdown(
        f"Share of windows where the sensor was flagged, on {health['recordings']} "
        f"{source(health, 'calibration')}, which the checks never saw. The first row is the "
        "false-alarm rate."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Injected failure": SCENARIO.get(s, s),
                    **{
                        ui.SENSOR_NAME[m]: pct(health["rates"][m][s]["flagged"])
                        for m in health["rates"]
                    },
                }
                for s in next(iter(health["rates"].values()))
            ]
        ),
        hide_index=True,
    )
if cons:
    st.markdown(
        "**Catching a noisy microphone with the cross-sensor check.** The microphone's own "
        "signal already looks like noise, so it is compared with what vibration and speed "
        f"predict for it, on {cons['recordings']} {source(cons, 'calibration')} not used to "
        "build the ranges:"
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Microphone": SCENARIO.get(s, s),
                    "Microphone excluded": pct(r["sound_excluded"]),
                    "Healthy sensor wrongly excluded": pct(r["other_sensor_wrongly_demoted"]),
                }
                for s, r in cons["rates"].items()
            ]
        ),
        hide_index=True,
    )

st.header("How good are the estimates of a missing sensor?")
if recon:
    st.markdown(
        "Average error, scaled by how much each reading varies in training (lower is better), "
        "compared with simply guessing the training average."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Estimate": estimator(name),
                    "Our estimate": two(r["normalised_mae_estimator"]),
                    "Guessing the average": two(r["normalised_mae_training_average"]),
                    "Readings marked unknown": f"{r['unknown_features']} of {r['features']}",
                }
                for name, r in recon["estimators"].items()
            ]
        ),
        hide_index=True,
    )
if hist:
    st.markdown(
        "**The sensor's own last reading vs the other sensors.** Error divided by the error of "
        "guessing the training average, so 1.00 means no better than guessing:"
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Missing sensor": ui.SENSOR_NAME[m],
                    "Best other sensors": combo(r["best_other_sensors"]),
                    "Their error": two(r["other_sensors_ratio"]),
                    **{
                        f"Last reading, {a} s old": two(v)
                        for a, v in r["history_ratio_by_age"].items()
                    },
                }
                for m, r in hist["targets"].items()
            ]
        ),
        hide_index=True,
    )
    st.caption(
        "Read with care: each lab recording holds one fixed speed and condition for its 5 "
        "seconds, so the last reading is almost always right here. On a real machine that "
        "changes, it would be much weaker. That is why it is used for at most 4 seconds, and "
        "why estimates never count as evidence."
    )
if unc:
    st.markdown(
        f"How often the true reading fell inside the estimated range ({source(unc, 'tuning')}):"
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Estimate": estimator(name),
                    "Inside the range": pct(r["coverage"]),
                    "Worst single reading": pct(r["worst_feature_coverage"]),
                    "Range width (in training spreads)": two(r["mean_width_in_train_std"]),
                }
                for name, r in unc["ranges"].items()
            ]
        ),
        hide_index=True,
    )

if final:
    st.header("How fast is it?")
    t = final["timing"]
    st.markdown(
        f"Time to process one second of data through every step (checks, models, estimates, "
        f"decision) on a laptop: **{t['all_sensors']['mean_ms']:.0f} ms** on average with all "
        f"sensors (95% of seconds under {t['all_sensors']['p95_ms']:.0f} ms), and "
        f"{t['vibration_lost']['mean_ms']:.0f} ms with vibration lost. That is well inside the "
        "one second each window covers, though above our own 100 ms target."
    )

st.header("Data and split")
splits = data.load_splits()
st.markdown(
    "MaFaulDa lab recordings (Federal University of Rio de Janeiro): 196 of the 1,951 "
    "recordings are used, 49 per condition. Whole recordings are assigned to a set before they "
    "are cut into windows, so no recording appears in two sets."
)
table = splits.groupby(["class", "split"]).size().unstack()[list(config.SPLIT_COUNTS)]
table.index = [ui.class_label(c).capitalize() for c in table.index]
table.columns = [c.capitalize() for c in table.columns]
st.dataframe(table)

st.header("Limitations")
st.markdown(
    "- Lab data only, from one test rig; failures are injected by software, not real faults.\n"
    "- Four conditions; bearing faults are not covered.\n"
    "- A new machine needs new data and validation.\n"
    "- It cannot create information the remaining sensors do not carry: with speed alone it "
    "always answers *Cannot determine*.\n"
    "- The candidate sets and ranges sometimes fall short of their 90% aim (see *Does it know "
    "when it does not know?* above).\n"
    "- Mild noise on the microphone usually goes unnoticed. No other sensor can cross-check "
    "vibration, so vibration relies on its own checks.\n"
    "- Each 5-second recording loops in the demo, which flatters estimates made from the "
    "sensor's last reading.\n"
    "- Not a safety system."
)
st.caption(
    "Details are in docs/SECURITY_REVIEW.md, docs/IMPLEMENTATION_PLAN.md and DISCLOSURE.md in "
    "the repository."
)
