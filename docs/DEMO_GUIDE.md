# SenseFusion demo guide

A plain-language guide to running the website and understanding every part of it. You do not need
to know machine learning to follow it.

**One sentence first.** SenseFusion watches a machine through three sensors. When you break one of
them, it works out *which* sensor went wrong, stops trusting it, keeps judging the machine with the
sensors that still work, and shows a careful estimate of what the broken sensor would be reading.
It never pretends the estimate is a real measurement.

**What is real and what is not.** The machine data is real: lab recordings from the MaFaulDa
dataset (Federal University of Rio de Janeiro). Nothing is connected to a live machine. The
sensor failures are **injected by software on purpose**. The demo replays recorded lab data with
injected failures. It is not a safety system.

---

## Part 1. Starting the website

You need the project folder with the `.venv` environment, the `data/` folder and the trained
models in `artifacts/models/`. Setup is covered in the README.

1. Open PowerShell in the project folder (`D:\SenseFusion`).
2. Run:

   ```powershell
   .venv\Scripts\python -m streamlit run app.py
   ```

3. Your browser opens `http://localhost:8501`. If it does not, open that address yourself.
4. On the very first visit you may see *"Loading the trained models (first visit only, a few
   seconds)"*. Wait for it. Later pages open instantly.
5. To stop the website, press `Ctrl + C` in the PowerShell window.

If a page says the models are missing, the training step has not been run. See the README.

---

## Part 2. Words you will see everywhere

| Word | What it means |
|---|---|
| **Sensor** | One of the three measuring devices: **Vibration** (six channels on two bearings), **Sound** (a microphone) and **Rotation speed** (a tachometer that pulses once per turn). |
| **Second / window** | The data plays one second at a time. Each recording is about 5 seconds long, so it has 5 windows, and it loops. |
| **Machine condition** | The state of the machine, not the sensors. One of: **Normal**, **Imbalance** (the rotor's mass is uneven, so it shakes once per turn), **Horizontal misalignment** (the two shafts are offset sideways), **Vertical misalignment** (offset up or down). |
| **✓ OK** | The sensor passed every check. Its readings are used as evidence. |
| **⚠ Degraded** | The sensor is sending data, but something is wrong with it (noise, stuck, lost samples, repeated data). Not used as evidence. |
| **✕ Missing** | No data, or more than half of it lost. Not used as evidence. |
| **↻ Recovering 1/3, 2/3** | The sensor came back and is on probation. It must look clean for 3 seconds in a row before it is trusted again. |
| **● Observed** (solid blue) | Measured by a working sensor. Used as evidence. |
| **◐ Inferred** (dashed amber) | An *estimate* of what a broken sensor would read. Shown so you are not blind. **Never used as evidence.** |
| **○ Unknown** (grey) | Nothing usable: no measurement and no estimate it can stand behind. |
| **Likely low / Likely high** | The range the true value should fall in about 9 times out of 10. |
| **Cannot determine** | The evidence fits more than one condition, so SenseFusion refuses to guess. This is a deliberate answer, not a crash. |
| **Quality score** | 0 to 1: how normal a sensor's readings look compared with clean data. 1 = typical, 0 = far from normal. It is *not* a probability. |
| **Model score** | How strongly the model leans to each condition, using working sensors only. |

**The one idea to remember:** *sensor health* and *machine condition* are two different questions.
Three perfectly working sensors can still report a faulty machine.

---

## Part 3. The sidebar (left side, on every page)

| Block | What it does |
|---|---|
| **Page list**: Home, Live Monitor, Inside the Estimate, Recovery & Trust, Blind Spot Map, Proof & Limits, Help & Guide | Moves between pages. Your replay keeps its state when you switch pages: the broken sensor stays broken, and the estimate pages show the same moment. |
| **Replay line** (small dot plus "Replaying lab recordings (MaFaulDa). Failures are injected on purpose.") | An honesty notice. It changes nothing. It is there so nobody mistakes the demo for a live machine. |

---

## Part 4. Home page

The front door. It explains the project in about a minute and sends you to the demo.

**Welcome window (first visit only).** The first time you reach Home in a visit, a small window
opens over the page with the seven tour steps in short form and a **Got it** button that closes it and keeps you
on Home. It does not come back during that visit; the same help stays on the **Help & Guide** page.

| Block | What it shows | What it changes |
|---|---|---|
| **Title and headline** ("When a sensor fails, it keeps judging the machine and says what it can't know.") | The whole idea in one line, plus a short description. | Nothing. |
| **Start the demo** button (blue, under the description) | Opens Live Monitor. | Only moves you to that page. |
| **See it in 12 seconds** | An animation of the flow: data comes in → a sensor fails → health checks catch it → the model uses only trusted sensors → the estimate is shown in amber but kept out of the decision. | Nothing. Purely explanatory. |
| **Same idea as a still diagram** (fold-out) | The same flow as a static diagram, for people who prefer not to watch motion. The dotted arrow reads "shown, never used as evidence". | Nothing. |
| **Try it** (4 steps: Play, Break a sensor, Watch it adapt, Restore it) | The quickest recipe for the demo. | Nothing. |
| **The problem / Who it is for / What it does** | Three short columns: why sensors failing matters, the user (a maintenance technician), and the answer. | Nothing. |
| **What the challenge asks, and where to see it** | Two tables mapping each requirement of problem statement SNH-AI-04 to the page where a judge can check it. | Nothing. Use it as a checklist when presenting. |
| **Pages** | A link to each page, including Help & Guide, with one line on what it is for. | Moves you to that page. |
| **Machine conditions** | Plain explanations of the four conditions. | Nothing. |

---

## Part 5. Live Monitor (the main demo)

This is where everything happens. From top to bottom:

### 5.1 Replay controls (the top row)

| Control | What it does | Effect on the system |
|---|---|---|
| **Recording** dropdown ("Recording 01, 37.9 Hz" and so on) | Picks which lab recording plays. The number after it is the machine's rotation speed. These recordings were **never used to build the system** (they are the held-out test set). The name does not reveal the machine's condition, on purpose. | Starts the new recording from its first second. Memory of the previous recording (last readings, repeat check) is cleared, but your broken sensors stay broken. |
| **Play / Pause** | Plays the recording one second at a time, automatically, or stops it. | Each second is fed through the whole system: checks, model, estimates, decision. It pauses by itself after about 10 minutes unattended. |
| **Step** | Plays exactly one more second, then waits. | The same as one tick of Play. **Best for presenting**: you control the pace and can explain each change. |
| **Speed 1× / 2× / 4×** | How fast Play runs: 1, 2 or 4 seconds of data per real second. | Speed only. It changes nothing about the results. |
| **Reset session** | Starts fresh. | Clears trust scores, adjusted ranges, history, all failures and the event log. Use it between demos. |

### 5.2 "How to read this screen" and the link to Help & Guide

A closed fold-out that explains the two questions (machine vs sensors), the Simulator and the
Evaluation view, and a link to the **Help & Guide** page for the words used on the screen and what
each failure does. They change nothing.

### 5.3 Status bar (thin bar that stays pinned at the top while you scroll)

Shows **Machine: <verdict>** plus each sensor's status (✓ OK, ⚠ Degraded, ✕ Missing,
↻ Recovering). Its left edge is coloured: green for normal, red for a fault, purple for *Cannot
determine*. It flashes briefly when something changes, so you can see a change without scrolling
back up. Read-only.

### 5.4 Simulator (you) panel

**This is the only place where you change things.** You play "the real world" here. SenseFusion is
**not told** what you choose; it only sees the signals that come out.

| Control | What it does to the signal | What SenseFusion should do |
|---|---|---|
| **Vibration / Sound / Rotation speed sensor** dropdowns, set to **Healthy** | Nothing. The real recorded signal passes through. | Uses the sensor as evidence (✓ OK). |
| **Disconnect** | No data arrives at all. | ✕ Missing, reason "no data received". The chart shows "No data received". |
| **Noise** (+ slider "Noise level (× signal spread)", 0.1 to 3.0) | Adds random noise on top of the signal. 1.0 means noise as large as the signal's normal spread. | ⚠ Degraded, usually "noise level too high" or "readings unlike normal operation". For **Sound**, the microphone already sounds noisy, so it is caught by comparing it with what vibration and speed predict. It catches this reliably at 1.0 and above, but **mild noise (around 0.3) on the microphone usually goes unnoticed**. This is an honest, documented limit. |
| **Stuck** | The sensor freezes at one value (a flat line). | ⚠ Degraded, reason "flat signal (stuck)". |
| **Packet loss** (+ slider "Share of packets lost", 5% to 90%) | Drops that share of samples. | ⚠ Degraded, "samples lost". Above 50% lost it counts as ✕ Missing. |
| **Mystery failure** button | Breaks **one random sensor in a random way** (disconnect, noise, stuck, packet loss, or a replay of an old second) and does not tell you or SenseFusion which. The dropdowns lock while it is active. | It should find the broken sensor from the signals alone. Check whether it was right in the Evaluation view (5.10). |
| **Restore all sensors** | Sets every sensor back to Healthy and ends the mystery. | Restored sensors go through the 3-second probation (↻ Recovering 1/3 → 2/3 → 3/3 → ✓ OK). |

The caption under the buttons explains why mild microphone noise is not among the mystery
failures: the system was measured to miss it, so it would not be a fair test.

### 5.5 Next-step guide (the line under the Simulator, sometimes with an "Open that page" link)

It tells you what just happened and where to look next. Examples:

- All healthy: *"All three sensors are working ... Next: break a sensor ..."*
- A sensor flagged: *"SenseFusion found a problem with Sound: noise level too high. It no longer
  uses that sensor as evidence ..."*, with a link to **Inside the Estimate**.
- A sensor returning: *"... checking it against the other sensors before trusting it ..."*, with a
  link to **Recovery & Trust**.
- *Cannot determine* with healthy sensors: a link to the **Blind Spot Map**.

Read-only. Follow the link if you want the detail.

### 5.6 Machine assessment (the big coloured tag)

The main answer. Its parts:

| Part | Meaning |
|---|---|
| Line under the heading (recording name, "pass 1, second 3 of 5", live replay or paused) | Where you are in the replay. |
| **Big verdict** | One of: **Likely normal**, **Likely imbalance**, **Likely horizontal / vertical misalignment**, **Likely X, verify manually** (one answer, but a sensor is not OK, so double-check), or **Cannot determine**. |
| Colour | Green = normal, red = fault, purple = Cannot determine. |
| **Candidates** (only for Cannot determine) | The conditions it could not choose between. |
| Explanation sentence | One plain sentence on what the verdict means. |
| **Evidence** | *strong* (all 3 sensors), *partial* (1 or 2), or *none*. Lists which sensors were used. |
| **Next action** | What a technician should do, for example "Plan an inspection of shaft alignment ...; also repair the sound sensor", or "Inspect; restore the vibration sensor, it best separates these candidates". |
| **Processing** | How long this second took to analyse, in milliseconds. |

Important: the verdict comes **only from sensors marked ✓ OK**. Estimates are never fed into it.

### 5.6b For comparison: a simpler system (appears only while a sensor is not trusted)

Under the verdict, a short paragraph labelled *not used by SenseFusion* says what a simpler system
would answer. That system fills the lost sensor's readings with training averages and keeps using
the three-sensor model, so it always names one condition and never flags a sensor. The paragraph
gives its model score and, from Proof & Limits, how that method and SenseFusion's model each scored
on the held-out recordings with the same sensors. Sometimes the simpler method scores higher (with
speed lost, 97% against 92%), and the paragraph says so. It changes nothing in SenseFusion's answer.

### 5.7 Sensor health (three panels: Vibration, Sound, Rotation speed)

Each panel shows:

| Part | Meaning |
|---|---|
| **Status badge** | ✓ OK, ⚠ Degraded, ✕ Missing or ↻ Recovering (with three small bars filling up). The panel pulses once when the status changes. |
| **Provenance tag** | ● Observed (used as evidence), ◐ Inferred (being estimated) or ○ Unknown. |
| **Quality line** | "All checks passed" for a healthy sensor. Otherwise "Readings look typical / less typical / unusual (quality score 0.xx)". Hover over it to see the score explained. |
| **Why:** | The checks it failed, in plain words: no data received, samples lost, flat signal (stuck), level outside the normal range, noise level too high, signal clipping, readings unlike normal operation, repeated data, or "inconsistent with other sensors" (from the cross-check between sensors). |
| **Small chart** | The first 0.1 s of what this sensor actually sent. Solid blue = trusted. Grey dotted with "Received, excluded from the decision" = received but not trusted. "No data received" = nothing arrived (it never draws a fake line). |
| Caption under the chart | Says whether its readings are being estimated below, or that no estimate is possible. |

### 5.8 Estimated readings for sensors that are not trusted (appears only when a sensor is broken)

For each untrusted sensor:

- A header with the sensor name, the ◐ Inferred tag, **Based on** (the other sensors, its own last
  healthy reading "x s ago", or both) and **Reliability** ("usable", "check by hand before relying
  on it", or "unknown").
- A table of its key readings with columns: **Reading** (plain name), **Estimate** (≈ value),
  **Likely low**, **Likely high**, **Based on**. "unknown" means neither method could do better than
  guessing the average, so it does not pretend.
- For vibration, a fold-out with all 54 estimated readings.

These numbers are shown **so you are not blind**. They do not affect the verdict.

### 5.9 How it decided (left) and Event log (right)

**How it decided**:

- **Sensors used as evidence**: which sensors fed the verdict.
- **Model in use**: there is a separate model for every combination of working sensors (7 in
  total), and this names the one in use.
- **Suggested sensor to restore**: the sensor that would best settle a *Cannot determine*.
- **Score table**: each condition with its model score bar and whether it is a **candidate**. A
  condition becomes a candidate when its score clears a threshold tuned on held-out data. One
  candidate gives a "Likely" verdict; two or more give "Cannot determine".

**Event log**: the last 10 things that happened, newest first, with "Pass n, second m" stamps (for
example a failure injected, a sensor flagged, recovery progress). The stamps do not reveal the
recording's true condition.

### 5.10 Evaluation view (fold-out at the very bottom): the answer key

**The system never sees this.** It is for you and the judges.

- The **true condition** of the recording, its severity, the file and which second.
- Whether the assessment above was **correct**, **wrong** or **refused** (Cannot determine).
- During a mystery failure: **Reveal the mystery failure** tells you which sensor was broken and
  how. Compare it with what the sensor panels said.
- For each broken sensor, a chart of the **hidden original signal** before the failure, so you can
  see what was damaged.

---

## Part 6. Inside the Estimate

**When to open it:** after you break a sensor on Live Monitor. If all sensors are healthy it says
there is nothing to estimate and gives a link back.

| Block | What it shows | What it changes |
|---|---|---|
| **Sensor being estimated** selector | Pick which broken sensor to look at (only broken ones appear). | Switches the page to that sensor. |
| **Status line** with the ◐ Inferred tag | "Sound is degraded: these values are estimates, not measurements." | Nothing. |
| **Estimated from / Estimate label / Trust from recoveries** | Where the estimate comes from; its label (usable, verify manually, unknown); and its trust score from past recoveries (0.50 = no evidence yet). | Nothing. |
| Grey explanation | Two methods compete reading by reading: predicting from the healthy sensors, or reusing the sensor's own last healthy reading (up to about 4 seconds old). The one with the smaller error on held-out data wins. It also says how many readings are unknown, and warns that the last-reading method looks better here than it would on a real, changing machine. | Nothing. |
| **Key estimated readings** table (+ fold-out with all readings) | The same table as on Live Monitor: estimate and likely range. | Nothing. |
| **Trend: measured, then estimated** | A chart over the replay for one reading you choose in the **Feature** dropdown. **Solid blue** = measured while the sensor was healthy; **dashed amber with a shaded band** = estimated after it broke; a gap = nothing known. The clearest picture of "inferred is never shown as observed". | The dropdown only changes which reading is drawn. |
| **What the cross-sensor model relies on** | Bar chart of the inputs the model that predicts this sensor from the other sensors leans on most. It explains only the readings marked "other sensors" in the table; the caption says how many that is right now. If no other sensor works, the page says there is no such model to describe. | Nothing. It is not proof of cause for this particular second. |

---

## Part 7. Recovery & Trust

**When to open it:** after you break a sensor and then set it back to Healthy (or press Restore all).

How recovery works: a returning sensor is not trusted at once. For 3 clean seconds in a row, its
real readings are compared with the estimate made from the *other* sensors. Only then does it
switch back to ● Observed. If it comes back still faulty, the count restarts and nothing changes.

| Block | What it shows | What it changes |
|---|---|---|
| **Reset session** button | The same as on Live Monitor. | Clears trust, ranges, history, failures and log. |
| Empty-state message | If nothing has come back yet, the steps to make it happen. | Nothing. |
| **Returning sensors** | A progress bar per sensor on probation: "Sound: 2 of 3 clean seconds". | Nothing. |
| **Trust in each estimate** table | For each estimator ("Estimate of Sound from vibration, rotation speed"): how many real comparisons landed **inside the range**, and the **Trust** score = (inside + 1) / (compared + 2). It starts at 0.50 (no evidence) and moves only with real comparisons. | Nothing; it updates as recoveries happen. |
| **Range width after recalibration** | If an estimate missed, its range is widened a little (and narrowed slightly on hits). Shows the level and half-width before and now. Often the width does not change, because the step is small and calibration data is limited; the caption says so. The fault model is **never retrained** here. | Nothing. |
| **Recovery log** | Each recovery event with trust before → after. The fold-out **Estimate vs actual for this second** lists each reading's estimate, the real returned value, the error, and whether it was inside the range. | Nothing. |

**Demo recipe:** Live Monitor → set Sound to Disconnect → Step twice → set Sound back to Healthy →
Step three times → open Recovery & Trust.

---

## Part 8. Blind Spot Map

**What it answers:** "If only these sensors work, which machine conditions can the system still
tell apart?"

| Block | What it shows | What it changes |
|---|---|---|
| Intro and grey caption | Where the numbers come from: the held-out test recordings, measured once after the design was frozen, 9 recordings per cell. With so few, one recording moves a cell by about 11 points. | Nothing. |
| **Show** selector: Correctly singled out / Confidently wrong / Refused | Which measure the heatmap colours. Singled out = one correct answer; confidently wrong = one wrong answer; refused = Cannot determine. | Changes only the heatmap. |
| **Heatmap** | Rows = true condition. Columns = the 7 combinations of working sensors. Each cell = the share of seconds. **The column outlined in black** is the sensor set in use on your Live Monitor right now. | Nothing. Break sensors on Live Monitor and the outline moves. |
| **What the map says** | Automatic takeaways computed from the numbers, for example which sensor sets refuse instead of guessing, and the weakest condition. | Nothing. |
| **Cell details** (two dropdowns + four numbers) | Pick a true condition and a sensor set to read one cell exactly: singled out, confidently wrong, refused, and how many recordings and seconds it is based on. | Nothing. |

---

## Part 9. Proof & Limits

All numbers are read from saved result files. Nothing is typed in by hand. Weak results are shown
as they are.

| Block | What it shows |
|---|---|
| **Header and provenance caption** | Final results on 36 held-out test recordings (180 seconds), 9 per condition. The design was frozen (commit and date shown) before the test set was opened once. |
| **In short** | Four headline facts: with all sensors, 35 of 36 recordings right (97% balanced accuracy); 100% of injected failures caught on vibration and speed, and noisy-microphone cases caught at medium noise; with vibration lost it mostly says Cannot determine rather than guess; and the weakest case (horizontal misalignment). |
| **Accuracy with a sensor lost** | Accuracy for each set of working sensors, against two simpler methods (fill the lost sensor with zeros, or with averages). It openly reports the one case where a simpler method wins. A per-recording table follows. |
| **Candidate sets and refusals** | How often the candidate set really contained the true condition (aim: 90%), how often it was right with one answer, confidently wrong, or refused, and counts of faults called normal and false alarms. |
| **Detecting a broken sensor** | For each injected failure, how often each sensor was flagged. The first row is the false-alarm rate. Then the microphone cross-check table, including how often a healthy sensor was wrongly excluded (0). |
| **Estimates of a missing sensor** | Error of each estimator against simply guessing the average (lower is better), and how many readings are marked unknown. Then the last-reading method by age, with a warning on why it looks too good on lab data. Then how often the true value fell inside the range. |
| **Processing time** | About 124 ms per second of data on average (95% under about 172 ms). Well inside one second, though above the project's own 100 ms target. |
| **Data and split** | 196 of 1,951 recordings used, 49 per condition, split per condition 26 train / 5 tuning / 9 calibration / 9 test. Whole recordings are assigned before cutting into seconds, so nothing leaks between sets. |
| **Limitations** | Lab data from one rig; software-injected failures; four conditions only; no bearing faults; a new machine needs new data; speed alone always gives Cannot determine; ranges sometimes fall short of 90%; mild microphone noise usually missed; looping flatters the last-reading estimate; not a safety system. |

This page has no controls. It is the evidence page for judges.

---

## Part 10. Help & Guide

The last page in the sidebar. It collects all the help in one place, so the other pages stay short.

| Block | What it shows |
|---|---|
| **A two-minute tour** | Seven steps through the whole demo, covering each part of the brief (flagging with a reason, estimates kept out of the verdict, the Blind Spot Map, recovery), with a link to Live Monitor. |
| **What each failure does** | Each Simulator choice, the status it produces and the reason the site shows (the same table as Part 12 below). |
| **Which page answers what** | One question per page, with a link to it. |
| **Run it on your own computer** | The one-command setup, with a link to the README. |
| **Words used on the site** | The glossary: conditions, sensor status, Observed / Inferred / Unknown, the scores and ranges. |

It changes nothing; every block is explanation or a link.

---

## Part 11. Ready-made demo scripts

### A. The 2-minute judge demo

1. **Home** → press **Start the demo**.
2. **Live Monitor** → press **Step** twice. Point at the green or red tag and say: "all three
   sensors are working, so evidence is strong."
3. In the Simulator set **Vibration sensor → Disconnect**. Press **Step**.
   - Vibration panel: ✕ Missing, "no data received".
   - The tag changes: often to **Cannot determine** with candidates, because without vibration
     the other sensors single out few faults (see the Blind Spot Map). Point out: "it refuses to guess instead of being confidently wrong."
   - Amber estimates appear in the estimate section: "shown, never used as evidence."
4. Set **Vibration** back to **Healthy**. Press **Step** three times: ↻ Recovering 1/3 → 2/3 → 3/3 →
   ✓ OK. Open **Recovery & Trust** to show the comparisons and trust.
5. Back on Live Monitor, press **Mystery failure**, then **Step**. Ask the judge: "which sensor
   broke?" Then open **Evaluation view → Reveal the mystery failure**.
6. Finish on **Proof & Limits → In short**.

### B. Show an honest limit

Set **Sound → Noise** and drag the slider to **0.3**. Press Step a few times: it usually stays ✓ OK
(missed). Drag it to **1.0** or more: it is caught as "inconsistent with other sensors". Proof
& Limits shows the same numbers measured on held-out data.

### C. Show "inferred is never observed"

Break **Sound** (Disconnect), Step 4 or 5 times, then open **Inside the Estimate → Trend**. The
line turns from solid blue (measured) to dashed amber with a band (estimated).

### D. Show the blind spots

Disconnect **Vibration**, then open **Blind Spot Map**. The outlined column moves to "Sound +
rotation speed", and you can see how much more it refuses there.

---

## Part 12. What each failure should produce (quick table)

| You set | Status you should see | Reason shown |
|---|---|---|
| Disconnect | ✕ Missing | no data received |
| Noise (vibration or speed) | ⚠ Degraded | noise level too high, or readings unlike normal operation |
| Noise on Sound, 1.0 or more | ⚠ Degraded | inconsistent with other sensors |
| Noise on Sound, around 0.3 | usually ✓ OK (missed) | a known limit |
| Stuck | ⚠ Degraded | flat signal (stuck) |
| Packet loss up to 50% | ⚠ Degraded | samples lost |
| Packet loss above 50% | ✕ Missing | samples lost |
| Replay (mystery only) | ⚠ Degraded | repeated data (an old second replayed) |
| Back to Healthy | ↻ Recovering 1/3 → 3/3 → ✓ OK | — |

One small quirk: a replayed-data failure is caught by remembering seconds already seen. Because
each recording loops, that memory is cleared when the loop restarts, so a replay injected exactly
at the loop point can pass once. This is documented as S39 in `docs/SECURITY_REVIEW.md`.

---

## Part 13. Troubleshooting

| Problem | Fix |
|---|---|
| The page says models are missing | Run the training steps in the README (`python -m sensefusion.train`). |
| Nothing moves after pressing Play | Check Speed is set, or use Step. Play pauses itself after about 10 minutes unattended. |
| Inside the Estimate says nothing is estimated | All sensors are healthy. Break one on Live Monitor first. |
| Recovery & Trust is empty | Nothing has come back yet. Break a sensor, Step, restore it, then Step three times. |
| Things look mixed up after many experiments | Press **Reset session**. |
| Fonts look plain | The custom font loads from the internet. Offline, the page falls back to a system font. Everything still works. |
