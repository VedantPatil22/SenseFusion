# Design

## Principles
1. **Answer the technician's question first.** The top of the main screen always says: condition (or
   *Cannot determine*), how strong the evidence is, and the next action.
2. **Provenance is never ambiguous.** Every number carries one of three labels, and each label has its own
   look, so it does not depend on colour alone.
3. **Show the gap, never fake it.** A missing signal is drawn as a gap. The system never draws a
   synthetic waveform.
4. **Honest by default.** Weak results, refusals and limits are on screen, not hidden in a footnote.
5. **Every control is real.** Each button changes the actual pipeline; nothing is scripted.

## Visual language
| Label | Meaning | Line / text style | Icon | Colour (secondary cue) |
|---|---|---|---|---|
| **Observed** | Measured by a healthy sensor | Solid line, normal text | ● | Blue |
| **Inferred** | Estimated from other sensors or recent history | Dashed line with shaded range band, italic text, "≈" prefix | ◐ | Amber |
| **Unknown** | No usable estimate | Grey gap, "—" | ○ | Grey |

| Sensor status | Icon | Meaning |
|---|---|---|
| OK | ✓ | Passed all health checks; used as evidence |
| Degraded | ⚠ | Failed a check (noise, clipping, stuck, gaps); **excluded** from the decision |
| Missing | ✕ | No data; excluded |

Decision banner states:
| State | Example wording |
|---|---|
| Likely, all sensors OK | "Likely **imbalance**. Evidence: strong (3 of 3 sensors). Next: follow normal inspection." |
| Likely, a sensor not OK | "Likely **imbalance**. Verify manually. Microphone degraded. Next: inspect and repair the microphone." |
| Cannot determine (candidates) | "**Cannot determine**: imbalance or vertical misalignment. Next: restore vibration sensor; it separates these most often." |
| Cannot determine (no sensors or unfamiliar) | "**Cannot determine**: no usable sensors. Next: restore sensors; inspect manually." |

Wording rules (guide §8): say "addresses", "reduces", "makes visible". Never "solves", "guarantees", "safe".
Ranges are "estimated range", fault sets are "candidates", quality scores are "quality score, not a probability".

## Pages
| # | Page | Purpose | Key elements |
|---|---|---|---|
| 1 | Home | Understand the project in 30 seconds | Pitch, problem, user, how to try it in 4 steps, flow diagram, impact, tech stack, prototype notice, *Start demo* |
| 2 | Live Monitor | The main working screen | Decision banner; three sensor cards (status, quality, signal, label); controls (recording, play/pause/reset, speed, per-sensor Disconnect / Noise / Stuck / Packet loss / Restore); candidates, active model, suggested sensor, event log, timing; hidden *Evaluation view* marked "Not used by the system" |
| 3 | Inside the Estimate | Show inferred values cannot be mistaken for measurements | Inferred features with ranges, estimator, history age, sources, estimate label, trend chart |
| 4 | Recovery & Trust | Show the self-check after repair | Progress 1/3 to 3/3, estimate vs actual, inside or outside range, trust and range width before and after |
| 5 | Blind Spot Map | Show what each sensor set can and cannot tell apart | Heatmap 4 conditions × 7 combinations, metric selector, counts, takeaway |
| 6 | Proof & Limits | Evidence | Baselines, metrics, confusion matrices, coverage, detection, timing, split, architecture, limitations, disclosure |

Every page: sidebar navigation, a "Recorded data replay" badge, a "Not a safety system" notice, and shared
session state.

## Live Monitor layout (after the first-time-user pass)
Top to bottom: replay controls; *How to read this screen* (open on the first visit, with the
glossary); **Simulator (you)** in its own bordered panel with Mystery failure and Restore all; a
**guide strip** saying what just happened with a link to the right page; **Machine assessment**
(the decision tag); **Sensor health** (three panels, no controls inside); **Estimated readings**
for untrusted sensors in a full-width table (estimate, likely low and high right-aligned with equal
decimals per row, what it is based on); *How it decided*; the event log; the Evaluation view
(hidden truth, mystery reveal) last.

Home (after review, 4 Dec): one *Start the demo* button in the hero; the 12-second animation right
below it; four numbered *Try it* steps; problem, user and answer in three short columns; a table
mapping every capability and expected output in the problem statement to where it is shown.

## Clarity rules (after user review, 4 Dec)
- **Machine condition and sensor health are two different questions** and are always titled
  separately: *Machine assessment* (the tag) and *Sensor health* (the panels). Text never says
  "everything is healthy" when it means the sensors.
- The tag carries a one-sentence plain explanation of the verdict and a **condition-specific next
  action** (normal: no action; imbalance: check rotor balance; misalignment: check shaft alignment
  and coupling). These are general pointers, not safety instructions.
- Numbers get words: quality score is shown as "typical / less typical / unusual" with the value;
  "model score", not "model output".
- Every page opens with one line saying what it shows; Home has a "Where to go" map of all pages
  and the four machine conditions in plain words.

## Motion
Our own code, following the published Material Design motion principles: motion only where
something changed, short and eased (`cubic-bezier(0.2, 0, 0, 1)`, 250 ms small, 500 ms the tag).

| Moment | Motion | Driven by |
|---|---|---|
| A sensor's status changes | That panel pulses once (red bad, amber recovering, green OK); status text rises in | `ReplaySession.changed` |
| The verdict changes | The tag's colour bar sweeps in; outcome and explanation rise in | `ReplaySession.verdict_changed` |
| A returned sensor is checked | Three segments fill 1/3 → 3/3; the newest one animates | status "Recovering n/3" |
| Live replay running | A small blinking dot next to the position | `session.playing` |
| Home | 12-second pipeline story: healthy → sound fails (line breaks, estimate path lights, tag asks to verify) → sound returns | `pipeline_animation.py` (SVG + CSS) |

Nothing animates when nothing changed. With the operating system's "reduce motion" setting, all
animation is switched off and the Home diagram shows its healthy state as a still image.

## Empty, loading and error states
- No failure active on page 3: "All sensors healthy. Break one on Live Monitor."
- Models not trained yet: a clear message with the command to run, not a traceback.
- Results file missing or stale: a warning with the commit and hash mismatch (see SECURITY_REVIEW S13).

## Accessibility and layout
Status always uses text and icon, not colour alone. Charts are large, with readable fonts. Tooltips are
short. The layout is checked at laptop width and narrow width (about 400 px).
