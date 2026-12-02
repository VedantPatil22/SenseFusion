# Product plan

## One line
SenseFusion keeps assessing a rotating machine when its sensors fail, and **says clearly what it
measured, what it inferred and what it cannot know**.

## Problem
Industrial monitoring systems lose sensors all the time: cables disconnect, microphones pick up noise,
packets drop. A typical system then either stops ("Sensor unavailable") or fills the gap silently with
zeros or averages and keeps reporting as if nothing happened. Both are bad for the person who has to
act on the alert.

## Target user
A **maintenance technician** responsible for a rotating machine (motor, fan, pump). Their question is
not "what is the accuracy of the model?" but:

> *Can I trust this alert right now, and what should I do next?*

Secondary stakeholders: the maintenance planner deciding which sensor to repair first, and the
reliability engineer who wants to know which faults the system cannot tell apart.

## Solution
| Need | What SenseFusion does |
|---|---|
| Know a sensor is broken | Health checks mark each sensor OK / Degraded / Missing with reasons |
| Keep working | Switches to a model trained for the sensors that are still healthy |
| See what is missing | Estimates the missing sensor's key measurements, labelled **Inferred**, with a range |
| Not be misled | Never feeds estimates into the fault decision; answers **Cannot determine** when evidence is weak |
| Know what to do | Every state has a next action, including which sensor to restore first |
| Trust it again after repair | Checks its estimates against the returned sensor before switching back |
| Know its limits | Blind Spot Map: which faults each sensor combination can and cannot separate |

## Features by milestone
| Milestone | Features | Target |
|---|---|---|
| **M1 core loop** | 4 conditions, 3 modalities, replay, Disconnect + Noise, health checks, 7 classifiers, cross-sensor estimator, conformal ranges, "Cannot determine", basic recovery, pages Home / Live Monitor / Proof & Limits, baselines | 4 Dec morning |
| **M2 full design** | Stuck + Packet loss, history estimator, per-class fault sets, range adaptation, unfamiliar-input check, pages Inside the Estimate / Recovery & Trust / Blind Spot Map, full evaluation | 4 Dec night |
| **M3 polish** | UX polish, held-out-severity test, deployment if licence allows, docs, demo video, handback | 5 Dec |
| Stretch | Bearing faults, extra failure types, report download | only after M3 |

Out of scope (guide §2): hardware, camera, deep learning, LLM features, login, database, machine control.

## Success measures (all measured on held-out test recordings, none promised in advance)
- Balanced accuracy and macro F1 for each sensor combination, **shown with the refusal rate**
- Confident-wrong rate (a one-class answer that is wrong); missed faults; false alarms
- Measured coverage of the 90% ranges and fault sets
- Sensor-failure detection rate and false-alarm rate per failure type
- Improvement over zero-fill and mean-fill baselines; reported honestly if a baseline wins
- Processing time per window

## How it maps to the judging criteria
| Criterion (weight) | Evidence |
|---|---|
| Technical implementation (25%) | Working pipeline end to end, tests, measured results |
| Innovation & originality (20%) | Evidence-based refusal, Blind Spot Map, recovery self-check |
| Problem solving & impact (20%) | Technician-first decisions with next actions; baselines |
| User experience (15%) | One screen answers status, trust and next action |
| Scalability & feasibility (10%) | Modular sensors, timing per window, honest limits |
| Presentation (10%) | Demo script: normal, failure, inference, refusal, recovery |

## Risks
| Risk | Mitigation |
|---|---|
| Time (deadline 6 Dec) | MVP-first order; cut list in guide §9 |
| Weak results for some sensor combinations | Show them; the Blind Spot Map turns this into a feature |
| Dataset licence not confirmed | Nothing data-derived is published until checked |
| Lab data only | Stated on every page; "addresses / reduces", never "solves" |
