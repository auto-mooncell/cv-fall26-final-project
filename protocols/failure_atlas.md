# Step 0: Intervention Failure Atlas

## Purpose

Determine whether current open models fail the real task: an intervention is inserted at time `t`, another object's downstream state should change, and unrelated content should remain. This is a go/no-go test, not a benchmark claim.

## Cases

Use 30–50 cases total:

- 15–25 simulator-grounded cases from PCVE-RigidBench and CausalCascade, retaining paired factual/counterfactual ground truth where available.
- 15–25 real image/video cases, with explicit intervention instructions and no invented pixel-level target. Include insertion of a primitive, insertion of a real reference object, a stroke used as a support/barrier, deletion, and force.
- Balance direct contact, support removal, blocking, rolling, and no-contact controls. Record camera motion and non-rigid cases separately.

Planned manifest (40 cases, to be materialized after network access):

| IDs | Source | Count | Coverage |
|---|---|---:|---|
| P01–P04 | PCVE-RigidBench | 4 | primitive insertion: block, ramp, sphere, barrier |
| P05–P08 | PCVE-RigidBench | 4 | removal, initial velocity, mass, friction/restitution |
| P09–P12 | CausalCascade | 4 | delete, move, scale, mass in domino/Galton/seesaw scenes |
| P13–P16 | PCVE/Causal paired controls | 4 | no-contact insertion, support, occlusion, moving-camera control |
| R01–R04 | real image/video | 4 | reference-object insertion: ball, box, cup, plank |
| R05–R08 | real image/video | 4 | stroke-as-support or barrier, with rolling/collision goal |
| R09–R12 | real image/video | 4 | deletion: obstacle, support, blocker, foreground object |
| R13–R16 | real image/video | 4 | applied force: push, pull, wind, hand impulse |
| R17–R20 | real image/video | 4 | no-contact and camera-motion controls |

The exact public asset IDs and checksums are filled in after the relevant
repositories/data are downloaded. Real cases must have a short intervention
brief and two candidate continuations for 2AFC; they are not treated as pixel
ground truth.

## Methods and input contract

Run Goal Force, RealWonder, and Wan2.2 with text or first-frame insertion when their released interfaces permit it. Run VOID on deletion. VideoPhysEdit is the primary comparator; if its method code is unavailable, record that fact and use its published result plus PCVE-RigidBench wrappers. A simulator+renderer oracle is mandatory on cases with recoverable geometry. Every method receives the same prefix, intervention specification, and allowed reference information; do not give a method hidden target frames.

## Measurements

For GT cases, record intervention occurrence, affected-object trajectory error, contact timing, PES, CF-Effect, CF-Preserve, and unaffected-region fidelity. For real cases, use blinded 2AFC (method A/B) with at least 10 raters where feasible, plus rule checks for object presence, contact, support, and gross motion. Record failures by category: no insertion, wrong geometry, no downstream consequence, wrong consequence, collateral change, or verifier failure.

## Go/no-go

Compute per-method case-level outcomes and bootstrap 95% intervals. If open baselines produce the intended downstream consequence in a clear majority of insertion cases, the proposed method has no broad motivation; re-scope to a measured hard subset. Proceed to paired-data generation only if “inserted but no/incorrect consequence” is the majority failure and the simulator oracle is materially stronger on the same cases. A toy-only success or a prompt-following improvement without downstream state change does not pass.

## Reproducibility

Each case has an ID, source asset, intervention JSON, method/version/commit, seed, input checksum, output path, metric JSON, and human-rater form. Store only JSON summaries in `runs/`; keep media and weights outside git.
