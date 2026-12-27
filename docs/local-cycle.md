# Parked excavation experiment

One assignment gives a parked machine a patch, a relative target below its initial observed ground, work limits and a receiving circle inside the assigned spoil area. The planner owns the stance, replacement, intervention and job decision. No job completion claim is issued. This experiment uses the unchanged trial simulator. Results at 100 mm and 256 Hz are development evidence only.

## Controller

A 14 s empty sweep provides quiet pressure references facing the receiver and the patch. No work during setup counts. From assignment, one policy chooses every target change at 32 Hz for up to 30 s. The four bounded increments have scales of 0.025, 0.020, 0.035 and 0.045 radians for swing, boom, stick and curl. Existing position tracking drives the machine. Tracks remain parked. Mechanical limits, nominal clearance, ground guards and simulator checks stay outside the learner. A planner stop archives an interrupted attempt. A guard or the finite task horizon ends the episode without bootstrapping.

The actor and critic receive the same 1,887 floats. The first 23 describe elapsed fraction, lip and pitch, entry and receiver offsets, assignment and evidence flags. The next 32 rows contain scaled instruments, previous targets, source and delivery times relative to the newest delivery, freshness and goal membership. Two 6 by 6 grids sample the patch and receiver in the settled frame. Each column gives last height, uncertainty, age, known, fresh, disturbed, original target or destination reference, reference uncertainty and reference availability. Zero padding requires the corresponding validity flag. A disturbed height is historical. The initial reference is frozen across retries. The shallow task limits requested depth to 130 mm. The normal task uses the whole requested relative depth.

## Onboard evidence

The clearance guard can fill a missing reference in the half-metre border during the first clear approach. Only an aged, previously confirmed border cell qualifies. It needs two distinct fresh post-assignment readings within one second, each aligned against at least 200 fresh ring cells. Its uncertainty and disagreement must stay within the outside tolerance. A held image adds no evidence. Loss of cell visibility through withdrawal or unknown state disqualifies it. Contact or a bucket point below 0.4 m ends acquisition for the assignment. The higher surface sets the protective floor, so the prior can only tighten it. This leaves the requested profile, existing floors and reward measurements unchanged.

A single assignment can include loosening, withdrawal and more bites before delivery. Credit is limited to one load. Estimate net excavation against the original profile with the existing extraction measurement. The smaller 1.4 m by 0.85 m diagnostic region never reaches the reward. Measure signed gain inside the 1.35 m radius receiver relative to a fresh pre-dump view. Exclude positive changes more than 0.85 m from the lip at the last tipping sample. Withdraw credit on further disturbance. Each comparison requires at least 90% paired coverage inside and in the half-metre border, at least 200 ring samples and alignment within 30 mm with 90th percentile residual below 40 mm. Deduct twice the change uncertainty from positive signals, capped by each contribution. These are allowances without calibrated coverage.

After observed contact, require a quiet supported load at clearance, uninterrupted clear motion, a compatible retained load at the receiving side, tipping inside the circle and a supported pressure drop on return to a quiet empty-compatible reading. Clearance here means at least 0.4 m above the local datum. Tip pitch below 120 degrees signals possible discharge. Require its onset within three seconds of the last receiving load observation. This method can abstain on a real delivery, especially away from the calibrated poses. It cannot identify individual grains or rule out every simultaneous change. Unobserved changes earn zero. Evaluate the actual transfer separately.

The outcome is the smaller supported volume divided by the original requested volume. Confirmed limit violations cost 1 and confirmed load loss costs 0.25, with limits taking precedence. A potential of 0.02 divided by one plus entry distance in metres, plus 0.03 for a supported retained load, is paid as a difference from zero and removed at termination. With discount 1, cycling produces no extra return. No elapsed-time term or fixed mass target applies. A CPU PPO policy starts from scratch with separate two-layer, 128-unit networks. Each update uses one whole assignment with no padding. The run receipt freezes hyperparameters, code, package versions, control hashes, seeds, cases and checkpoint boundaries.

## Reproduce the controls

The `utf8-lf-v2` controller digest covers package-relative paths and Python text in the local cycle and extraction packages. It normalizes line endings for equivalent checkouts. Each attempt also records a raw byte digest for diagnosis. Earlier receipt formats cannot enter a fresh series.

Install the development and training extras. Each invocation needs a fresh output location outside the checkout. The first command requires an OpenGL context. The other commands use recorded data.

```sh
python -m hma.local_cycle.controls ../controls/0-demonstrator --case 0 --name demonstrator --seconds 330
python -m hma.local_cycle.evaluate ../controls/0-demonstrator
python -m hma.local_cycle.replay ../controls/0-demonstrator --mode full --seconds 180
python -m hma.local_cycle.replay ../controls/0-demonstrator --mode no_before --seconds 180
python -m hma.local_cycle.replay ../controls/0-demonstrator --mode occluded --seconds 180
```

Repeat for case 1 with the directory prefix `1-`. For case 0 also record and evaluate `noop`, `empty`, `early_spill`, `wrong_pile`, `overcut` and `lift` using matching directory names. Run `python -m hma.local_cycle.gate ../controls` to check the receipts. An incomplete or failed control blocks the pilot. Each recording must also follow the script it is named after. Receipts stay valid across commits until the controller, simulator source, package versions or compiled machine model changes. Review the archived commands, delivered packets, load and view evidence, terminal observation, independent replay and timing for every attempt. Keep stopped runs and use a new directory for corrections. A pilot stopped by a simulator fault keeps the failed attempt on record without learning from it. Pass its last checkpoint to `--resume` to continue with the next assignment. The comparison follows a resumed run back to its first checkpoint, so keep the folders it was resumed from where they are relative to it.

The camera draws depth only, since the driver never reads the colour image. Physics runs on the CPU by default. To run it on an NVIDIA card while the learner stays on the CPU, install the extras together and pass `--physics-device cuda:0` to controls, evaluate, gate, pilot train and pilot compare.

```sh
python -m pip install -e ".[dev,train,gpu]"
python -m hma.local_cycle.pilot train ../controls ../run --physics-device cuda:0 --blocks 4 --seconds 1800
```

Each device needs its own complete control series. Evaluation checks the recorded device against the request and receipt while replaying stored states offline. Packet replay uses only saved inputs. Restore and comparison require the same physics device, controller, simulator and package versions as the original run.

The independent evaluator tracks in-patch pickup, held mass above the source and receiver, release over the receiver, flight slots disappearing there and signed compaction-corrected ground change. Its linked quantity is bounded by all of those measurements. Between-sample events, mixed pickup and ambiguous flight limit attribution. A successful demonstration establishes neither learning nor job completion. Keep site 42 out of updates. Use the fixed paired development comparisons without selecting on them. Follow [physical verification](verification.md) before qualification or integration.
