# Held-out results

### After calibration: seeds 20,000,500 to 20,000,999

Four controllers were chosen on the 1024 development seeds from 10,000,000 of `machines` and then scored once each on the 500 held-out seeds from 20,000,500, the first seeds no earlier score had used: propping and turning after calibration, and the best propping and turning controllers without it. Every seed draws its own task and its own machine. The baseline is the scripted tracker with no stability aid, on the same seeds. A pass is the task's whole pass rule, unchanged, which includes setting the front down slower than 0.3 m/s. The calibration routine and its time come before the task and are not counted in it (see *Training option: calibrated base* under Propping environment).

| Task | Controller | Baseline pass | Controller pass | 95% interval | Passes gained and lost against the baseline | On the development seeds |
|---|---|---|---|---|---|---|
| Prop | calibrated base with a trained correction | 6.0% (30) | 97.0% (485) | 95.1 to 98.2% | 456 gained, 1 lost | 96.8% (991 of 1024) |
| Turn | calibrated base alone | 3.0% (15) | 96.2% (481) | 94.1 to 97.6% | 466 gained, 0 lost | 96.5% (988 of 1024) |
| Prop | trained, without calibration | 6.0% (30) | 87.2% (436) | 84.0 to 89.8% | 410 gained, 4 lost | 88.4% (905 of 1024) |
| Turn | trained, without calibration | 3.0% (15) | 73.0% (365) | 68.9 to 76.7% | 352 gained, 2 lost | 74.0% (758 of 1024) |

Counts are of 500. The interval is the Wilson 95% interval over the draw of seeds; it does not cover the spread between training runs.

<img src="held-out-results-after-calibration.svg" width="800" alt="Pass rate over 500 held-out runs from seed 20,000,500, baseline and controller, for each row of the table above">

The chart shows the four rows of the table in the same order, each as the baseline's and the controller's pass rate with the Wilson 95% interval. Each task appears twice on the same rung, so each row is named with `--label` (see the first set's chart below). It was written from the four held-out tables with:

```
python -m hma.train chart held-prop-calibrated/held_out_from_500_machines.csv held-turn-calibrated/held_out_from_500_turn_machines.csv held-prop-uncalibrated/held_out_from_500_machines.csv held-turn-uncalibrated/held_out_from_500_turn_machines.csv --label "Prop, after calibration" --label "Turn, after calibration" --label "Prop, without calibration" --label "Turn, without calibration" --out docs/held-out-results-after-calibration.svg
```

- After calibration, propping fails 15 seeds: 11 land at 0.3 m/s or faster (one of them also misses the hold share), 3 more miss the hold share, with 0.69 to 0.78 of the hold in band against the 0.80 required, and 1 leaves the bucket on the ground. Turning fails 19: 10 fast landings, 7 hold shares and 3 with the upper structure more than 2° off the tracks (one episode fails two). The median landing is 0.098 m/s for propping and 0.13 m/s for turning.
- Without calibration, propping fails 64: 31 miss the hold share, 27 land fast and 9 leave the bucket down (some fail more than one). Turning fails 135, most often on the landing (63), the upper structure off the tracks (40), the bucket sliding during the turn (23, three of them ended early) and the heading against the drive wheels (21).
- The four held-out rates fall within 1.2 points of the development rates.

The controllers scored:

| Controller | Trained on | Rung and training seed | Control steps | `model.zip` SHA-256, first 16 digits |
|---|---|---|---|---|
| Prop after calibration | 2460c75 with `--told-base --time-to-go --end-term --n-steps 300 --batch 9000`, γ 0.97, scored with `--calibrated-base` | `machines`, 1 | 3,348,000 | `40b7d61a7060a494` |
| Turn after calibration | no checkpoint: `score --task turn --calibrated-base` scores the told turning base on the estimates with a zero correction | | | |
| Prop without calibration | time to go and the end term | `machines`, 0 | 6,696,000 | `a9664c19bc3258f6` |
| Turn without calibration | 3fdeed8 with held heading, track corrections inside the turn only, the centred base, the fused heading estimate, time to go, the end term and gentle lowering, γ 0.97; trained to 3,000,000 steps and resumed to 6,000,000 at learning rate 2e-4 | `machines`, 0 | 6,000,000 | `61b17a4d606ca304` |

All three checkpoints ran in `residual` mode with correction scale 0.3 and filter constant 0.28. All four were scored on 8844c63, with MuJoCo 4.0.1, with `python -m hma.train score --rung machines --held-out 500 --held-out-from 500 --procs 16 --machines 8`. The propping checkpoint after calibration was trained beside the told base, which is told the drawn machine's true parameters, and here runs beside the calibrated base, which reads only what the routine sensed. The checkpoints are not in the repository.

How they were chosen, on the 1024 development seeds:

- Prop after calibration: two checkpoints trained on the told base, training seeds 0 and 1, passed 986 and 991 on the calibrated base; seed 1 was taken. The calibrated propping base alone passed 924.
- Turn after calibration: the calibrated turning base alone passed 988. Two checkpoints trained on the told turning base on 2460c75 (training seeds 0 and 1) passed 812 and 745 on it, against 994 for that told base alone, so no correction was added.
- Prop without calibration: the most passes of the propping variants trained without a told or calibrated base, 905.
- Turn without calibration: of the turning variants, the most passes, 758 against 743 for the same setup with training seed 2; five training seeds of the same setup at 3,000,000 steps passed 65.0% on average.

Limits of these figures:

- One training run per checkpoint, and the propping checkpoint after calibration is the better of two seeds on development seeds.
- Held-out seeds draw from the same ranges as training seeds. The calibration has only been run on simulated machines from those ranges, on a level steel pad, and says nothing about a real excavator.
- The calibrated turning base relies on the track dead band estimate; with larger errors in that estimate the final heading failed far more often on development seeds.

### First set: seeds 20,000,000 to 20,000,499

One controller per condition was chosen on 256 development seeds and then scored on the first 500 held-out seeds, which no controller was trained, chosen or tuned on. Every held-out seed draws its own task. On the `machines` and `ground` rungs it also draws its own machine, and on `ground` its own rough ground. The baseline is the scripted tracker with no stability aid, on the same seeds. A pass is the task's whole pass rule, which includes setting the front down slower than 0.3 m/s.

This is the second score on these seeds. The first was made before the boom-raise return curve (see [Hydraulics model](hydraulics.md#hydraulics-model)) was added, and its failures, most of them hard landings, were one reason that valve opening was looked into; the curve itself comes from a published valve figure. The table below is the same three controllers, not trained again, scored on the simulation with the curve. On the earlier valve model they passed 54.8%, 37.2%, 80.2%, 23.2% and 43.4% in the table's order, and the baseline 7.2%, 7.2%, 65.6%, 3.6% and 72.4%. So the gain between the two scores is the simulation's, not the controllers', and these seeds are no longer unseen by the people working on the simulation. Seeds 20,000,000 to 20,000,499 have been scored twice and informed a change to the valve model, so they are used up. The set above was scored from `--held-out-from 500`, the first unused seed; the next set is scored from `--held-out-from 1000`, and each later set from the first seed no earlier score has used. The development-seed scores of the propping and turning environments elsewhere in these docs, other than those of the told and calibrated bases and the controllers trained or scored beside them, and the five checked demo machines were measured on the earlier valve model and have not been measured again ([issue 102](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/102)).

| Task | Rung | Baseline pass | Trained pass | 95% interval, trained | Passes gained and lost against the baseline | Trained failures that landed at 0.3 m/s or more |
|---|---|---|---|---|---|---|
| Prop | `machines` | 8.0% (40) | 82.0% (410) | 78.4 to 85.1% | 373 gained, 3 lost | 37 of 90 |
| Prop | `ground` | 9.2% (46) | 69.8% (349) | 65.6 to 73.7% | 313 gained, 10 lost | 63 of 151 |
| Prop | `nominal` | 58.6% (293) | 95.8% (479) | 93.7 to 97.2% | 196 gained, 10 lost | 10 of 21 |
| Turn | `machines` | 3.0% (15) | 38.0% (190) | 33.9 to 42.3% | 183 gained, 8 lost | 129 of 310 |
| Turn | `nominal` | 71.4% (357) | 48.0% (240) | 43.7 to 52.4% | 62 gained, 179 lost | 11 of 260 |

Counts are of 500. The interval is the Wilson 95% interval over the draw of seeds; it does not cover the spread between training runs, and each controller is one training run.

<img src="held-out-results.svg" width="800" alt="Pass rate over the first 500 held-out runs, baseline and trained controller, for each row of the table above">

This chart shows the first set, seeds 20,000,000 to 20,000,499, in the same five rows of 500 held-out seeds each: a seed draws the task and, except on the standard machine, the machine. It shows the baseline's and the trained controller's pass rate as a pair of bars, with the Wilson 95% interval on each bar, the baseline's included. It is the closing screen of the demo, a file the presenter opens full screen (it is drawn at 1920 by 1080; with the line naming a seed range and five rows it is 24 units taller). `python -m hma.train chart` writes it from held-out tables, one row per table in the order given, with the standard library only:

```
python -m hma.train chart held_out_machines.csv held_out_ground.csv held_out_nominal.csv held_out_turn_machines.csv held_out_turn_nominal.csv --out docs/held-out-results.svg
```

It reads the task and the rung from each table: a table with heading columns is a turning table, and the rung is the table's `rung` column. `--label TEXT`, given once per table in table order, replaces each row's label; a number of labels other than the number of tables is refused before anything is written. A table may hold the calibrated base alone (`score --calibrated-base` without a checkpoint) in place of a trained controller; its bar is labelled Calibrated base. It refuses a table that holds a development seed, so a development score is never drawn as a held-out result, a table without both the baseline and one trained controller or the calibrated base, a table whose two controllers' rows are not over the same seeds, a table whose seeds are not one consecutive run, and tables over different numbers of seeds or different seeds. When the tables do not start at the first held-out seed, a line under the caption names the seeds they cover. It prints each row's counts, rates and intervals.

- On drawn machines the trained controllers pass far more often than the baseline, for both tasks and on rough ground. The baseline was tuned on the nominal machine and passes 3.0 to 9.2% of drawn ones.
- On the nominal machine the trained propping controller passes more often than the baseline, and the trained turning controller less often: there the scripted turn is the better controller, 357 passes against 240.
- For propping, a hard landing is no longer the main trained failure; more failures now miss the hold share than land hard: on drawn machines 44 of the 90 failures miss the hold share (the only failed condition in 34), 37 land at 0.3 m/s or more (the only one in 29) and 19 leave the bucket down; on rough ground 78, 63 and 26 of 151. For turning on drawn machines a hard landing is still the most common, 129 of 310, then track travel outside the turn (116), heading (76), and the swing left off centre and the heading against the drive wheels (66 each). On the nominal machine the turning controller fails on track travel (92 of 260), sliding (78), heading (73) and the bucket left down (72), and almost never on the landing (11).
- The trained controllers hold the tilt far better than the baseline (mean hold share in band 0.90 to 1.00 against 0.12 to 0.73) and still set the front down harder: the median landing is 0.127 to 0.190 m/s against the baseline's 0.039 to 0.109 m/s. On the earlier valve model the trained medians were 0.177 to 0.313 m/s. What was tried against it before the valve change is in [issue 80](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/80).

The controllers scored:

| Controller | Trained on | Rung and training seed | Control steps | `model.zip` SHA-256, first 16 digits |
|---|---|---|---|---|
| Prop, level ground (`machines` and `nominal` rows) | tag `experiment-landing-rate-low`: 652ec01 with the reward's tracking term scaled down by the gap between the front's pitch rate and the reference's during the ramp down, weight 0.3 | `machines`, 0 | 3,340,080 | `3ba8cc6262b65803` |
| Prop, rough ground (`ground` row) | b42e39f | `ground`, 0 | 2,036,520 | `9cb86a943f66afea` |
| Turn | 652ec01 | `machines`, 1 | 2,969,640 | `8a6969fc408af017` |

All three ran in `residual` mode with correction scale 0.3 and filter constant 0.28, trained with `--hold 8 --spread 0.06` in 15 worker processes of eight machines, and were scored on cfe4595, with MuJoCo 4.0.1, with `python -m hma.train score --held-out 500 --procs 30`, scene size 8. All three were trained on the earlier valve model. The checkpoints are not in the repository.

How they were chosen, by passes of 256 development seeds:

- Prop on level ground: the weight 0.3 checkpoint passed 144 on `machines`, one trained with weight 0.75 (tag `experiment-landing-rate-high`) 135, the rough-ground checkpoint 99, and the baseline 18 ([issue 88](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/88)).
- Prop on rough ground: the rough-ground checkpoint passed 108 on `ground`, the two level-ground checkpoints 50 and 59, and the baseline 14.
- Turn: of four checkpoints trained on `machines`, two on 652ec01 with training seeds 0 and 1 and two with the rate charge and the same seeds, the one with the most passes on `machines` was taken: 48 (652ec01, seed 1) against 39, 39 and 46, and the baseline's 9 ([issue 86](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/86)).

Limits of these figures:

- One training run per controller. Two training seeds of the same propping setup differed by 5 passes of 64 on development seeds, and two of the turning setup by 8 of 64, so another training run would move these rates by more than the interval shows.
- The level-ground propping controller was trained with a reward that is not on the default branch, so training from the default branch does not reproduce it.
- Held-out seeds draw from the same ranges as training seeds. The figures say nothing about a machine, a task or ground outside those ranges, and nothing about a real excavator.
- The level-ground and rough-ground propping controllers are separate networks, and each does worse on the other's rung on development seeds. One controller for both has not been trained.
