# Try it

Python 3.12 or newer. The install pins MuJoCo 4.0.1, the version the recorded physics snapshot and the held-out tables were measured on; MuJoCo 4.1.0 adds option fields the snapshot test does not know, and no result here has been checked on it ([issue 101](https://github.com/GabrielEzerzer/heavy-machinery-autonomy/issues/101)).

```
pip install -e .
python -m hma.machine.demo
python -m hma.task "put the pallet of kerbstones down at the near marker"
```

The first command opens a viewer and moves the arm through its range, with the hydraulic cylinders and bucket linkage drawn on their pins, in about 44 s. The block is set down 6 m behind the machine, clear of the arm. The swing's loop also feeds back the swing's measured speed, so the swing stops on each waypoint and does not hunt around it. The second asks a GPT model for a task specification on the demo scene, checks it and asks you to confirm. It calls the [Codex CLI](https://github.com/openai/codex), which must be installed and signed in with your own ChatGPT account; this repo holds no API key.

To train and score the propping controller, install the training extra and give an output directory outside the repository:

```
pip install -e ".[train]"
python -m hma.train train --out ../runs/prop --smoke
python -m hma.train score --out ../runs/prop/score --smoke
```

`--smoke` runs for seconds; drop it for a full run. [Propping environment](propping.md#propping-environment) lists the options. The turning task takes `--task turn` on the same commands:

```
python -m hma.train train --out ../runs/turn --task turn --smoke
python -m hma.train score --out ../runs/turn/score --task turn --smoke
python -m hma.train play --task turn
```

To watch a trained checkpoint and the baseline side by side on one seed:

```
python -m hma.train play --checkpoint ../runs/prop/checkpoint
```

## The demo GIF

<img src="demo.gif" width="800" alt="Four copies of the same drawn excavator propping on its bucket, each run by a different controller, with a plot of commanded and measured tilt beside each: the baseline and the controller after 0.4M steps of training lift late and fail, the controller after 6.7M steps overshoots and fails, and the controller after calibration follows the command and passes">

Propping on one drawn machine (development seed 10,000,024), whose valves respond after an average delay of 451 ms against the standard machine's 50 ms, at 1.25 times real time. The baseline lifts the machine about 10 s late. After 0.4M steps of training the controller still lifts late and lands at 0.31 m/s. After 6.7M steps it overshoots to about 18 degrees and holds the tilt in band for 62% of the hold, short of the 80% a pass needs. After calibration, with a correction trained for 3.3M steps, it follows the command and passes. This machine was picked because it shows each step; over the 1024 development seeds the four pass 8.4%, 41.4%, 88.4% and 96.8%. The 0.4M-step controller comes from a separate, shorter run, because no early checkpoint of the 6.7M-step run was kept. It has the same settings except 12 worker processes against 15, so each rollout and minibatch is 20% smaller. The commands that made it are below.

Without `--checkpoint` both machines run the baseline. `--frames DIR` writes the episode offscreen into `DIR`, which must be new or empty, instead of opening the viewer: one PNG per decision, with a tile per controller. Each tile has a caption taken from that checkpoint's `config.json`, its result and its tilt plot. Give `--checkpoint` once per controller to show beside the baseline. `--speed`, only with `--frames`, sets the playback speed the frames state (1 by default); play them at that many times the control rate. With `--calibrated-base`, each checkpoint trained on the told base runs on the calibrated base. The GIF above was made with:

```
python -m hma.train train --out ../runs/prop-early --rung machines --time-to-go --end-term --hold 8 --spread 0.06 --seed 0 --procs 12 --machines 8 --steps 403200
python -m hma.train play --rung machines --seed 10000024 --checkpoint ../runs/prop-early/checkpoint --checkpoint ../runs/prop-6.7m/checkpoint --checkpoint ../runs/prop-told/checkpoint --calibrated-base --frames ../frames --speed 1.25
ffmpeg -framerate 12.5 -i ../frames/%05d.png -filter_complex "tpad=stop_mode=clone:stop_duration=3,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" docs/demo.gif
```

`prop-6.7m` and `prop-told` are the propping checkpoints without and after calibration in the [After calibration](results.md#after-calibration-seeds-20000500-to-20000999) table (model.zip SHA-256 starting `a9664c19bc3258f6` and `40b7d61a7060a494`). The first command trains the 0.4M-step controller; this run's model.zip SHA-256 starts `818cff4cdd9a66e7`. The checkpoints are not in the repository. To go from a typed instruction to the same viewer, add `--run` to the language step:

```
python -m hma.task "prop yourself up on the bucket and hold for five seconds" --run --checkpoint ../runs/prop/checkpoint
```

It runs approved props and turns only, within the ranges the controllers trained on; *Running a prop* and *Running a turn* under [Language step](language-step.md#language-step) list the fixed values and what is refused.

`pytest -q` runs the tests. The tests marked `train_extra` need the training extra; without it they are skipped with that as the reason. CI installs the CPU build of PyTorch and both extras, so it runs them; locally, install them with `pip install -e ".[train,dev]"`:

- `tests/test_train_env.py::test_an_untrained_residual_policy_sends_the_baseline_plus_its_scaled_action`
- `tests/test_train_scoring.py::test_the_scheduled_end_is_a_truncation_and_an_early_end_is_terminal`
- `tests/test_train_checkpoint.py::test_a_restored_checkpoint_continues_the_same_episodes`
- `tests/test_train_checkpoint.py::test_steps_is_the_total_across_a_resume`
- `tests/test_train_checkpoint.py::test_closing_survives_a_worker_that_died`
- `tests/test_train_checkpoint.py::test_a_resume_draws_fresh_noise_and_fresh_episodes`
