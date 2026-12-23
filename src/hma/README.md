# Follow one excavation

Use the [engineering diagrams](../../design/direction.md#trace-a-missed-trench) to trace a missed cut. The [world guide](../../docs/world.md) runs a scene and [trials](../../docs/trials.md) records the commands.

| Follow the signal | Entry point | Check |
| --- | --- | --- |
| Assignment to observation | [Scenario.specification](world/scenario.py) → [Trials.reset](world/trials.py) → [instruments](world/sensors.py) and [camera](world/camera.py) | [Delay and reset](../../tests/test_world_sensors.py) |
| Depth to remembered ground | [camera](world/camera.py) → [depth errors](world/depth.py) → [pose and mask](world/onboard.py) → [map](world/memory.py) → [survey](world/survey.py) | [Hidden, moved and sunken views](../../tests/test_world_survey.py) |
| Targets to motion | [Trials.step](world/trials.py) → [CPU](world/dig.py) or [CUDA](world/batch.py) | [Hydraulic work](../../tests/test_world_hydraulic.py) |
| Ground to bucket and back | [Terrain](world/terrain.py) → [cut](world/cutting.py) → [flight](world/flight.py) | [Ridge and release](../../tests/test_world_cutting.py) |
| States to verdict | [Trace](world/recording.py) → [event checks](world/verify.py) and [score](world/scoring.py) | [Missing and damaged evidence](../../tests/test_world_recording.py) |
| Commands to a fresh run | [read_inputs](world/trials.py) → [experiment](world/experiment.py) | [Replay the same site](../../docs/trials.md#run-the-same-site-twice) |

`world` runs V2. [Geometry](machine/kinematics.py), [ratings](machine/cylinders.py), [lift charts](machine/statics.py) and [assets](machine/assets/) are shared. [Study hydraulics](hydraulics/), [instruction checks](task/) and [training](train/) belong to V1. The [machine demo](machine/demo.py) and [timing command](machine/throughput.py) use those hydraulics.

[Planning and skills](../../design/direction.md#who-decides-what-happens-next) are proposed. The [interrupted pour](world/challenge.py) is a feedback test.
