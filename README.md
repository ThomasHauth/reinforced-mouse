# Reinforced Mouse

A neural network that steers a Micromouse through a labyrinth it has never seen, using nothing but three
touch sensors on its nose: left, centre and right.

- **Simulation:** Isaac Lab 3.0 with the Newton physics engine, thousands of labyrinths in parallel on the GPU
- **Training:** reinforcement learning (PPO) with Ray RLlib
- **Labyrinths:** random, 6×6 cells, about 15 corners between start and target, up to three dead ends

<a href="[https://github.com/user-attachments/assets/43e9653a-d9c4-4461-a86f-6004c79cbc8e](https://github.com/user-attachments/assets/46dbd893-51ff-4487-9420-529272a99bf0)">
  <img src="https://github.com/user-attachments/assets/46dbd893-51ff-4487-9420-529272a99bf0" width="100%" alt="75 mice drive through the same labyrinth at the same time. The red one reaches the target first.">
</a>

*Running the results of all training iterations in the same Labyrinth, red mouse wins*

![Dozens of small labyrinths in a grid that reaches to the horizon, each with one blue mouse](docs/training.png)

*Training in Isaac Lab: 4096 mice learn at the same time, each in its own labyrinth.*

## Results

Tested on 1024 labyrinths that were not used in training, with 60 seconds per attempt:

| | Reaches the target | Median time | 90% of successes within |
| --- | --- | --- | --- |
| Neural network | 98% | 20 s | 26 s |
| Hand-written wall follower | 78% | 28 s | 40 s |

These are averages over six tests of the network and four of the wall follower. The physics on the GPU is not
exactly repeatable, so the success rate changes by about one percentage point from test to test.

### Training

The final training ran for 1500 iterations with 4096 mice and took 35 minutes on an RTX 4060 Laptop GPU. Success and
attempt length are averages over the ten iterations up to each row:

| Iteration | Simulated steps | Training time | Success in training | Average attempt |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 13 million | 2 min | 13% | 55 s |
| 200 | 26 million | 5 min | 42% | 48 s |
| 300 | 39 million | 7 min | 86% | 32 s |
| 400 | 52 million | 9 min | 90% | 29 s |
| 600 | 79 million | 14 min | 91% | 27 s |
| 800 | 105 million | 19 min | 97% | 23 s |
| 1000 | 131 million | 23 min | 87% | 28 s |
| **1150** | **151 million** | **27 min** | **97%** | **22 s** |
| 1300 | 170 million | 31 min | 87% | 29 s |
| 1500 | 197 million | 35 min | 71% | 35 s |

The tested network is the one from iteration 1150. Training is not stable: after the first 400 iterations, the
success rate still swung between 64% and 99%, and the last network reached only 76% in the test. That is why
`mouse-train` keeps the best network as well as the latest one.

The numbers are not directly comparable with the test above. In training, the wheel speeds include random variation
for exploration, and half of the attempts start at a random place in the labyrinth.

### Limits

So far the mouse has only driven in simulation. The sensors, motors and floor are ideal there, so expect a real
mouse to need more training with noise and variation.

## Usage

You need Linux, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/). The Isaac Sim app is not needed.

```bash
uv sync                                          # install everything (about 8 GB)
uv run mouse-train --num-envs 4096               # train, writes to runs/default
uv run mouse-evaluate --gif runs/mouse.gif       # test on 1024 new labyrinths and draw six attempts
uv run mouse-evaluate --baseline                 # the same test for a hand-written wall follower
uv run pytest                                    # tests
```

The trained network is not part of the repository, so train one before you run `mouse-evaluate`.

`mouse-train` writes one line per iteration to `progress.csv`. Every 50 iterations it saves the network to
`checkpoint`, and also to `best` if its success rate in training is the highest so far. `mouse-evaluate` tests
`best`. To train further, use `--resume runs/default/checkpoint` with a new `--run` folder. Both commands accept
`--turns`, `--dead-ends` and `--grid` for other labyrinths, and `--help` lists all options.

## How it works

**What the mouse knows.** 20 times per second, the network gets five numbers: the three touch sensors (0 or 1)
and the two wheel speeds it chose last. It has no camera, distance sensors, position or map. It answers with two
new wheel speeds. Because a touch sensor says nothing about a wall until the mouse hits it, the network has a
memory (a GRU) to keep track of what it bumped into.

**What it is rewarded for.** +1 for each cell it gets closer to the target, +5 for reaching it, and a small
penalty for every step, so faster is better. An attempt ends after 60 seconds.

**Extra help during training.** PPO also trains a second network, the critic, which estimates how well an attempt
is going. The critic sees the labyrinth and the mouse's true position. It is only used in training, so the
finished mouse depends on touch alone.

**The two networks.** The actor makes the decisions and is all that the finished mouse needs. The number in each box
is the size of the layer, and ELU is its activation function.

```mermaid
flowchart TB
    subgraph actor["Actor: drives the mouse"]
        direction LR
        touch["<b>5 inputs</b><br>3 touch sensors<br>2 wheel speeds<br>chosen last"] --> encoder["Linear, 64<br>ELU"]
        encoder --> memory["<b>GRU, 128</b><br>memory"]
        memory -- "kept for the next step" --> memory
        memory --> head["Linear, 64<br>ELU"]
        head --> wheels["<b>2 outputs</b><br>left and right<br>wheel speed"]
    end
    subgraph critic["Critic: only used in training"]
        direction LR
        state["<b>24 inputs</b><br>5 as for the actor<br>19 from the<br>simulation"] --> hidden1["Linear, 256<br>ELU"]
        hidden1 --> hidden2["Linear, 128<br>ELU"]
        hidden2 --> value["<b>1 output</b><br>how well the<br>attempt is going"]
    end
    actor ~~~ critic
    style critic stroke-dasharray: 6 4
```

**New labyrinths.** Every episode uses a random labyrinth from a pool of 4096. The evaluation uses labyrinths
generated separately from those.

## Code

| File in `src/reinforced_mouse` | Content |
| --- | --- |
| `maze.py` | labyrinth generator |
| `assets.py` | the mouse and the walls as USD models |
| `env.py` | Isaac Lab environment: physics, sensors, reward |
| `module.py` | the neural network |
| `rllib_bridge.py` | connects Isaac Lab to RLlib, which has no built-in support for it |
| `train.py`, `evaluate.py` | the two commands |
| `rollout.py`, `render.py` | test runs, the wall follower, and the animated GIF |
