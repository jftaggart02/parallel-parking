# parallel-parking: Reinforcement Learning Final Project

This repository contains an implementation of a configurable Gymnasium reinforcement learning environment containing a car and obstacles. The environment was designed to enable training of RL agents to autonomously park a car in various parking scenarios, including parallel parking and perpendicular parking. While parking is one use case, the environment can certainly be adapted to other driving tasks as well.

Main files/directories of interest:
- `parking_env.py`: A custom Gymnasium environment for training a car to park.
- `scenarios.py`: A module containing functions for generating scenarios including parallel parking, perpendicular parking, and a simple go to goal.
- `reward_functions.py`: A module containing reward functions tailored to different scenarios.
- `train.py`: A script for training, evaluating, and plotting training statistics.
- `training_logs`: A directory containing CSV logs with PPO diagnostic data.
- `models`: A directory containing trained models and VecNormalize statistics for each model.
- `final_project_demo.mp4`: A video demonstrating a trained perpendicular parking agent.

## Installation

First, clone the repo:
```
git clone https://github.com/jftaggart02/parallel-parking.git
cd parallel-parking
```

Next, create a virtual environment and install dependencies:
```
python3 -m venv venv
. ./venv/bin/activate
pip install -r requirements.txt
```

## Usage

Configure the parameters as desired in `train.py` and run the script! For example, to view a visualization of a trained perpendicular parking agent, ensure the following parameters are set in `train.py`:
```python
EVAL_EPISODES = 5
RENDER = True

SCENARIO_NAME = "perp_parking/phase_5"

TRAIN = False
EVALUATE = True
PLOT = False
```

## Project Report

### Problem Description

The goal of this project was to create a reinforcement learning environment where an agent could learn to park a car autonomously in various scenarios, including parallel parking and perpendicular parking. I wanted to be able to train an agent to do both, but I only had time to train the agent to perpendicular park.

### RL Formulation

- **Observation Space**: The observation space consists of:
    - position and orientation relative to the parking spot so the agent knows where the parking spot is
    - linear velocity so the agent knows how fast it is going and can learn to slow down when approaching the parking spot
    - steering angle
    - distances from equally-spaced LIDAR measurements so the agent knows if it is near any obstacles
- **Action Space**: The action space includes continuous values for acceleration and steering rate as they provide a realistic control mechanism for a car.
- **Reward Function**: I trained the agent using curriculum learning, so I modified the reward function depending on the phase of the curriculum. Regardless of learning phase, the reward function always included a large positive reward for successfully parking within specified tolerances and a large negative penalty for collisions. In later phases of the curriculum, I added penalties for parking crookedly and for high speed when reaching the goal.
- **Termination**: An episode terminates when the car successfully parks (position, orientation, and velocity are within tolerances), collides with an obstacle, or exceeds a maximum number of steps.


### Training with Curriculum Learning

At first, I tried to train the agent using a dense reward function. For example, in addition to rewarding/penalizing the agent at the end of the episode for reaching the goal or colliding with obstacles, I tried adding intermediate rewards at each timestep for getting closer to the parking spot. In this case, the car would learn to sit still close to the parking spot instead of driving into the parking spot. If it reached the parking spot, even though would receive a big reward for reaching the goal, the episode would end, so the agent wouldn't receive any more intermediate reward. The agent found that if it sat still close to the goal, it would earn more rewards in the long run than if it reached the goal.

I tried several other variations of reward shaping, but each time, the agent would get stuck in local minima, resulting in undesirable behavior.

I then decided to try keeping the rewards sparse (only rewarding at the end of an episode) and using curriculum learning to mitigate the problems that arise with sparse rewards. For example, it is difficult to learn to park within tight tolerances if the agent is not first able to learn to get close to the parking spot. Therefore, I trained the perpendicular parking agent in five phases:
- **Phase 1**: Reward for reaching goal: +100, penalty for collision: -100. Set position tolerance to 5 meters, and impose no constraints on orientation or velocity. Result: the agent learned to move towards the parking stall.
- **Phase 2**: Decrease position tolerance 2.5 meters. Result: The agent learned to get closer to the parking stall.
- **Phase 3**: Decrease position tolerance to 0.5 meters. Result: the agent learned to drive into the parking stall.
- **Phase 4**: Add a penalty for parking crookedly. Result: The agent learned to park less crooked by about 5 degrees.
- **Phase 5**: Add a penalty for speed when reaching the goal. Result: The agent learned to slow down before reaching the goal.

I saved the diagnostics and models for each of these phases under the `models/perp_parking` and `training_logs/perp_parking` directories. To view a plot, set the `SCENARIO_NAME` variable in `train.py` to the desired phase (e.g. `perp_parking/phase_5`) and set `PLOT = True`. To see a model running, set `RENDER = True` and `EVALUATE = True`.

By observing the diagnostic plots, I made the following observations:
- For Phases 1-3, the reward curve increased steadily and then plateaued. This indicates that the agent successfully and completely learned the skills required for each of these phases.
- During phases 4-5, the general trend was for the reward to increase steadily. However, the reward curve didn't fully plateau in either case, indicating that the agent could likely benefit from more training. Additionally, the reward curve had more variance compared to phases 1-3, indicating that learning was more difficult. 

### Hyperparameters Used for Training

For phases 1-3, I used these hyperparameters:
```python
TRAINING_HYPERPARAMS: dict[str, Any] = {
    "learning_rate": 0.0003,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.1,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
}
```

For phases 4-5, I decreased the learning rate, clip range, and entropy coefficient to make the model learn more slowly and steadily:
```python
TRAINING_HYPERPARAMS: dict[str, Any] = {
    "learning_rate": 0.0001, # Lower
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.1, # Lower
    "ent_coef": 0.01, # Lower
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
}
```

### Improvements

Some ideas for improvements and future work:
- Run phases 4 and 5 for more training timesteps to see if the agent can learn to park even better.
- Train a parallel parking agent using curriculum learning similar to the perpendicular parking agent.
- Generalize the agent so it can successfully park whether the stall is to the right or to the left of the car.
