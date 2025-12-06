# parallel-parking: Reinforcement Learning Final Project

This repository contains an implementation of a configurable environment containing a car and obstacles. The environment was designed with the intent of training an agent to park on its own.

Main files/directories of interest:
- `parking_env.py`: A custom Gymnasium environment for training a car to park.
- `scenarios.py`: Contains pre-built scenarios including parallel parking, perpendicular parking, and a simple go to goal.
- `reward_functions.py`: Contains reward functions tailored to different scenarios.
- `train.py`: A script for training, evaluating, and plotting training statistics.
- `training_logs`: Contains CSV logs with PPO diagnostic data.
- `models`: Contains trained models and VecNormalize statistics for each model.

## Installation

First, clone the repo:
```
git clone https://gitlab.com/jftaggart02/parallel-parking.git
cd parallel-parking
```

Next, create a virtual environment and install dependencies:
```
python3 -m venv venv
. ./venv/bin/activate
pip install -r requirements.txt
```

## Usage

Configure the parameters as desired in `train.py` and run the script! Also, feel free to add your own custom reward functions and scenarios!

To view a visualization of the trained perpendicular parking agent as well as a diagnostic plot of the training run, ensure the following parameters are set in `train.py`:
```python
EVAL_EPISODES = 5
RENDER = True

SCENARIO_NAME = "perp_parking/phase_5/"

TRAIN = False
EVALUATE = True
PLOT = True
```

And then run `train.py`.

## Project Report

### Problem Description

The goal of this project was to create a reinforcement learning environment where an agent could learn to park a car autonomously. The environment needed to be configurable to allow for different parking scenarios, such as parallel and perpendicular parking, and needed to include obstacles to simulate real-world conditions.

### RL Formulation

- **Observation Space**: The observation space consists of the car's position, orientation, linear velocity, steering angle, and LIDAR sensor readings. I thought adding LIDAR readings would be helpful for the agent to know if it is near any obstacles.
- **Action Space**: The action space includes continuous values for acceleration and steering rate. I chose acceleration and steering rate as they provide a realistic control mechanism for a car. You can't instantaneously choose the car's velocity and steering angle!
- **Reward Function**: I trained the agent using curriculum learning. As I changed the reward function from one phase of the curriculum to the next, I will talk about this in the next section.
- **Termination**: An episode terminates when the car successfully parks (position, orientation, and velocity are within tolerances), collides with an obstacle, or exceeds a maximum number of steps.


### Training with Curriculum Learning

My first attempt at training the agent was to train the agent in one go. I configured the reward function to give a big reward for reaching the desired parking position and a big penalty for collisions. I also added some reward shaping to try to get the agent to move towards the goal. I had little success with the reward shaping, as the agent would find weird local optima (e.g. sitting there and doing nothing).

I then decided to keep the rewards sparse and do curriculum learning instead. This approach did indeed work! Here's what I did:
- **Phase 1**: Reward for reaching goal: +100, penalty for collision: -100. Position tolerance is 5 meters, and there is no desired orientation or velocity constraints. The agent learned to drive towards the parking stall.
- **Phase 2**: The only change was to reduce position tolerance to 2.5 meters. The agent learned to get closer to the parking stall.
- **Phase 3**: The only change was to further reduce position tolerance to 0.5 meter. At this point, the agent had to learn to drive into the parking stall without crashing.
- **Phase 4**: I changed the hyperparameters to make the training more stable (lower learning rate, lower clip range, lower entropy coefficient). I also changed the reward function so if the car reached the goal, the car would be penalized for parking crookedly. The agent learned to park less crooked by about 5 degrees.
- **Phase 5**: This time, I added a penalty for speed when it reached the goal. The agent learned to slow down before reaching the goal.

I saved the diagnostics and models for each of these phases under the `models/perp_parking` and `training_logs/perp_parking` directories. To view a plot, set the `SCENARIO_NAME` variable in `train.py` to the desired phase (e.g. `perp_parking/phase_5/`) and set `PLOT = True`. To see a model running, set `RENDER=True` and `EVALUATE = True`.

By observing the diagnostic plots, I made the following observations:
- For Phases 1-3, learning was extremely stable. The reward curve increased sharply and plateaued at the maximum. 
- During phase 4 and 5, learning was slower and had more variance. I had to let the training run for twice as long for phase 5 to see a good result. I definitely could have run the training for much longer in each of these phases, but I was limited on time.

### Hyperparameters

For phases 1-3:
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

For phases 4-5:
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

Here are some ideas for future improvements:
- Allow training to run for longer in the later phases. I was limited on time, so I had to cut training short.
- Further tighten the positional tolerance. 0.5 meters from the parking stall center is still good, but could be better.
- Use hyperparameter tuning to find better training hyperparameters, especially for the later phases where learning was slower and more spiky.
- Experiment with a parallel parking scenario as well.
