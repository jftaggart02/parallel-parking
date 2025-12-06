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
git clone https://gitlab.com/jftaggart021/usu_classes/reinforcement_learning/parallel-parking.git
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

