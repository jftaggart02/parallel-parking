import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_from_csv(csv_path: str) -> plt.Figure | None:
    """Read a CSV (progress log) and generate the training plots.

    Args:
        csv_path: Path to the CSV file containing training logs.

    Returns:
        The matplotlib Figure object if created, otherwise None.
    """

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Could not find '{csv_path}'. Make sure CSV logging is enabled."
        )

    df = pd.read_csv(csv_path)

    # Helper to avoid errors if a column is missing
    def maybe(col: str):
        return df[col] if col in df.columns else None

    # Matplotlib plots
    fig = plt.figure(figsize=(12, 18))

    # 1. Episode reward
    plt.subplot(3, 3, 1)
    rew = maybe("rollout/ep_rew_mean")
    if rew is not None:
        plt.plot(df["time/total_timesteps"], rew)
        plt.title("Episode Reward vs Timesteps")
        plt.xlabel("Timesteps")
        plt.ylabel("Mean Episode Reward")

    # 2. Approximate KL
    plt.subplot(3, 3, 2)
    kl = maybe("train/approx_kl")
    if kl is not None:
        plt.plot(df["time/total_timesteps"], kl)
        plt.title("Approximate KL Divergence")
        plt.xlabel("Timesteps")
        plt.ylabel("Approx KL")

    # 3. Clip fraction
    plt.subplot(3, 3, 3)
    clip_frac = maybe("train/clip_fraction")
    if clip_frac is not None:
        plt.plot(df["time/total_timesteps"], clip_frac)
        plt.title("Clip Fraction")
        plt.xlabel("Timesteps")
        plt.ylabel("Clip Fraction")

    # 4. Entropy loss
    plt.subplot(3, 3, 4)
    entropy_loss = maybe("train/entropy_loss")
    if entropy_loss is not None:
        plt.plot(df["time/total_timesteps"], entropy_loss)
        plt.title("Entropy Loss")
        plt.xlabel("Timesteps")
        plt.ylabel("Entropy Loss")

    # 5. Value loss
    plt.subplot(3, 3, 5)
    value_loss = maybe("train/value_loss")
    if value_loss is not None:
        plt.plot(df["time/total_timesteps"], value_loss)
        plt.title("Value Loss")
        plt.xlabel("Timesteps")
        plt.ylabel("Value Loss")

    # 6. Policy Gradient loss
    plt.subplot(3, 3, 6)
    policy_loss = maybe("train/policy_gradient_loss")
    if policy_loss is not None:
        plt.plot(df["time/total_timesteps"], policy_loss)
        plt.title("Policy Gradient Loss")
        plt.xlabel("Timesteps")
        plt.ylabel("Policy Gradient Loss")

    # 7. Loss
    plt.subplot(3, 3, 7)
    policy_loss = maybe("train/loss")
    if policy_loss is not None:
        plt.plot(df["time/total_timesteps"], policy_loss)
        plt.title("Loss")
        plt.xlabel("Timesteps")
        plt.ylabel("Loss")

    plt.tight_layout(h_pad=5.0)
    plt.show()
    return fig
