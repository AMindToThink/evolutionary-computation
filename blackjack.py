# %%
import gymnasium as gym
import torch
import numpy as np
from tqdm import tqdm

population_size = 100
mutation_rate = 0.05
generations = 2000
survival_threshold = 0.25

env = gym.make("Blackjack-v1", natural=False, sab=False)

# Method 1: Extract shape from observation space programmatically
obs_shape = tuple(space.n for space in env.observation_space.spaces)
print(f"Observation shape: {obs_shape}")


# %%
def initialize_population(n):
    population_torch = torch.randint(0, 2, (n,) + obs_shape, dtype=torch.bool)

    return population_torch


population = initialize_population(population_size)
print(population[0])


# %%
def run_blackjack(individual):

    # Reset environment to start a new episode
    observation, info = env.reset()

    episode_over = False
    total_reward = 0

    while not episode_over:
        # Choose an action: 0 = push cart left, 1 = push cart right
        action = individual[observation[0], observation[1], observation[2]].int().item()
        # print(f"Taking {action}")
        # Take the action and see what happens
        observation, reward, terminated, truncated, info = env.step(action)

        # reward: +1 for each step the pole stays upright
        # terminated: True if pole falls too far (agent failed)
        # truncated: True if we hit the time limit (500 steps)

        total_reward += reward
        episode_over = terminated or truncated
    return total_reward


def test_individual(individual, times=10):
    return sum(run_blackjack(individual) for t in range(times))


for i in tqdm(range(generations)):
    scores = [test_individual(individual) for individual in population]
    print(f"Total score: {sum(scores)}")
    sorted_score_indices = np.argsort(scores)
    # Find indices of bottom survival_threshold proportion to remove
    num_to_remove = int(len(scores) * survival_threshold)
    bottom_indices = sorted_score_indices[:num_to_remove]

    # Remove the worst players
    keep_mask = torch.ones(len(population), dtype=torch.bool)
    keep_mask[bottom_indices] = False
    keep_population = population[keep_mask]

    # Add descendants to the population
    num_to_copy = int(len(scores) * survival_threshold)
    top_indices = sorted_score_indices[population_size - num_to_remove :]
    top_copies = population[top_indices].clone()

    # Create a tensor of random values between 0 and 1 with the same shape as top_copies
    mutation_mask = torch.rand_like(top_copies, dtype=torch.float) < mutation_rate
    # Convert to int if you need integer values (1s and 0s)
    mutation_mask = mutation_mask.int()

    mutated_copies = torch.logical_xor(mutation_mask, top_copies)

    population = torch.cat((keep_population, mutated_copies))


env.close()

# %%
