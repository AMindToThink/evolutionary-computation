# %%
import gymnasium as gym
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time

population_size = 1000
mutation_rate = 0.1
generations = 2000
mutation_only_proportion = 0.05
mate_offspring_proportion = 0.2
sexy_proportion = 0.1
survival_threshold = mutation_only_proportion + mate_offspring_proportion
test_individual_times = 10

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

# Setup for real-time plotting
plt.ion()  # Turn on interactive mode
fig, ax = plt.subplots(figsize=(10, 6))
ax.set_xlabel("Generation")
ax.set_ylabel("Total Score (Sum of all individuals)")
ax.set_title("Real-time Evolution Progress")
ax.grid(True, alpha=0.3)

# Data storage for plotting
generations_data = []
average_scores_data = []
(line,) = ax.plot([], [], "b-", linewidth=2, label="Total Score")
ax.legend()


def update_plot(generation, average_score):
    """Update the real-time plot with new data"""
    generations_data.append(generation)
    average_scores_data.append(average_score)

    # Update line data
    line.set_data(generations_data, average_scores_data)

    # Adjust axis limits
    ax.set_xlim(0, max(generation + 1, 10))
    ax.set_ylim(min(average_scores_data) - 0.05, max(average_scores_data) + 0.05)

    # Draw and flush
    fig.canvas.draw()
    fig.canvas.flush_events()
    plt.pause(0.01)  # Small pause to allow plot to update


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


def test_individual(individual, times):
    return sum(run_blackjack(individual) for t in range(times)) / times


for i in tqdm(range(generations)):
    scores = [
        test_individual(individual, test_individual_times) for individual in population
    ]
    average_score = sum(scores) / len(population)
    print(f"Generation {i}: Average score: {average_score}")

    # Update the real-time plot
    update_plot(i, average_score)

    sorted_score_indices = np.argsort(scores)
    # Find indices of bottom survival_threshold proportion to remove
    num_to_remove = int(len(scores) * survival_threshold)
    bottom_indices = sorted_score_indices[:num_to_remove]

    # Remove the worst players
    keep_mask = torch.ones(len(population), dtype=torch.bool)
    keep_mask[bottom_indices] = False
    keep_population = population[keep_mask]

    def get_mutants(population, sorted_score_indices, mutation_only_proportion):
        # The best of the population are copied and mutated (no sex)
        num_to_mutate = int(len(scores) * mutation_only_proportion)
        top_indices = sorted_score_indices[population_size - num_to_mutate :]
        top_copies = population[top_indices].clone()

        # Create a tensor of random values between 0 and 1 with the same shape as top_copies
        mutation_mask = torch.rand_like(top_copies, dtype=torch.float) < mutation_rate
        # Convert to int if you need integer values (1s and 0s)
        mutation_mask = mutation_mask.int()

        mutated_copies = torch.logical_xor(mutation_mask, top_copies)
        return mutated_copies

    def get_offspring(population, sorted_score_indices, mate_offspring_proportion):
        num_mate_offspring = int(len(scores) * mate_offspring_proportion)

        # Method 1: Random pairing from keep_population
        # Randomly select pairs from the surviving population
        num_sexy = int(len(population) * sexy_proportion)

        # Create random indices for parent pairs
        parent1_indices = torch.randint(0, num_sexy, (num_mate_offspring,))
        parent2_indices = torch.randint(0, num_sexy, (num_mate_offspring,))

        top_indices = sorted_score_indices[population_size - num_sexy :]
        all_parents = population[top_indices]
        # Get the actual parent tensors
        parents1 = all_parents[parent1_indices]
        parents2 = all_parents[parent2_indices]

        # Create offspring through crossover (simple example: random crossover)
        crossover_mask = torch.rand_like(parents1, dtype=torch.float) < 0.5
        offspring = torch.where(crossover_mask, parents1, parents2)

        return offspring

    mutated_copies = get_mutants(
        population,
        sorted_score_indices,
        mutation_only_proportion=mutation_only_proportion,
    )

    offspring = get_offspring(
        population,
        sorted_score_indices,
        mate_offspring_proportion=mate_offspring_proportion,
    )

    population = torch.cat((keep_population, mutated_copies, offspring))
    assert len(population) == population_size

print(f"\nEvolution completed! Final total score: {average_scores_data[-1]}")
print(f"Best generation: {generations_data[np.argmax(average_scores_data)]}")
print(f"Best total score: {max(average_scores_data)}")

# Keep the plot open and save it
plt.ioff()  # Turn off interactive mode
plt.savefig("evolution_progress.png", dpi=300, bbox_inches="tight")
plt.show()  # Keep the plot window open

env.close()

# %%
