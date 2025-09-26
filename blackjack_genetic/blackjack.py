# %%
import gymnasium as gym
import torch
import numpy as np
from tqdm import tqdm
import wandb
import time

population_size = 10000
mutation_rate = 0.1
generations = 2000
mutation_only_proportion = 0.15
mate_offspring_proportion = 0.6
sexy_proportion = 0.15
survival_threshold = mutation_only_proportion + mate_offspring_proportion
assert sexy_proportion < 1 - survival_threshold
test_individual_times = 20

# Initialize Weights & Biases
wandb.init(
    project="blackjack-evolution",
    config={
        "population_size": population_size,
        "mutation_rate": mutation_rate,
        "generations": generations,
        "mutation_only_proportion": mutation_only_proportion,
        "mate_offspring_proportion": mate_offspring_proportion,
        "sexy_proportion": sexy_proportion,
        "survival_threshold": survival_threshold,
        "test_individual_times": test_individual_times,
    },
)

env = gym.make("Blackjack-v1", natural=False, sab=False)

# Method 1: Extract shape from observation space programmatically
obs_shape = tuple(space.n for space in env.observation_space.spaces)
print(f"Observation shape: {obs_shape}")


# %%
def initialize_population(n):
    population_torch = torch.randint(0, 2, (n,) + obs_shape, dtype=torch.bool)

    return population_torch


population = initialize_population(population_size)
# Data storage for tracking best scores
average_scores_data = []


# %%
def run_blackjack(individual):

    # Reset environment to start a new episode
    observation, info = env.reset()

    episode_over = False
    total_reward = 0

    while not episode_over:
        # Choose an action: 0 = push cart left, 1 = push cart right
        action = individual[observation].int().item()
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


for i in range(generations):
    scores = [
        test_individual(individual, test_individual_times) for individual in population
    ]
    average_score = sum(scores) / len(population)
    max_score = max(scores)
    min_score = min(scores)
    print(f"Generation {i}: Average score: {average_score}")

    # Get best individual more efficiently
    best_idx = np.argmax(scores)
    best_individual = population[best_idx]

    # Log metrics to wandb
    wandb.log(
        {
            "generation": i,
            "average_score": average_score,
            "max_score": max_score,
            "min_score": min_score,
            "score_std": np.std(scores),
        }
    )

    # Log best solution periodically (every 100 generations) to avoid excessive data
    if i % 100 == 0 or i == generations - 1:
        wandb.log(
            {
                "best_solution_tensor": wandb.Histogram(
                    best_individual.float().numpy()
                ),
                "best_solution_summary": {
                    "generation": i,
                    "score": max_score,
                    "solution_mean": float(best_individual.float().mean()),
                    "solution_std": float(best_individual.float().std()),
                    "true_ratio": float(
                        best_individual.float().mean()
                    ),  # proportion of True values
                },
            }
        )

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

print(f"\nEvolution completed! Final average score: {average_score}")

# Finish the wandb run
wandb.finish()
env.close()

# %%
