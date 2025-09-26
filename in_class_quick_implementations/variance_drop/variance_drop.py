import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy import stats


class EvolutionaryOptimizer:
    def __init__(self, N=100, k=20, generations=50):
        """
        Initialize the evolutionary optimizer.

        Args:
            N (int): Total number of points to sample each generation
            k (int): Number of top points to keep for next generation
            generations (int): Number of generations to run
        """
        self.N = N
        self.k = k
        self.generations = generations

        # Initialize parameters
        self.current_mean = 0.0
        self.current_std = 1.0

        # Storage for animation
        self.history = {
            "means": [],
            "stds": [],
            "populations": [],
            "selected": [],
            "generation": [],
        }

    def sample_population(self):
        """Sample N points from current normal distribution."""
        return np.random.normal(
            loc=self.current_mean, scale=self.current_std, size=self.N
        )

    def select_top_k(self, population):
        """
        Select top k points (highest values).

        Args:
            population (np.array): Array of sampled points

        Returns:
            np.array: Top k points sorted in descending order
        """
        sorted_indices = np.argsort(population)[::-1]  # Sort descending
        return population[sorted_indices[: self.k]]

    def update_parameters(self, selected_points):
        """
        Update mean and standard deviation based on selected points.

        Args:
            selected_points (np.array): Top k selected points
        """
        self.current_mean = np.mean(selected_points)
        # Use sample standard deviation (ddof=1)
        self.current_std = np.std(selected_points, ddof=1)

        # Ensure std doesn't become too small (avoid numerical issues)
        if self.current_std < 0.01:
            self.current_std = 0.01

    def run_generation(self):
        """Run a single generation of the algorithm."""
        # Sample population
        population = self.sample_population()

        # Select top k
        selected = self.select_top_k(population)

        # Store for animation
        self.history["populations"].append(population.copy())
        self.history["selected"].append(selected.copy())
        self.history["means"].append(self.current_mean)
        self.history["stds"].append(self.current_std)
        self.history["generation"].append(len(self.history["means"]) - 1)

        # Update parameters for next generation
        self.update_parameters(selected)

        return population, selected

    def run(self):
        """Run the complete evolutionary process."""
        print(f"Starting evolutionary optimization:")
        print(f"Population size (N): {self.N}")
        print(f"Selection size (k): {self.k}")
        print(f"Generations: {self.generations}")
        print(f"Initial mean: {self.current_mean:.3f}, std: {self.current_std:.3f}")
        print("-" * 50)

        for gen in range(self.generations):
            population, selected = self.run_generation()

            if gen % 10 == 0 or gen == self.generations - 1:
                print(
                    f"Generation {gen:3d}: mean={self.current_mean:7.3f}, "
                    f"std={self.current_std:6.3f}, max={np.max(selected):7.3f}"
                )

        print("-" * 50)
        print(f"Final mean: {self.current_mean:.3f}, std: {self.current_std:.3f}")
        return self.history


def create_animation(optimizer_history, save_path=None):
    """
    Create an animated visualization of the evolutionary process.

    Args:
        optimizer_history (dict): History from EvolutionaryOptimizer.run()
        save_path (str, optional): Path to save the animation
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Evolutionary Optimization Animation", fontsize=16)

    # Set up subplots
    generations = len(optimizer_history["means"])

    # Subplot 1: Current population distribution
    ax1.set_title("Current Population Distribution")
    ax1.set_xlabel("Value")
    ax1.set_ylabel("Density")

    # Subplot 2: Selected points over time
    ax2.set_title("Selected Points Over Generations")
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Value")

    # Subplot 3: Mean and std evolution
    ax3.set_title("Parameter Evolution")
    ax3.set_xlabel("Generation")
    ax3.set_ylabel("Value")

    # Subplot 4: Population scatter
    ax4.set_title("Population Scatter (Current Generation)")
    ax4.set_xlabel("Point Index")
    ax4.set_ylabel("Value")

    def animate(frame):
        # Clear all axes
        for ax in [ax1, ax2, ax3, ax4]:
            ax.clear()

        # Get current data
        current_pop = optimizer_history["populations"][frame]
        current_selected = optimizer_history["selected"][frame]
        current_mean = optimizer_history["means"][frame]
        current_std = optimizer_history["stds"][frame]

        # Subplot 1: Histogram of current population
        ax1.hist(
            current_pop,
            bins=30,
            alpha=0.7,
            color="lightblue",
            density=True,
            label="All points",
        )
        ax1.hist(
            current_selected,
            bins=15,
            alpha=0.8,
            color="red",
            density=True,
            label=f"Top {len(current_selected)}",
        )

        # Overlay theoretical normal distribution
        x_range = np.linspace(current_pop.min(), current_pop.max(), 100)
        theoretical_dist = stats.norm.pdf(x_range, current_mean, current_std)
        ax1.plot(x_range, theoretical_dist, "k--", linewidth=2, label="Theoretical")

        ax1.set_title(f"Population Distribution (Gen {frame})")
        ax1.set_xlabel("Value")
        ax1.set_ylabel("Density")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Subplot 2: Selected points over generations
        if frame > 0:
            for i in range(frame + 1):
                selected_points = optimizer_history["selected"][i]
                ax2.scatter(
                    [i] * len(selected_points),
                    selected_points,
                    alpha=0.6,
                    s=20,
                    color="red",
                )

        ax2.set_title("Selected Points Over Generations")
        ax2.set_xlabel("Generation")
        ax2.set_ylabel("Value")
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(-1, generations)

        # Subplot 3: Parameter evolution
        if frame > 0:
            gens = list(range(frame + 1))
            means = optimizer_history["means"][: frame + 1]
            stds = optimizer_history["stds"][: frame + 1]

            ax3.plot(
                gens, means, "b-", linewidth=2, label="Mean", marker="o", markersize=4
            )
            ax3.plot(
                gens, stds, "g-", linewidth=2, label="Std Dev", marker="s", markersize=4
            )

        ax3.set_title("Parameter Evolution")
        ax3.set_xlabel("Generation")
        ax3.set_ylabel("Value")
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim(-1, generations)

        # Subplot 4: Current population scatter
        indices = np.arange(len(current_pop))
        selected_indices = np.argsort(current_pop)[-len(current_selected) :]

        # Plot all points
        ax4.scatter(
            indices, current_pop, alpha=0.6, color="lightblue", s=30, label="All points"
        )
        # Highlight selected points
        ax4.scatter(
            selected_indices,
            current_pop[selected_indices],
            alpha=0.8,
            color="red",
            s=50,
            label=f"Top {len(current_selected)}",
        )

        ax4.axhline(
            y=current_mean, color="black", linestyle="--", alpha=0.7, label="Mean"
        )
        ax4.set_title(f"Population Scatter (Gen {frame})")
        ax4.set_xlabel("Point Index")
        ax4.set_ylabel("Value")
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # Add text with current statistics
        stats_text = f"Gen: {frame}\nMean: {current_mean:.3f}\nStd: {current_std:.3f}\nMax: {np.max(current_selected):.3f}"
        ax4.text(
            0.02,
            0.98,
            stats_text,
            transform=ax4.transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        )

    # Create animation
    anim = animation.FuncAnimation(
        fig, animate, frames=generations, interval=500, blit=False, repeat=True
    )

    plt.tight_layout()

    if save_path:
        print(f"Saving animation to {save_path}...")
        anim.save(save_path, writer="pillow", fps=2)
        print("Animation saved!")

    return anim


def main():
    """Main function to run the evolutionary optimizer with animation."""
    # Create and run optimizer
    optimizer = EvolutionaryOptimizer(N=100, k=20, generations=50)
    history = optimizer.run()

    # Create animation
    print("\nCreating animation...")
    anim = create_animation(history, save_path="evolutionary_optimization.gif")

    # Show the animation
    plt.show()

    # Print final statistics
    print("\n" + "=" * 60)
    print("FINAL RESULTS:")
    print("=" * 60)
    print(f"Starting distribution: N(0, 1)")
    print(
        f"Final distribution: N({history['means'][-1]:.3f}, {history['stds'][-1]:.3f})"
    )
    print(f"Total improvement in mean: {history['means'][-1]:.3f}")
    print(f"Final standard deviation: {history['stds'][-1]:.3f}")

    # Show convergence statistics
    final_selected = history["selected"][-1]
    print(
        f"Final selected points range: [{np.min(final_selected):.3f}, {np.max(final_selected):.3f}]"
    )
    print(f"Mean of final selected points: {np.mean(final_selected):.3f}")


if __name__ == "__main__":
    main()
