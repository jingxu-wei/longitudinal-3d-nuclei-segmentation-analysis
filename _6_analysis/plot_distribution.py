import matplotlib.pyplot as plt
import numpy as np

def plot_distribution(array, name, output_path, axis=None):
    mean_a = np.mean(array)
    median_a = np.median(array)
    std_a = np.std(array)

    plt.figure()
    plt.hist(array, bins='fd', color='skyblue', edgecolor='black', alpha=0.6, label="Distribution")

    plt.axvline(mean_a, color='red', linestyle='dashed', linewidth=2, label=f'Mean: {mean_a:.1f}')
    plt.axvline(median_a, color='green', linestyle='-', linewidth=2, label=f'Median: {median_a:.1f}')
    plt.axvspan(mean_a - std_a, mean_a + std_a, color='red', alpha=0.1, label='Standard deviation')

    plt.title(f"{name} Distribution")
    if axis:
        plt.xlabel(axis)
    else:
        plt.xlabel(name)
    plt.ylabel("Number of Nuclei")
    plt.legend()

    plot_name = name.lower().replace(" ", "_")
    plt.savefig(output_path / f"hist_{plot_name}.png", dpi=500, bbox_inches='tight')
    plt.close()

    # Complementary figure: equivalent diameter boxplot
    plt.figure(figsize=(6, 8))
    plt.boxplot(array, vert=True, patch_artist=True,
                boxprops=dict(facecolor='#2A9D8F', edgecolor='black', alpha=0.7),
                medianprops=dict(color='black', linewidth=2),
                whiskerprops=dict(color='black'),
                capprops=dict(color='black'))

    x_jitter = np.random.normal(1, 0.04, size=len(array))
    plt.scatter(x_jitter, array, alpha=0.4, color='gray', s=15, zorder=3)

    plt.title(f"{name} Boxplot")
    if axis:
        plt.ylabel(axis)
    else:
        plt.ylabel(name)
    plt.savefig(output_path / f"boxplot_{plot_name}.png", dpi=500, bbox_inches='tight')
    plt.close()