import json
import matplotlib.pyplot as plt
import os

def plot_loss_history_combined(json_path="saved_weights/loss_history.json"):
    """
    Loads the loss history from a JSON file and plots both the Generator 
    and Discriminator losses on the same plot.
    """
    if not os.path.exists(json_path):
        print(f"Error: Could not find the file at '{json_path}'.")
        print("Make sure you have run the training script and the file exists.")
        return

    # Load the JSON data
    with open(json_path, 'r') as f:
        history = json.load(f)

    g_losses = history.get('g_loss', [])
    d_losses = history.get('d_loss', [])

    if not g_losses or not d_losses:
        print("Error: The loss history appears to be empty or malformed.")
        return

    iterations = range(1, len(g_losses) + 1)

    # Initialize a single plot
    plt.figure(figsize=(10, 6))

    # Plot both losses on the same axes
    plt.plot(iterations, g_losses, label='Generator Loss', color='#1f77b4', linewidth=1.5)
    plt.plot(iterations, d_losses, label='Discriminator Loss', color='#ff7f0e', linewidth=1.5, alpha=0.8)

    # Formatting the plot
    plt.title('GAN Training Loss per Iteration', fontsize=14, fontweight='bold')
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # The legend is crucial here to distinguish the two lines
    plt.legend(loc="upper right", fontsize=11)

    # Adjust layout
    plt.tight_layout()

    # Save the figure
    save_path = "saved_weights/training_loss_plot_combined.png"
    plt.savefig(save_path, dpi=300)
    print(f"Plot successfully saved to: {save_path}")

    # Display the plot
    plt.show()

if __name__ == "__main__":
    plot_loss_history_combined()