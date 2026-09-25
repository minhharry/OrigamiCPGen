import argparse
import json
import os
import torch
import matplotlib.pyplot as plt

def plot_loss(train_losses, val_losses=None, val_epochs=None, save_path="loss_plot.png", title="Training Progress", xlabel="Epoch", ylabel="Loss Value", label_train="Training Loss", label_val="Validation Loss"):
    """
    Plots the training and (optionally) validation loss curves.
    """
    # Use a more modern style for the plot
    plt.style.use('seaborn-v0_8-muted')
    fig, ax = plt.subplots(figsize=(12, 7), dpi=150)
    
    # Plot training loss with a solid line
    ax.plot(range(1, len(train_losses) + 1), train_losses, 
            label=label_train, 
            color='#1f77b4', linewidth=2, alpha=0.8)
    
    # Plot validation loss with markers
    if val_losses and val_epochs:
        # Filter val_epochs to match val_losses length if there's a mismatch
        plot_val_epochs = val_epochs[:len(val_losses)]
        plot_val_losses = val_losses[:len(plot_val_epochs)]
        
        ax.plot(plot_val_epochs, plot_val_losses, 
                label=label_val, 
                color='#ff7f0e', marker='o', markersize=6, 
                linestyle='--', linewidth=1.5)
    
    # Enhancing the aesthetics
    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold', labelpad=10)
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    ax.legend(frameon=True, shadow=True, fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.6)
    
    # Use log scale if losses vary significantly
    if len(train_losses) > 0 and max(train_losses) / (min(train_losses) + 1e-6) > 100:
        ax.set_yscale('log')
        ax.set_ylabel(f'{ylabel} (Log Scale)', fontsize=12, fontweight='bold', labelpad=10)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    print(f"Successfully generated loss plot at: {save_path}")
    
def main():
    parser = argparse.ArgumentParser(description="Replot loss curves from a training checkpoint or text file.")
    parser.add_argument("input_file", type=str, help="Path to the .pth checkpoint file or .txt/.json loss file.")
    parser.add_argument("--save_path", type=str, default=None, help="Path to save the resulting plot image.")
    parser.add_argument("--title", type=str, default="Training Progress", help="Title of the plot.")
    args = parser.parse_args()

    if not os.path.exists(args.input_file):
        print(f"Error: Input file not found: {args.input_file}")
        return

    print(f"Loading input: {args.input_file}")
    
    train_losses = []
    val_losses = []
    val_epochs = []
    
    file_ext = os.path.splitext(args.input_file)[1].lower()
    
    if file_ext == ".pth":
        try:
            # Load on CPU to avoid requiring CUDA for just plotting
            checkpoint = torch.load(args.input_file, map_location=torch.device('cpu'))
            train_losses = checkpoint.get('train_losses', [])
            val_losses = checkpoint.get('val_losses', [])
            
            # Try to infer validation epochs for VAE checkpoints
            checkpoint_dir = os.path.dirname(os.path.abspath(args.input_file))
            args_file = os.path.join(checkpoint_dir, "args.txt")
            save_every = 2
            
            if os.path.exists(args_file):
                try:
                    with open(args_file, "r") as f:
                        run_args = json.load(f)
                        save_every = run_args.get("save_every", 2)
                except: pass
            elif len(val_losses) > 0:
                save_every = max(1, len(train_losses) // len(val_losses))
            
            val_epochs = [(i + 1) * save_every for i in range(len(val_losses))]
            if not args.title or args.title == "Training Progress":
                args.title = "VAE Training Progress"
                
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            return
            
    elif file_ext in [".txt", ".json"]:
        try:
            with open(args.input_file, "r") as f:
                if file_ext == ".json":
                    data = json.load(f)
                    if isinstance(data, list):
                        train_losses = data
                    elif isinstance(data, dict):
                        train_losses = data.get("train_losses", data.get("losses", []))
                        val_losses = data.get("val_losses", [])
                        val_epochs = data.get("val_epochs", [])
                else:
                    # Assume one loss per line
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                train_losses.append(float(line))
                            except ValueError:
                                continue
        except Exception as e:
            print(f"Error loading text/json file: {e}")
            return
    else:
        print(f"Unsupported file extension: {file_ext}")
        return

    if not train_losses:
        print("Error: No training losses found.")
        return

    # Determine save path
    if args.save_path is None:
        checkpoint_dir = os.path.dirname(os.path.abspath(args.input_file))
        base_name = os.path.basename(args.input_file).replace(file_ext, "_loss.png")
        save_path = os.path.join(checkpoint_dir, base_name)
    else:
        save_path = args.save_path

    plot_loss(train_losses, val_losses, val_epochs, save_path, title=args.title)

if __name__ == "__main__":
    main()
