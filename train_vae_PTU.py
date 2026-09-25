import argparse
import json
import os
import shutil
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

import random
from dataset import PhysicEngineDatasetPTU
from model import TransformerVAE2
from torchinfo import summary


def save_checkpoint(model, optimizer, epoch, train_losses, val_losses, filename):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_losses,
        'val_losses': val_losses,
    }
    torch.save(checkpoint, filename)
    print(f"Checkpoint saved to {filename}")

def load_checkpoint(model, optimizer, filename):
    checkpoint = torch.load(filename)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['train_losses'], checkpoint['val_losses']

def plot_loss(losses, save_path, val_losses=None, val_epochs=None):
    plt.figure()
    plt.plot(losses, label='Training Loss')
    if val_losses is not None and val_epochs is not None:
        plt.plot(val_epochs, val_losses, label='Validation Loss', marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss over Epochs')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

def archive_project(dest_fold, ignore_dirs=None):
    print(f"Archiving project state to {dest_fold}...")
    if not os.path.exists(dest_fold):
        os.makedirs(dest_fold)
    
    root_dir = os.getcwd()
    abs_dest_fold = os.path.abspath(dest_fold)

    for root, dirs, files in os.walk(root_dir):
        # Skip hidden directories like .git, .venv, previous archives, and checkpoint folders
        if ignore_dirs:
            dirs[:] = [d for d in dirs if d not in ignore_dirs]
        
        dirs[:] = [d for d in dirs if not d.startswith('.') 
        and not d.startswith('run_archive_') 
        and d != 'checkpoints'
        and d != 'data'
        and d != 'output'
        and d != 'test_fold'
        and d != 'pattern7x7'
        and d != 'inference_output'
        ]
        
        # Skip the destination folder itself to avoid infinite recursion
        if os.path.abspath(root).startswith(abs_dest_fold):
            continue

        for file in files:
            if file.endswith(('.py', '.ipynb', '.json')):
                src_file = os.path.join(root, file)
                rel_path = os.path.relpath(src_file, root_dir)
                dst_file = os.path.join(abs_dest_fold, rel_path)
                
                os.makedirs(os.path.dirname(dst_file), exist_ok=True)
                shutil.copy2(src_file, dst_file)
    print("Archiving complete.")

def elbo_loss(recon_x, x, mu, logvar, kl_weight=1.0):
    recon_loss = F.mse_loss(recon_x, x, reduction='mean') # Mean per element
    # kl per sample, then mean over batch
    kl_loss = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
    return recon_loss + kl_weight * kl_loss, recon_loss, kl_loss

def main():
    parser = argparse.ArgumentParser(description="Train Conditional VAE Model")
    parser.add_argument("--epochs", type=int, default=500, help="Number of epochs to train")
    parser.add_argument("--save_every", type=int, default=2, help="Save checkpoint every N epochs")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--kl_weight", type=float, default=0.01, help="Max weight for KL Divergence")
    parser.add_argument("--kl_anneal_start", type=int, default=0, help="Epoch to start increasing KL weight")
    parser.add_argument("--kl_anneal_end", type=int, default=4, help="Epoch to reach max KL weight")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Base directory to save checkpoints and logs")
    
    args = parser.parse_args()

    # Create checkpoint directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.output_dir, f"vae_run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    # Save args to run_dir
    with open(os.path.join(run_dir, "args.txt"), "w") as f:
        json.dump(vars(args), f)

    # Archive Project State to subfolder of run_dir
    archive_dir = os.path.join(run_dir, "source_archive")
    archive_project(archive_dir, ignore_dirs=[args.output_dir])

    # Setup hardware
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    print(f"Run directory: {run_dir}")

    # Prepare data
    dataset = PhysicEngineDatasetPTU(shuffle_seed=42)
    
    indices = list(range(len(dataset)))
    split = int(0.8 * len(dataset))
    train_indices = indices[:split]
    val_indices = indices[split:]

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, persistent_workers=True)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, persistent_workers=True)
    
    print(f"Loaded dataset with {len(dataset)} samples. Training: {len(train_dataset)}, Validation: {len(val_dataset)}")

    # Infer sizes
    sample_pt, sample_theta, _ = dataset[0]
    num_thetas = sample_theta.shape[0]

    # Model Setup
    model = TransformerVAE2(num_thetas=num_thetas, latent_dim=64).to(device)
    summary(model, input_size=(sample_theta.unsqueeze(0).shape, sample_pt.unsqueeze(0).shape))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_epoch = 0
    losses = []
    recon_losses = []
    kl_losses = []
    val_losses = []
    val_epochs = []

    # Resume if requested
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"Loading checkpoint from {args.resume}")
            start_epoch, train_losses, val_losses = load_checkpoint(model, optimizer, args.resume)
            start_epoch += 1 # Continue from next epoch
            print(f"Resuming from epoch {start_epoch}")
        else:
            print(f"Checkpoint file not found: {args.resume}")

    # Training Loop
    for epoch in range(start_epoch, args.epochs):
        # KL Annealing schedule
        if epoch < args.kl_anneal_start:
            current_kl_weight = 0.0
        elif epoch < args.kl_anneal_end:
            current_kl_weight = args.kl_weight * (epoch - args.kl_anneal_start) / (args.kl_anneal_end - args.kl_anneal_start)
        else:
            current_kl_weight = args.kl_weight

        model.train()
        epoch_loss = 0.0
        epoch_recon = 0.0
        epoch_kl = 0.0
        
        pbar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch in pbar:
            point_gt, target_theta, _ = batch
            
            point_gt = point_gt.to(device)
            target_theta = target_theta.to(device)
            
            optimizer.zero_grad()
            
            recon_theta, mu, logvar = model(target_theta, point_gt)
            loss, recon_loss, kl_loss = elbo_loss(recon_theta, target_theta, mu, logvar, kl_weight=current_kl_weight)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_recon += recon_loss.item()
            epoch_kl += kl_loss.item()
            
            pbar.set_postfix(Loss=f"{loss.item():.4f}", Recon=f"{recon_loss.item():.4f}", KL=f"{kl_loss.item():.4f}")
            
        avg_loss = epoch_loss / len(train_dataloader)
        losses.append(avg_loss)
        recon_losses.append(epoch_recon / len(train_dataloader))
        kl_losses.append(epoch_kl / len(train_dataloader))

        # Validation & Checkpointing
        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            model.eval()
            val_loss_total = 0.0
            val_batches = 0
            with torch.no_grad():
                for val_batch in val_dataloader:
                    val_point_gt, val_target_theta, _ = val_batch
                    val_point_gt = val_point_gt.to(device)
                    val_target_theta = val_target_theta.to(device)
                    
                    recon_theta, mu, logvar = model(val_target_theta, val_point_gt)
                    loss, _, _ = elbo_loss(recon_theta, val_target_theta, mu, logvar, kl_weight=current_kl_weight)
                    
                    val_loss_total += loss.item()
                    val_batches += 1
            
            avg_val_loss = val_loss_total / val_batches if val_batches > 0 else 0
            val_losses.append(avg_val_loss)
            val_epochs.append(epoch + 1)
            print(f"\nEpoch {epoch+1} Validation Loss: {avg_val_loss:.6f}")

            checkpoint_path = os.path.join(run_dir, f"checkpoint_epoch_{epoch+1}.pth")
            save_checkpoint(model, optimizer, epoch, losses, val_losses, checkpoint_path)
            
            # Also update loss plot
            plot_loss(losses, os.path.join(run_dir, "loss_curve.png"), val_losses, val_epochs)

    # Final Save detailed losses
    with open(os.path.join(run_dir, "losses.txt"), "w") as f:
        f.write("Epoch,Total Loss,Recon Loss,KL Loss\n")
        for i in range(len(losses)):
            f.write(f"{i+start_epoch},{losses[i]},{recon_losses[i]},{kl_losses[i]}\n")
            
    with open(os.path.join(run_dir, "val_losses.txt"), "w") as f:
        f.write("Epoch,Validation Loss\n")
        for ep, l in zip(val_epochs, val_losses):
            f.write(f"{ep},{l}\n")

    print(f"Training finished.")

if __name__ == "__main__":
    main()
