"""
Train a teacher DDPM model on Colored MNIST dataset.
This script trains the base diffusion model that will be used as the teacher
for HSIVI distillation.

Usage:
    python train_teacher_mnist.py --n_gpus 1 --batch_size 128 --n_epochs 200

After training, the model will be saved to ./pretrained_model/colored_mnist_ema.pt
"""

import os
import argparse
import logging
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets, transforms
from torchvision.utils import save_image
import numpy as np
from tqdm import tqdm
import math

# Import the UNet from the MNIST model file
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.ddpm_mnist import UNet


class ColoredMNIST(Dataset):
    """
    Colored MNIST dataset.
    Converts grayscale MNIST to RGB by randomly coloring the digits.
    Images are resized to 32x32.
    """
    def __init__(self, root='./data', train=True, transform=None, color_mode='random'):
        """
        Args:
            root: Data directory
            train: Whether to use training or test set
            transform: Additional transforms to apply
            color_mode: 'random' for random colors, 'fixed' for class-based colors
        """
        self.mnist = datasets.MNIST(root=root, train=train, download=True)
        self.color_mode = color_mode
        self.transform = transform
        
        # Predefined colors for each digit (0-9) when using fixed colors
        self.class_colors = [
            (1.0, 0.0, 0.0),    # 0 - Red
            (0.0, 1.0, 0.0),    # 1 - Green
            (0.0, 0.0, 1.0),    # 2 - Blue
            (1.0, 1.0, 0.0),    # 3 - Yellow
            (1.0, 0.0, 1.0),    # 4 - Magenta
            (0.0, 1.0, 1.0),    # 5 - Cyan
            (1.0, 0.5, 0.0),    # 6 - Orange
            (0.5, 0.0, 1.0),    # 7 - Purple
            (0.0, 0.5, 0.0),    # 8 - Dark Green
            (0.5, 0.5, 0.5),    # 9 - Gray
        ]
        
        # Base transform: keep native 28x28 size
        self.base_transform = transforms.Compose([
            transforms.ToTensor(),
        ])
    
    def __len__(self):
        return len(self.mnist)
    
    def __getitem__(self, idx):
        img, label = self.mnist[idx]
        
        # Convert to tensor (native 28x28)
        img = self.base_transform(img)  # Shape: (1, 28, 28)
        
        # Generate RGB image
        if self.color_mode == 'random':
            # Random foreground and background colors
            fg_color = torch.rand(3, 1, 1)
            bg_color = torch.rand(3, 1, 1)
        else:
            # Fixed colors based on class
            fg_color = torch.tensor(self.class_colors[label]).view(3, 1, 1)
            bg_color = torch.zeros(3, 1, 1)  # Black background
        
        # Create colored image: foreground * digit + background * (1 - digit)
        colored_img = fg_color * img + bg_color * (1 - img)
        
        # Scale to [-1, 1] range (standard for diffusion models)
        colored_img = colored_img * 2 - 1
        
        if self.transform:
            colored_img = self.transform(colored_img)
        
        return colored_img, label


class GaussianDiffusion:
    """
    Simple Gaussian diffusion process for training DDPM.
    """
    def __init__(self, num_timesteps=1000, beta_start=0.0001, beta_end=0.02, device='cuda'):
        self.num_timesteps = num_timesteps
        self.device = device
        
        # Linear beta schedule
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.ones(1, device=device), self.alphas_cumprod[:-1]])
        
        # Calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1:2], self.posterior_variance[1:]])
        )
        self.posterior_mean_coef1 = self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
    
    def q_sample(self, x_0, t, noise=None):
        """
        Forward diffusion process: q(x_t | x_0)
        """
        if noise is None:
            noise = torch.randn_like(x_0)
        
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        return sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise
    
    def p_losses(self, model, x_0, t, noise=None):
        """
        Calculate the loss for the denoising model.
        """
        if noise is None:
            noise = torch.randn_like(x_0)
        
        x_t = self.q_sample(x_0, t, noise)
        predicted_noise = model(x_t, t)
        
        loss = nn.functional.mse_loss(predicted_noise, noise)
        return loss
    
    @torch.no_grad()
    def p_sample(self, model, x, t):
        """
        Single step of reverse diffusion: p(x_{t-1} | x_t)
        """
        betas_t = self.betas[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_recip_alphas_t = (1.0 / torch.sqrt(self.alphas[t])).view(-1, 1, 1, 1)
        
        # Predict the noise
        predicted_noise = model(x, t)
        
        # Compute the mean
        model_mean = sqrt_recip_alphas_t * (x - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t)
        
        if t[0] == 0:
            return model_mean
        else:
            posterior_variance_t = self.posterior_variance[t].view(-1, 1, 1, 1)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise
    
    @torch.no_grad()
    def p_sample_loop(self, model, shape, device):
        """
        Full reverse diffusion loop: generate samples from noise.
        """
        batch_size = shape[0]
        x = torch.randn(shape, device=device)
        
        for i in reversed(range(self.num_timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x = self.p_sample(model, x, t)
        
        return x


class ExponentialMovingAverage:
    """
    Exponential Moving Average for model parameters.
    """
    def __init__(self, parameters, decay=0.9999):
        self.decay = decay
        self.shadow_params = [p.clone().detach() for p in parameters]
        self.collected_params = None
    
    def update(self, parameters):
        for shadow, param in zip(self.shadow_params, parameters):
            shadow.data = self.decay * shadow.data + (1 - self.decay) * param.data
    
    def copy_to(self, parameters):
        for shadow, param in zip(self.shadow_params, parameters):
            param.data.copy_(shadow.data)
    
    def store(self, parameters):
        self.collected_params = [p.clone() for p in parameters]
    
    def restore(self, parameters):
        for stored, param in zip(self.collected_params, parameters):
            param.data.copy_(stored.data)
    
    def state_dict(self):
        return {'shadow_params': self.shadow_params, 'decay': self.decay}
    
    def load_state_dict(self, state_dict):
        self.shadow_params = state_dict['shadow_params']
        self.decay = state_dict['decay']


def setup(rank, world_size, master_port):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(master_port)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def cleanup():
    dist.destroy_process_group()


def train(rank, world_size, args):
    if world_size > 1:
        setup(rank, world_size, args.master_port)
    
    device = torch.device(f'cuda:{rank}')
    torch.cuda.set_device(device)
    
    # Create dataset and dataloader
    dataset = ColoredMNIST(
        root=args.data_dir,
        train=True,
        color_mode=args.color_mode
    )
    
    if world_size > 1:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
        dataloader = DataLoader(
            dataset, 
            batch_size=args.batch_size // world_size,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True
        )
    else:
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True
        )
    
    # Create model
    model = UNet(
        in_channels=3,
        hid_channels=128,
        out_channels=3,
        ch_multipliers=[1, 2, 2, 2],
        num_res_blocks=2,
        apply_attn=[False, True, False, False],
        drop_rate=0.1
    ).to(device)
    
    if world_size > 1:
        model = DDP(model, device_ids=[rank])
    
    # Create diffusion process
    diffusion = GaussianDiffusion(num_timesteps=1000, device=device)
    
    # Create optimizer and EMA
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    ema = ExponentialMovingAverage(model.parameters() if world_size == 1 else model.module.parameters(), decay=0.9999)
    
    # Create output directory
    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, 'samples'), exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(args.output_dir, 'train.log')),
                logging.StreamHandler()
            ]
        )
        logging.info(f'Training with {world_size} GPU(s)')
        logging.info(f'Config: {args}')
    
    # Training loop
    global_step = 0
    for epoch in range(args.n_epochs):
        if world_size > 1:
            sampler.set_epoch(epoch)
        
        model.train()
        epoch_loss = 0.0
        
        pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{args.n_epochs}', disable=(rank != 0))
        for batch_idx, (x, _) in enumerate(pbar):
            x = x.to(device)
            
            # Sample random timesteps
            t = torch.randint(0, diffusion.num_timesteps, (x.shape[0],), device=device)
            
            # Calculate loss
            loss = diffusion.p_losses(model, x, t)
            
            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            # Update EMA
            ema.update(model.parameters() if world_size == 1 else model.module.parameters())
            
            epoch_loss += loss.item()
            global_step += 1
            
            if rank == 0:
                pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = epoch_loss / len(dataloader)
        
        if rank == 0:
            logging.info(f'Epoch {epoch+1}/{args.n_epochs}, Average Loss: {avg_loss:.6f}')
            
            # Generate samples
            if (epoch + 1) % args.sample_freq == 0:
                model.eval()
                
                # Store current params and load EMA params
                ema.store(model.parameters() if world_size == 1 else model.module.parameters())
                ema.copy_to(model.parameters() if world_size == 1 else model.module.parameters())
                
                samples = diffusion.p_sample_loop(
                    model if world_size == 1 else model.module,
                    (64, 3, 28, 28),
                    device
                )
                
                # Restore original params
                ema.restore(model.parameters() if world_size == 1 else model.module.parameters())
                
                # Save samples (convert from [-1, 1] to [0, 1])
                samples = (samples + 1) / 2
                samples = torch.clamp(samples, 0, 1)
                save_image(
                    samples,
                    os.path.join(args.output_dir, 'samples', f'epoch_{epoch+1:04d}.png'),
                    nrow=8
                )
            
            # Save checkpoint
            if (epoch + 1) % args.save_freq == 0:
                # Save full checkpoint
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict() if world_size == 1 else model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'ema_state_dict': ema.state_dict(),
                }
                torch.save(checkpoint, os.path.join(args.output_dir, f'checkpoint_{epoch+1}.pt'))
                
                # Save EMA weights only (for use as pretrained model in HSIVI)
                ema.store(model.parameters() if world_size == 1 else model.module.parameters())
                ema.copy_to(model.parameters() if world_size == 1 else model.module.parameters())
                
                ema_weights = model.state_dict() if world_size == 1 else model.module.state_dict()
                torch.save(ema_weights, os.path.join(args.output_dir, 'colored_mnist_ema.pt'))
                
                ema.restore(model.parameters() if world_size == 1 else model.module.parameters())
                
                logging.info(f'Saved checkpoint at epoch {epoch+1}')
    
    # Save final model
    if rank == 0:
        ema.store(model.parameters() if world_size == 1 else model.module.parameters())
        ema.copy_to(model.parameters() if world_size == 1 else model.module.parameters())
        
        final_weights = model.state_dict() if world_size == 1 else model.module.state_dict()
        
        # Save to pretrained_model directory
        os.makedirs('./pretrained_model', exist_ok=True)
        torch.save(final_weights, './pretrained_model/colored_mnist_ema.pt')
        logging.info('Saved final EMA model to ./pretrained_model/colored_mnist_ema.pt')
        
        ema.restore(model.parameters() if world_size == 1 else model.module.parameters())
    
    if world_size > 1:
        cleanup()


def main():
    parser = argparse.ArgumentParser(description='Train teacher DDPM on Colored MNIST')
    parser.add_argument('--n_gpus', type=int, default=1, help='Number of GPUs to use')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--n_epochs', type=int, default=200, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=2e-4, help='Learning rate')
    parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    parser.add_argument('--output_dir', type=str, default='./teacher_mnist_output', help='Output directory')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--sample_freq', type=int, default=10, help='Sample generation frequency (epochs)')
    parser.add_argument('--save_freq', type=int, default=20, help='Checkpoint save frequency (epochs)')
    parser.add_argument('--color_mode', type=str, default='random', choices=['random', 'fixed'],
                        help='Color mode: random (random colors) or fixed (class-based colors)')
    parser.add_argument('--master_port', type=int, default=29500, help='Port for distributed training')
    
    args = parser.parse_args()
    
    if args.n_gpus > 1:
        mp.spawn(train, args=(args.n_gpus, args), nprocs=args.n_gpus, join=True)
    else:
        train(0, 1, args)


if __name__ == '__main__':
    main()

