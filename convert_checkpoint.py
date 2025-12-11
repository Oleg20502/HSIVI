"""
Convert a full training checkpoint to the format expected by HSIVI.

HSIVI expects the pretrained_model to be a state_dict containing just the UNet weights.
This script extracts the UNet weights from various checkpoint formats.

Usage:
    python convert_checkpoint.py --input checkpoint.pt --output pretrained_model/colored_mnist_ema.pt

Supported input formats:
    1. Full checkpoint with 'model_state_dict' key
    2. Full checkpoint with 'ema_state_dict' key (will use EMA weights)
    3. Full checkpoint with 'state_dict' key
    4. Direct state_dict (already in correct format)
"""

import argparse
import torch


def convert_checkpoint(input_path, output_path, use_ema=True):
    """
    Convert a checkpoint to HSIVI-compatible format.
    
    Args:
        input_path: Path to input checkpoint
        output_path: Path to save converted weights
        use_ema: If True, prefer EMA weights when available
    """
    print(f"Loading checkpoint from {input_path}")
    checkpoint = torch.load(input_path, map_location='cpu')
    
    # Determine the format and extract weights
    if isinstance(checkpoint, dict):
        print(f"Checkpoint keys: {list(checkpoint.keys())}")
        
        # Try different common formats
        if use_ema and 'ema_state_dict' in checkpoint:
            # Extract EMA shadow params
            ema_state = checkpoint['ema_state_dict']
            if 'shadow_params' in ema_state:
                print("Found EMA shadow_params - need model architecture to map")
                print("Please use 'model_state_dict' or provide direct state_dict")
                # For EMA with shadow_params, we need the model to map params
                if 'model_state_dict' in checkpoint:
                    weights = checkpoint['model_state_dict']
                    print("Using model_state_dict instead")
                else:
                    raise ValueError("Cannot extract weights from shadow_params without model")
            else:
                weights = ema_state
                print("Using ema_state_dict")
        elif 'model_state_dict' in checkpoint:
            weights = checkpoint['model_state_dict']
            print("Using model_state_dict")
        elif 'state_dict' in checkpoint:
            weights = checkpoint['state_dict']
            print("Using state_dict")
        elif 'model' in checkpoint:
            weights = checkpoint['model']
            print("Using model")
        else:
            # Assume it's already a state_dict
            # Check if keys look like model parameters
            sample_key = list(checkpoint.keys())[0] if checkpoint else ""
            if any(x in sample_key for x in ['weight', 'bias', 'conv', 'norm', 'embed']):
                weights = checkpoint
                print("Checkpoint appears to be a direct state_dict")
            else:
                raise ValueError(f"Unknown checkpoint format. Keys: {list(checkpoint.keys())}")
    else:
        raise ValueError(f"Expected dict, got {type(checkpoint)}")
    
    # Remove any 'module.' prefix (from DDP)
    new_weights = {}
    for k, v in weights.items():
        if k.startswith('module.'):
            new_weights[k[7:]] = v
        else:
            new_weights[k] = v
    weights = new_weights
    
    # Remove any extra keys that aren't part of the UNet
    # (like 'log_scaled_gamma' from SpeedDDPM)
    unet_weights = {}
    for k, v in weights.items():
        if 'log_scaled_gamma' not in k:
            unet_weights[k] = v
    
    print(f"Extracted {len(unet_weights)} parameters")
    print(f"Sample keys: {list(unet_weights.keys())[:5]}")
    
    # Save
    torch.save(unet_weights, output_path)
    print(f"Saved converted weights to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Convert checkpoint to HSIVI format')
    parser.add_argument('--input', '-i', required=True, help='Input checkpoint path')
    parser.add_argument('--output', '-o', required=True, help='Output path for converted weights')
    parser.add_argument('--no-ema', action='store_true', help='Do not use EMA weights even if available')
    
    args = parser.parse_args()
    convert_checkpoint(args.input, args.output, use_ema=not args.no_ema)


if __name__ == '__main__':
    main()

