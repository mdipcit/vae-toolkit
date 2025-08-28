#!/usr/bin/env python3
"""
VAE model loading and usage example using VAE Toolkit.

This example demonstrates:
1. Loading Stable Diffusion VAE models
2. Encoding images to latent space
3. Decoding latents back to images
4. Complete VAE workflow with real images
"""

import sys
import os
from pathlib import Path
import torch
from PIL import Image
import numpy as np

# Add parent directory to path for development (remove in production)
sys.path.insert(0, str(Path(__file__).parent.parent))

from vae_toolkit import (
    VAELoader,
    load_and_preprocess_image,
    tensor_to_pil,
    list_available_models,
    get_model_config
)


def example_model_information():
    """Example: Display available models and configurations."""
    print("\n" + "="*50)
    print("Example 1: Model Information")
    print("="*50)
    
    # List available models
    models = list_available_models()
    print(f"✓ Available models: {models}")
    
    # Display configuration for each model
    for model_name in models:
        config = get_model_config(model_name)
        print(f"\n  {model_name}:")
        print(f"    Repository: {config['repo_id']}")
        print(f"    Subfolder: {config['subfolder']}")
        if 'description' in config:
            print(f"    Description: {config['description']}")
        if 'latent_channels' in config:
            print(f"    Latent channels: {config['latent_channels']}")


def example_device_selection():
    """Example: Automatic device selection."""
    print("\n" + "="*50)
    print("Example 2: Device Selection")
    print("="*50)
    
    # Check available devices
    print("✓ Checking available devices:")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA device count: {torch.cuda.device_count()}")
        print(f"  CUDA device name: {torch.cuda.get_device_name(0)}")
    
    if hasattr(torch.backends, 'mps'):
        print(f"  MPS available: {torch.backends.mps.is_available()}")
    
    # Get optimal device
    optimal_device = VAELoader.get_optimal_device("auto")
    print(f"\n✓ Optimal device selected: {optimal_device}")
    
    # Test manual device selection
    cpu_device = VAELoader.get_optimal_device("cpu")
    print(f"✓ Manual CPU selection: {cpu_device}")


def example_vae_loading_mock():
    """Example: VAE loading (using mock for demonstration)."""
    print("\n" + "="*50)
    print("Example 3: VAE Loading (Mock Demo)")
    print("="*50)
    
    print("Note: This example shows the loading API.")
    print("      Actual model loading requires:")
    print("      1. Valid Hugging Face token in environment")
    print("      2. Internet connection to download models")
    print("      3. Sufficient disk space and memory")
    
    # Show how to set token
    print("\n✓ Token setup instructions:")
    print("  export HF_TOKEN='your_huggingface_token'")
    print("  # or")
    print("  export HUGGING_FACE_HUB_TOKEN='your_huggingface_token'")
    
    # Show the loading code (won't actually run without token/models)
    print("\n✓ Loading code example:")
    print("""
    loader = VAELoader()
    vae, device = loader.load_sd_vae(
        model_name="sd14",  # or "sd15"
        device="auto",       # automatic device selection
        use_cache=True       # cache model for reuse
    )
    """)
    
    # Demonstrate caching behavior
    print("✓ Caching behavior:")
    print("  - First load downloads and caches the model")
    print("  - Subsequent loads use cached version (faster)")
    print("  - Use loader.clear_cache() to free memory")


def example_complete_workflow():
    """Example: Complete VAE workflow with synthetic data."""
    print("\n" + "="*50)
    print("Example 4: Complete VAE Workflow (Synthetic)")
    print("="*50)
    
    # Create synthetic "VAE" for demonstration
    class MockVAE:
        """Mock VAE for demonstration purposes."""
        
        class LatentDist:
            def __init__(self, latent):
                self.latent = latent
            
            def sample(self):
                return self.latent
        
        class DecoderOutput:
            def __init__(self, sample):
                self.sample = sample
        
        def encode(self, x):
            """Mock encode: reduce spatial dimensions by 8x."""
            batch, channels, height, width = x.shape
            latent = torch.randn(batch, 4, height // 8, width // 8)
            return self.LatentDist(latent)
        
        def decode(self, z):
            """Mock decode: increase spatial dimensions by 8x."""
            batch, channels, height, width = z.shape
            output = torch.randn(batch, 3, height * 8, width * 8)
            return self.DecoderOutput(output)
    
    # Create a sample image
    print("✓ Creating sample image...")
    sample_image = Image.new('RGB', (512, 512))
    # Add some patterns
    pixels = sample_image.load()
    for i in range(512):
        for j in range(512):
            pixels[i, j] = (
                (i * 255) // 512,  # Red gradient
                (j * 255) // 512,  # Green gradient
                128                 # Constant blue
            )
    
    # Save for visualization
    sample_path = Path("sample_gradient.png")
    sample_image.save(sample_path)
    print(f"  Saved sample image to: {sample_path}")
    
    try:
        # Preprocess the image
        print("\n✓ Preprocessing image...")
        image_tensor, original = load_and_preprocess_image(str(sample_path), target_size=512)
        print(f"  Input tensor shape: {image_tensor.shape}")
        print(f"  Value range: [{image_tensor.min():.3f}, {image_tensor.max():.3f}]")
        
        # Create mock VAE
        vae = MockVAE()
        device = torch.device("cpu")
        
        # Move to device
        image_tensor = image_tensor.to(device)
        
        # Encode to latent space
        print("\n✓ Encoding to latent space...")
        with torch.no_grad():
            latent_dist = vae.encode(image_tensor)
            latent = latent_dist.sample()
        
        print(f"  Latent shape: {latent.shape}")
        print(f"  Latent stats: mean={latent.mean():.3f}, std={latent.std():.3f}")
        
        # Optionally manipulate latent
        print("\n✓ Manipulating latent (scaling)...")
        latent_scaled = latent * 0.8  # Reduce magnitude
        
        # Decode back to image
        print("\n✓ Decoding from latent space...")
        with torch.no_grad():
            decoded_output = vae.decode(latent_scaled)
            decoded = decoded_output.sample
        
        print(f"  Decoded shape: {decoded.shape}")
        
        # Convert to PIL and save
        print("\n✓ Converting to image...")
        output_image = tensor_to_pil(decoded)
        output_path = Path("decoded_gradient.png")
        output_image.save(output_path)
        print(f"  Saved decoded image to: {output_path}")
        
        print("\n✓ Workflow completed successfully!")
        
    finally:
        # Cleanup
        for path in [sample_path, Path("decoded_gradient.png")]:
            if path.exists():
                path.unlink()


def example_batch_vae_processing():
    """Example: Batch processing with VAE."""
    print("\n" + "="*50)
    print("Example 5: Batch VAE Processing")
    print("="*50)
    
    # Create multiple sample images
    print("✓ Creating batch of images...")
    batch_size = 4
    images = []
    
    for i in range(batch_size):
        # Create images with different colors
        color = ['red', 'green', 'blue', 'yellow'][i]
        img = Image.new('RGB', (512, 512), color=color)
        images.append(img)
    
    print(f"  Created {batch_size} images")
    
    # Preprocess all images
    print("\n✓ Preprocessing batch...")
    tensors = []
    
    for i, img in enumerate(images):
        # Save temporarily
        temp_path = Path(f"temp_batch_{i}.png")
        img.save(temp_path)
        
        try:
            tensor, _ = load_and_preprocess_image(str(temp_path), target_size=512)
            tensors.append(tensor)
        finally:
            if temp_path.exists():
                temp_path.unlink()
    
    # Stack into batch
    batch_tensor = torch.cat(tensors, dim=0)
    print(f"  Batch tensor shape: {batch_tensor.shape}")
    
    print("\n✓ With real VAE, you would:")
    print("  1. Encode the entire batch at once")
    print("  2. Process latents in parallel")
    print("  3. Decode the batch together")
    print("  4. This is more efficient than processing one by one")
    
    print("\n✓ Example code:")
    print("""
    # Encode batch
    with torch.no_grad():
        latents = vae.encode(batch_tensor).latent_dist.sample()
    
    # Process latents (e.g., interpolation, manipulation)
    processed_latents = process_batch(latents)
    
    # Decode batch
    with torch.no_grad():
        decoded = vae.decode(processed_latents).sample
    
    # Convert each image
    for i in range(batch_size):
        image = tensor_to_pil(decoded[i:i+1])
        image.save(f"output_{i}.png")
    """)


def example_model_management():
    """Example: Model cache management."""
    print("\n" + "="*50)
    print("Example 6: Model Cache Management")
    print("="*50)
    
    # Create loader instance
    loader = VAELoader()
    print("✓ Created VAELoader instance")
    
    # Show cache is initially empty
    print(f"  Initial cache size: {len(loader._model_cache)}")
    
    print("\n✓ Cache management features:")
    print("  - Models are cached by (model_name, device) key")
    print("  - Reusing cached models is much faster")
    print("  - Clear cache to free GPU/CPU memory")
    
    print("\n✓ Example usage:")
    print("""
    # Load model (will be cached)
    vae1, device1 = loader.load_sd_vae("sd14", use_cache=True)
    
    # Load again (uses cache - fast!)
    vae2, device2 = loader.load_sd_vae("sd14", use_cache=True)
    assert vae1 is vae2  # Same object
    
    # Load without cache (always fresh)
    vae3, device3 = loader.load_sd_vae("sd14", use_cache=False)
    assert vae1 is not vae3  # Different object
    
    # Clear cache when done
    loader.clear_cache()
    """)
    
    # Demonstrate cache clearing
    loader._model_cache["test_key"] = "test_value"  # Add dummy entry
    print(f"\n  Cache size before clear: {len(loader._model_cache)}")
    
    loader.clear_cache()
    print(f"  Cache size after clear: {len(loader._model_cache)}")
    
    print("\n✓ Cache management demonstrated")


def main():
    """Run all examples."""
    print("\n" + "="*60)
    print(" VAE Toolkit - VAE Loading Examples")
    print("="*60)
    
    # Check for token
    has_token = bool(os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN"))
    if not has_token:
        print("\n⚠️  Warning: No Hugging Face token found in environment")
        print("   Set HF_TOKEN or HUGGING_FACE_HUB_TOKEN to load real models")
        print("   Running in demonstration mode with mock data")
    
    examples = [
        example_model_information,
        example_device_selection,
        example_vae_loading_mock,
        example_complete_workflow,
        example_batch_vae_processing,
        example_model_management
    ]
    
    for example in examples:
        try:
            example()
        except Exception as e:
            print(f"\n✗ Example failed with error: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*60)
    print(" All examples completed!")
    print("="*60)
    print("\nFor real VAE usage, ensure you have:")
    print("  1. Set HF_TOKEN environment variable")
    print("  2. Installed all dependencies: pip install vae-toolkit")
    print("  3. Sufficient GPU memory for model loading")


if __name__ == "__main__":
    main()