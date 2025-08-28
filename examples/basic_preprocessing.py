#!/usr/bin/env python3
"""
Basic image preprocessing example using VAE Toolkit.

This example demonstrates:
1. Loading and preprocessing images for VAE encoding
2. Converting between tensors and PIL images
3. Using the ImageProcessor class for batch processing
"""

import sys
from pathlib import Path
import torch
from PIL import Image
import numpy as np

# Add parent directory to path for development (remove in production)
sys.path.insert(0, str(Path(__file__).parent.parent))

from vae_toolkit import (
    load_and_preprocess_image,
    tensor_to_pil,
    pil_to_tensor,
    ImageProcessor,
    ImageProcessingError
)


def example_single_image_processing():
    """Example: Process a single image."""
    print("\n" + "="*50)
    print("Example 1: Single Image Processing")
    print("="*50)
    
    # Create a sample image for demonstration
    sample_image = Image.new('RGB', (512, 512), color='blue')
    sample_path = Path("sample_image.png")
    sample_image.save(sample_path)
    
    try:
        # Load and preprocess the image
        tensor, original = load_and_preprocess_image(str(sample_path), target_size=512)
        
        print(f"✓ Loaded image from: {sample_path}")
        print(f"  Original size: {original.size}")
        print(f"  Tensor shape: {tensor.shape}")
        print(f"  Tensor dtype: {tensor.dtype}")
        print(f"  Value range: [{tensor.min():.3f}, {tensor.max():.3f}]")
        
        # Convert back to PIL
        reconstructed = tensor_to_pil(tensor)
        print(f"✓ Converted tensor back to PIL image")
        print(f"  Reconstructed size: {reconstructed.size}")
        
        # Save the reconstructed image
        reconstructed.save("reconstructed_image.png")
        print(f"✓ Saved reconstructed image to: reconstructed_image.png")
        
    except ImageProcessingError as e:
        print(f"✗ Error processing image: {e}")
    finally:
        # Cleanup
        if sample_path.exists():
            sample_path.unlink()
        if Path("reconstructed_image.png").exists():
            Path("reconstructed_image.png").unlink()


def example_tensor_conversions():
    """Example: Convert between PIL images and tensors."""
    print("\n" + "="*50)
    print("Example 2: Tensor Conversions")
    print("="*50)
    
    # Create a sample image with gradient
    width, height = 256, 256
    gradient = np.zeros((height, width, 3), dtype=np.uint8)
    for i in range(height):
        gradient[i, :, 0] = int(255 * i / height)  # Red gradient
        gradient[:, i, 1] = int(255 * i / width)   # Green gradient
    gradient[:, :, 2] = 128  # Constant blue
    
    pil_image = Image.fromarray(gradient)
    print(f"✓ Created gradient image: {pil_image.size}")
    
    # Convert PIL to tensor with normalization
    tensor_normalized = pil_to_tensor(pil_image, normalize=True)
    print(f"✓ PIL → Tensor (normalized)")
    print(f"  Shape: {tensor_normalized.shape}")
    print(f"  Range: [{tensor_normalized.min():.3f}, {tensor_normalized.max():.3f}]")
    
    # Convert PIL to tensor without normalization
    tensor_raw = pil_to_tensor(pil_image, normalize=False)
    print(f"✓ PIL → Tensor (raw)")
    print(f"  Shape: {tensor_raw.shape}")
    print(f"  Range: [{tensor_raw.min():.3f}, {tensor_raw.max():.3f}]")
    
    # Convert with resizing
    tensor_resized = pil_to_tensor(pil_image, target_size=128, normalize=True)
    print(f"✓ PIL → Tensor (resized to 128x128)")
    print(f"  Shape: {tensor_resized.shape}")
    
    # Round-trip conversion
    tensor_batch = tensor_normalized.unsqueeze(0)  # Add batch dimension
    reconstructed = tensor_to_pil(tensor_batch)
    print(f"✓ Round-trip conversion successful")
    print(f"  Original size: {pil_image.size}")
    print(f"  Reconstructed size: {reconstructed.size}")


def example_batch_processing():
    """Example: Process multiple images with ImageProcessor."""
    print("\n" + "="*50)
    print("Example 3: Batch Processing with ImageProcessor")
    print("="*50)
    
    # Create ImageProcessor with custom settings
    processor = ImageProcessor(
        target_size=256,
        normalize_mean=(0.485, 0.456, 0.406),  # ImageNet normalization
        normalize_std=(0.229, 0.224, 0.225)
    )
    
    print(f"✓ Created ImageProcessor")
    print(f"  Target size: {processor.target_size}")
    print(f"  Normalization: mean={processor.normalize_mean}, std={processor.normalize_std}")
    
    # Create sample images with different properties
    images = [
        Image.new('RGB', (512, 512), color='red'),
        Image.new('RGB', (256, 256), color='green'),
        Image.new('L', (128, 128), color=128),  # Grayscale
    ]
    
    print(f"\n✓ Processing {len(images)} images:")
    
    for i, img in enumerate(images):
        # Process each image
        tensor = processor.preprocess_pil(img)
        
        mode = "Grayscale" if img.mode == 'L' else img.mode
        print(f"  Image {i+1}: {img.size} {mode} → Tensor {tuple(tensor.shape)}")
        
        # All outputs should have the same shape
        assert tensor.shape == (1, 3, 256, 256), f"Unexpected shape: {tensor.shape}"
    
    print("\n✓ All images processed to consistent format")


def example_error_handling():
    """Example: Proper error handling."""
    print("\n" + "="*50)
    print("Example 4: Error Handling")
    print("="*50)
    
    # Try to load non-existent file
    try:
        load_and_preprocess_image("non_existent_file.jpg")
    except ImageProcessingError as e:
        print(f"✓ Caught expected error for non-existent file:")
        print(f"  {e}")
    
    # Try to convert invalid tensor
    try:
        invalid_tensor = torch.randn(2, 3, 256, 256)  # Batch size > 1
        tensor_to_pil(invalid_tensor)
    except ImageProcessingError as e:
        print(f"✓ Caught expected error for invalid tensor:")
        print(f"  {e}")
    
    # Try with wrong image size
    wrong_size_image = Image.new('RGB', (100, 100))
    temp_path = Path("wrong_size.png")
    wrong_size_image.save(temp_path)
    
    try:
        load_and_preprocess_image(str(temp_path), target_size=512)
    except ImageProcessingError as e:
        print(f"✓ Caught expected error for wrong image size:")
        print(f"  {e}")
    finally:
        if temp_path.exists():
            temp_path.unlink()
    
    print("\n✓ Error handling working correctly")


def example_custom_preprocessing():
    """Example: Custom preprocessing pipeline."""
    print("\n" + "="*50)
    print("Example 5: Custom Preprocessing Pipeline")
    print("="*50)
    
    # Use the default processors
    from vae_toolkit import DEFAULT_PROCESSOR, SD_PROCESSOR
    
    print("Available default processors:")
    print(f"  DEFAULT_PROCESSOR: size={DEFAULT_PROCESSOR.target_size}")
    print(f"  SD_PROCESSOR: size={SD_PROCESSOR.target_size}")
    
    # Create custom processor for specific use case
    custom_processor = ImageProcessor(
        target_size=768,  # Larger size for high-resolution
        normalize_mean=(0.5, 0.5, 0.5),
        normalize_std=(0.5, 0.5, 0.5)
    )
    
    # Create a test image
    test_image = Image.new('RGB', (1024, 1024), color='purple')
    
    # Process with different processors
    default_tensor = DEFAULT_PROCESSOR.preprocess_pil(test_image)
    sd_tensor = SD_PROCESSOR.preprocess_pil(test_image)
    custom_tensor = custom_processor.preprocess_pil(test_image)
    
    print(f"\nProcessing results:")
    print(f"  Default: {tuple(default_tensor.shape)}")
    print(f"  SD: {tuple(sd_tensor.shape)}")
    print(f"  Custom: {tuple(custom_tensor.shape)}")
    
    print("\n✓ Custom preprocessing pipeline configured")


def main():
    """Run all examples."""
    print("\n" + "="*60)
    print(" VAE Toolkit - Image Preprocessing Examples")
    print("="*60)
    
    examples = [
        example_single_image_processing,
        example_tensor_conversions,
        example_batch_processing,
        example_error_handling,
        example_custom_preprocessing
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


if __name__ == "__main__":
    main()