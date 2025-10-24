# CGNet: Enhanced UNet with GCE Blocks and Perceptual Loss

A PyTorch implementation of CGNet, an improved UNet architecture integrating Gated Contextual Expansion (GCE) blocks, residual connections, and perceptual loss for image restoration tasks.

## Model Architecture

### Core Components
- **Encoder**: 3 convolutional blocks with channel progression 3→32→64→128, using MaxPool2d for downsampling
- **GCE Block**: Multi-scale feature extraction module with 3 parallel convolution branches (dilation rates 1, 2, 4) followed by 1x1 convolution fusion
- **Decoder**: 3 transposed convolution upsampling blocks (256→128→64→32) with skip connections from encoder
- **Residual Connections**: Element-wise addition of decoder features with corresponding encoder features (e1/e2/e3) + final residual connection with input
- **Output Layer**: 1x1 convolution mapping 32 channels to 3-channel output

### Key Features
- **GCE Block**: Captures multi-scale context via different dilation rates to expand receptive field
- **Hybrid Skip Connections**: Combines concatenation (feature fusion) and addition (residual learning)
- **Perceptual Loss**: Uses VGG16 features (relu2_2 layer) to optimize high-level visual similarity
- **PSNR Calculation**: Built-in metric for quantitative evaluation of restoration quality

## Loss Functions
- **Perceptual Loss**: MSELoss between VGG16 features of output and target (preserves semantic similarity)
- **Implicit L1/L2 Loss**: Combined with residual learning structure for pixel-level accuracy

## Application Scenarios
Suitable for image denoising, super-resolution, and other restoration tasks requiring both pixel-level precision and perceptual quality. Input/output are 3-channel (RGB) images.

## Implementation Details
- Convolutional blocks: 2×3x3 conv + ReLU activation
- Upsampling: Transposed convolution with stride=2
- Pretrained VGG16 (frozen) for perceptual loss computation
- Final residual connection (output + input) to learn residual noise pattern
