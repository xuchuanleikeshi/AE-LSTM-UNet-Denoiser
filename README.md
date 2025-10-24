# UNet Image Denoising Model Implementation

A PyTorch-based implementation of the UNet architecture for image denoising, focused on learning the mapping from noisy images to clean images through an encoder-decoder structure.

## Model Features
- Adopts the classic UNet architecture, consisting of three parts: encoder, bottleneck, and decoder
- Encoder gradually extracts image features and reduces spatial dimensions through convolutional blocks and max pooling
- Decoder uses transposed convolution for upsampling and concatenates features with corresponding encoder layers (skip connections)
- Convolutional blocks comprise two 3x3 convolutions + ReLU activations, effectively capturing local features

## Application Scenarios
Suitable for computer vision tasks such as natural image denoising, low-light image enhancement, and compression noise removal. Both input and output are 3-channel images (e.g., RGB format).

## Model Structure
- Encoder: 3 convolutional blocks with channel progression 3→64→128→256
- Bottleneck: 512-channel convolutional block, serving as the deepest feature extraction layer
- Decoder: 3 convolutional blocks that gradually restore image dimensions via transposed convolution, with channel progression 512→256→128→64
- Output layer: 1x1 convolution maps features back to 3-channel images

Network depth, channel counts, or activation functions can be adjusted according to specific needs to further optimize denoising performance.

（注：上述内容未包含任何转义符号，完全符合GitHub README的Markdown格式规范，可直接使用）
