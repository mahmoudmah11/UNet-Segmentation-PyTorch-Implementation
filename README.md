UNet Image Segmentation Model

Overview  
This repository contains an implementation of the basic UNet architecture for image segmentation using PyTorch.

File Structure

- unet1.py  
  Implements the UNet model architecture.

- trainer.py  
  Manages the training loop, validation, and model saving.

- linkall.ipynb  
  Jupyter notebook to bring all components together: data loading, model setup, training, and evaluation.

Features

- Built with PyTorch.  
- Designed to capture both fine and coarse image details.  
- Clean, modular code structure for easier maintenance and understanding.

Usage

To run the project, you can either:

- Use the linkall.ipynb notebook to execute all steps interactively: loading data, initializing the model, training, and testing.

OR

- Run the scripts separately:
  1. Train the model by running trainer.py after setting your parameters.
  2. Use unet1.py to import and initialize the UNet model in your own scripts.

Make sure you have all dependencies installed, mainly PyTorch.
