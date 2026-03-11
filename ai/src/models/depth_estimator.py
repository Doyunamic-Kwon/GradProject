import cv2
import torch
import numpy as np
from PIL import Image
from transformers import pipeline
import logging

class DepthEstimator:
    def __init__(self, model_name="depth-anything/Depth-Anything-V2-Small-hf", device=None):
        if device is None:
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            self.device = device
            
        logging.info(f"DepthEstimator using device: {self.device}")
        self.pipe = pipeline(task="depth-estimation", model=model_name, device=self.device)
        
    def estimate(self, frame):
        """
        frame: numpy array (BGR format from cv2)
        returns: (H, W) numpy array of depth values
        """
        color_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(color_frame)
        
        depth_map = self.pipe(pil_img)["depth"]
        return np.array(depth_map)
