# reid.py

import torch
import torchreid
import cv2
import numpy as np


class OSNetReID:
    def __init__(self,
                 model_name="osnet_x0_25",
                 device="cuda"):

        self.device = device if torch.cuda.is_available() else "cpu"

        self.model = torchreid.models.build_model(
            name=model_name,
            num_classes=1000,
            pretrained=True
        )

        self.model.eval()
        self.model.to(self.device)

    # ---------------------------------------------

    def _preprocess(self, crop):
        """
        Input:
            crop (BGR image from OpenCV)

        Output:
            torch tensor [1, 3, 256, 128]
        """
        crop = cv2.resize(crop, (128, 256))
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop = crop.astype(np.float32) / 255.0
        crop = crop.transpose(2, 0, 1)

        tensor = torch.tensor(crop).unsqueeze(0)
        return tensor.to(self.device)

    # ---------------------------------------------

    def extract_embedding(self, frame, bbox):
        """
        Parameters:
            frame: full image
            bbox: [x1, y1, x2, y2]

        Returns:
            embedding: numpy array (1D)
        """
        x1, y1, x2, y2 = map(int, bbox)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        tensor = self._preprocess(crop)

        with torch.no_grad():
            feat = self.model(tensor)

        embedding = feat.cpu().numpy().flatten()
        return embedding

    # ---------------------------------------------

    @staticmethod
    def cosine_similarity(emb1, emb2):
        if emb1 is None or emb2 is None:
            return 0.0

        emb1 = emb1 / np.linalg.norm(emb1)
        emb2 = emb2 / np.linalg.norm(emb2)

        return float(np.dot(emb1, emb2))
