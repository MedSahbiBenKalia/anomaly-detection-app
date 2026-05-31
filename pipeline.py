import os
import cv2
import json
import torch
import torch.nn as nn
import numpy as np
import timm
import segmentation_models_pytorch as smp
from pathlib import Path

# Config
NUM_SEG_CLASSES  = 33
SEG_INPUT_SIZE   = (1024, 512)
PADDING_PX       = 20
MIN_CROP_AREA    = 200
IMG_SIZE         = 224
CLAHE_CLIP       = 2.0
CLAHE_GRID       = (8, 8)
BACKBONE         = 'efficientnet_b3'
NUM_CLS_CLASSES  = 5
DROP_RATE        = 0.3
DROP_PATH_RATE   = 0.2
HEAD_HIDDEN_DIM  = 512
CLS_THRESHOLD    = 0.5
DEVICE           = 'cuda' if torch.cuda.is_available() else 'cpu'

DISEASE_ID_TO_NAME = {
    0: 'Impacted', 
    1: 'Caries', 
    2: 'Periapical Lesion', 
    3: 'Deep Caries',
    4: 'Normal'
}

BBOX_COLORS = {
    'Impacted'          : (0,   165, 255),   # Orange
    'Caries'            : (0,   255,   0),   # Green
    'Periapical Lesion' : (255,   0,   0),   # Blue
    'Deep Caries'       : (0,     0, 255),   # Red
}

# Convert standard 1-32 indices to FDI Notation
UNIVERSAL_TO_FDI = {
    1: 18, 2: 17, 3: 16, 4: 15, 5: 14, 6: 13, 7: 12, 8: 11,       # Upper Right
    9: 21, 10: 22, 11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28,  # Upper Left
    17: 38, 18: 37, 19: 36, 20: 35, 21: 34, 22: 33, 23: 32, 24: 31, # Lower Left
    25: 41, 26: 42, 27: 43, 28: 44, 29: 45, 30: 46, 31: 47, 32: 48  # Lower Right
}

class DentalEfficientNet(nn.Module):
    def __init__(self, backbone: str, num_classes: int, drop_rate: float,
                 drop_path_rate: float, head_hidden_dim: int, pretrained: bool = False):
        super().__init__()
        self.backbone = timm.create_model(
            backbone,
            pretrained       = pretrained,
            num_classes      = 0,
            drop_rate        = drop_rate,
            drop_path_rate   = drop_path_rate,
        )
        fd = self.backbone.num_features

        self.head = nn.Sequential(
            nn.LayerNorm(fd),
            nn.Dropout(drop_rate),
            nn.Linear(fd, head_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(head_hidden_dim),
            nn.Dropout(drop_rate * 0.5),
            nn.Linear(head_hidden_dim, num_classes),
        )

        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def get_padded_bbox_cleaned(mask_bin: np.ndarray, img_shape: tuple, pad_px: int):
    H, W = img_shape
    mask_u8 = (mask_bin * 255).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)

    if n <= 1:
        return None, mask_bin

    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    clean   = (labels == largest).astype(np.uint8)

    ys, xs = np.where(clean > 0)
    if len(ys) == 0:
        return None, clean

    y1 = max(0, ys.min() - pad_px)
    y2 = min(H, ys.max() + pad_px)
    x1 = max(0, xs.min() - pad_px)
    x2 = min(W, xs.max() + pad_px)

    return [x1, y1, x2 - x1, y2 - y1], clean


class DentalPipeline:
    def __init__(self, seg_model_path='models/best_resnet34.pth', cls_model_path='models/dental_best.pt'):
        self.seg_model_path = seg_model_path
        self.cls_model_path = cls_model_path
        self.clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
        self.seg_model = None
        self.cls_model = None

    def load_models(self):
        print("Loading Segmentation Model...")
        self.seg_model = smp.Unet(
            encoder_name   = 'resnet34',
            encoder_weights= None,
            in_channels    = 1,
            classes        = NUM_SEG_CLASSES,
        )
        if os.path.exists(self.seg_model_path):
            self.seg_model.load_state_dict(torch.load(self.seg_model_path, map_location=DEVICE))
        self.seg_model.to(DEVICE)
        self.seg_model.eval()

        print("Loading Classification Model...")
        self.cls_model = DentalEfficientNet(
            backbone        = BACKBONE,
            num_classes     = NUM_CLS_CLASSES,
            drop_rate       = DROP_RATE,
            drop_path_rate  = DROP_PATH_RATE,
            head_hidden_dim = HEAD_HIDDEN_DIM,
            pretrained      = False,
        )
        if os.path.exists(self.cls_model_path):
            checkpoint = torch.load(self.cls_model_path, map_location=DEVICE, weights_only=False)
            state_dict = checkpoint.get("model_state", checkpoint)
            corrected_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            self.cls_model.load_state_dict(corrected_state_dict, strict=True)
        self.cls_model.to(DEVICE)
        self.cls_model.eval()
        print("Models loaded successfully.")

    def run_segmentation(self, image_gray: np.ndarray):
        H, W = image_gray.shape
        resized = cv2.resize(image_gray, SEG_INPUT_SIZE)
        t = torch.tensor(resized, dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 255.0
        t = (t - 0.5) / 0.5
        t = t.to(DEVICE)
        with torch.no_grad():
            out = self.seg_model(t)
        small_mask = torch.argmax(out, dim=1)[0].cpu().numpy().astype(np.uint8)
        return cv2.resize(small_mask, (W, H), interpolation=cv2.INTER_NEAREST)

    def extract_crops(self, pred_mask: np.ndarray, orig_H: int, orig_W: int):
        valid_teeth = {}
        for tooth_id in range(1, 33):
            raw_mask = (pred_mask == tooth_id).astype(np.uint8)
            if raw_mask.sum() == 0:
                continue
            bbox, clean_mask = get_padded_bbox_cleaned(raw_mask, (orig_H, orig_W), PADDING_PX)
            if bbox is None or clean_mask.sum() < MIN_CROP_AREA:
                continue
            valid_teeth[tooth_id] = {'bbox': bbox, 'mask': clean_mask}
        return valid_teeth

    def create_rgb_composite(self, crop_gray: np.ndarray, mask_crop: np.ndarray) -> tuple:
        # Full size unresized ch3 for the dashboard
        ch1_full = self.clahe.apply(crop_gray)
        mask_full_bin = (mask_crop > 0).astype(np.uint8)
        ch3_full = np.where(
            mask_full_bin > 0,
            ch1_full,
            (ch1_full * 0.2).astype(np.uint8)
        ).astype(np.uint8)

        # 2. Resize FIRST (Saves compute on CLAHE and matrix math)
        # Image uses standard linear interpolation
        img_resized = cv2.resize(crop_gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        # Mask MUST use nearest neighbor to stay perfectly binary
        mask_resized = cv2.resize(mask_crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

        # 3. Apply Logic
        ch1 = self.clahe.apply(img_resized)
        mask_bin = (mask_resized > 0).astype(np.uint8)
        ch2 = mask_bin * 255
        ch3 = np.where(
            mask_bin > 0,
            ch1,
            (ch1 * 0.2).astype(np.uint8)
        ).astype(np.uint8)

        return np.stack([ch1, ch2, ch3], axis=-1), ch3_full

    def classify_crop(self, composite_rgb: np.ndarray):
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img  = composite_rgb.astype(np.float32) / 255.0
        img  = (img - mean) / std
        t    = torch.tensor(img).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            logits = self.cls_model(t)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        best_idx  = int(np.argmax(probs))
        best_conf = float(probs[best_idx])

        if best_conf < CLS_THRESHOLD:
            return 'Normal', probs
        return DISEASE_ID_TO_NAME[best_idx], probs

    def process_image(self, image_path: str, output_dir: str):
        # 1. Load image
        image_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image_gray is None:
            raise ValueError(f"Could not load image at {image_path}")

        orig_H, orig_W = image_gray.shape
        os.makedirs(output_dir, exist_ok=True)
        
        # Save original 
        cv2.imwrite(os.path.join(output_dir, 'original.jpg'), image_gray)

        # 2. Segment
        pred_mask = self.run_segmentation(image_gray)
        
        # Save overlay mask on top of original using alpha blending where mask is predicted
        mask_viz = cv2.applyColorMap((pred_mask * 8).astype(np.uint8), cv2.COLORMAP_JET)
        image_color = cv2.cvtColor(image_gray, cv2.COLOR_GRAY2BGR)
        overlay = image_color.copy()
        mask_indices = pred_mask > 0
        overlay[mask_indices] = cv2.addWeighted(image_color, 0.5, mask_viz, 0.5, 0)[mask_indices]
        cv2.imwrite(os.path.join(output_dir, 'segmentation_mask.jpg'), overlay)

        # 3. Crops & Classify
        crops_dir = os.path.join(output_dir, 'crops')
        rgb_dir = os.path.join(output_dir, 'rgb_preps')
        os.makedirs(crops_dir, exist_ok=True)
        os.makedirs(rgb_dir, exist_ok=True)

        valid_teeth = self.extract_crops(pred_mask, orig_H, orig_W)
        
        results = []
        final_img_bgr = cv2.cvtColor(image_gray, cv2.COLOR_GRAY2BGR)

        for tooth_id, td in valid_teeth.items():
            x, y, w, h = td['bbox']
            crop_gray   = image_gray[y:y+h, x:x+w]
            mask_crop   = td['mask'][y:y+h, x:x+w]
            
            # Save raw crops
            cv2.imwrite(os.path.join(crops_dir, f'tooth_{tooth_id}_gray.jpg'), crop_gray)
            cv2.imwrite(os.path.join(crops_dir, f'tooth_{tooth_id}_mask.jpg'), (mask_crop*255).astype(np.uint8))

            # 4. RGB Prep
            composite_rgb, ch3_img = self.create_rgb_composite(crop_gray, mask_crop)
            cv2.imwrite(os.path.join(rgb_dir, f'tooth_{tooth_id}_rgb.jpg'), cv2.cvtColor(composite_rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(crops_dir, f'tooth_{tooth_id}_ch3.jpg'), ch3_img)

            # 5. Classify
            pred_name, probs = self.classify_crop(composite_rgb)
            conf = float(np.max(probs))
            
            results.append({
                'tooth_id': int(tooth_id),
                'fdi_number': UNIVERSAL_TO_FDI.get(int(tooth_id), "Unknown"),
                'bbox': [int(c) for c in td['bbox']],
                'disease': pred_name,
                'confidence': conf
            })

            # Draw bbox on final output for anomalies
            if pred_name != 'Normal':
                color = BBOX_COLORS.get(pred_name, (200, 200, 200))
                self.draw_bbox(final_img_bgr, td['bbox'], color, label=f"{pred_name} {conf:.2f}")

        # Save final output
        cv2.imwrite(os.path.join(output_dir, 'final_output.jpg'), final_img_bgr)

        # Save JSON
        with open(os.path.join(output_dir, 'results.json'), 'w') as f:
            json.dump({'teeth': results}, f, indent=4)

        return results

    def draw_bbox(self, img_bgr, bbox, color, label=None):
        x, y, w, h = bbox
        thickness = 3
        cv2.rectangle(img_bgr, (x, y), (x + w, y + h), color, thickness)
        if label:
            font_scale = max(0.7, min(1.2, w / 150))
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
            ty = max(y - 4, th + 2)
            cv2.rectangle(img_bgr, (x, ty - th - 2), (x + tw + 2, ty + 2), color, -1)
            cv2.putText(img_bgr, label, (x + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
