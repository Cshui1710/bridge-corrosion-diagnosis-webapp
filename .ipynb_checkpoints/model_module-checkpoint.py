import os
from PIL import Image
from torch.utils.data import Dataset
import numpy as np

color_to_class = {
    (0, 0, 0): 0,               # 背景
    (128, 0, 0): 1,             # Severe
    (0, 128, 0): 2,             # Poor
    (128, 128, 0): 3            # Fair
}
class_to_color = {v: k for k, v in color_to_class.items()}


class InferenceDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.image_files = sorted([
            f for f in os.listdir(image_dir)
            if os.path.isfile(os.path.join(image_dir, f)) and f.endswith(('.jpg', '.png'))
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        image_tensor = self.transform(image) if self.transform else transforms.ToTensor()(image)
        return image_tensor, img_name, image  # tensor, filename, original PIL

def decode_mask(mask):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, color in class_to_color.items():
        color_mask[mask == class_id] = color
    return color_mask


def _edge_map(mask: np.ndarray) -> np.ndarray:
    """
    クラス境界（非背景を優先）を1pxのboolマップで返す
    """
    m = mask.astype(np.uint8)
    h, w = m.shape
    edges = np.zeros((h, w), dtype=bool)

    up = np.zeros_like(m);   up[1:, :]  = m[:-1, :]
    dn = np.zeros_like(m);   dn[:-1, :] = m[1:,  :]
    lf = np.zeros_like(m);   lf[:, 1:]  = m[:, :-1]
    rt = np.zeros_like(m);   rt[:, :-1] = m[:, 1:]

    # クラスが違い、かつ どちらかが非背景(>0)なら境界
    edges |= ((m != up) & ((m > 0) | (up > 0)))
    edges |= ((m != dn) & ((m > 0) | (dn > 0)))
    edges |= ((m != lf) & ((m > 0) | (lf > 0)))
    edges |= ((m != rt) & ((m > 0) | (rt > 0)))
    return edges

def _dilate_bool(b: np.ndarray, radius: int) -> np.ndarray:
    """
    依存ライブラリなしの簡易膨張。radius=0で1px、1で~3x3相当。
    """
    if radius <= 0:
        return b
    h, w = b.shape
    out = b.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            src_y = slice(max(0, dy), h + min(0, dy))
            dst_y = slice(max(0, -dy), h - max(0, dy))
            src_x = slice(max(0, dx), w + min(0, dx))
            dst_x = slice(max(0, -dx), w - max(0, dx))
            tmp = np.zeros_like(b)
            tmp[dst_y, dst_x] = b[src_y, src_x]
            out |= tmp
    return out

def overlay_mask(
    image, mask, mode=None, alpha=0.4,
    draw_outline=False, outline_color=(255, 255, 255), outline_width=1
):
    """
    image: PIL.Image (RGB)
    mask : np.ndarray (H, W) 0~3 （0=背景）
    mode : "add" | "multiply" | None  # None→通常の線形合成
    alpha: 0~1  ブレンド強さ
    draw_outline: Trueで輪郭を白線で上書き
    outline_color: (R,G,B)
    outline_width: 1,2,...  太さ（1=1px）
    """
    img = np.asarray(image.convert("RGB"), dtype=np.float32)  # (H,W,3)

    # 既存のカラーマスク生成（decode_maskは既存のまま利用）
    color_img = np.asarray(Image.fromarray(decode_mask(mask)).convert("RGB"),
                           dtype=np.float32)

    w_map = (mask > 0).astype(np.float32)[..., None] * float(alpha)

    if mode is None:
        out = img * (1.0 - w_map) + color_img * w_map
    elif mode == "add":
        out = np.clip(img + color_img * w_map, 0, 255)
    elif mode == "multiply":
        mul = (img/255.0) * (color_img/255.0) * 255.0
        out = img * (1.0 - w_map) + mul * w_map
    else:
        out = img * (1.0 - w_map) + color_img * w_map

    # --- 輪郭を重ねる（最後に上書き）---
    if draw_outline:
        edges = _edge_map(mask)
        edges = _dilate_bool(edges, max(0, int(outline_width) - 1))
        rr = edges
        out[rr] = np.array(outline_color, dtype=np.float32)

    return Image.fromarray(out.clip(0, 255).astype(np.uint8))



# --- 追加/差し替え（model_module.py） ---


def compute_wds(mask, class_weights=[1, 2, 3]):
    """背景補正なし"""
    mask = mask.astype(np.uint8)
    total_pixels = mask.size
    ratios = [ (mask == cls_id).sum() / total_pixels for cls_id in range(1, 4) ]
    return sum(w * r for w, r in zip(class_weights, ratios))

def compute_wds_with_background_correction(mask, class_weights=[1, 2, 3], alpha=0.5):
    """背景補正あり"""
    mask = mask.astype(np.uint8)
    total_pixels = mask.size
    background_ratio = (mask == 0).sum() / total_pixels
    ratios = [ (mask == cls_id).sum() / total_pixels for cls_id in range(1, 4) ]
    base_wds = sum(w * r for w, r in zip(class_weights, ratios))
    correction = 1 + alpha * (1 - background_ratio)
    return base_wds * correction

def compute_wds_score(mask, use_background_correction=True, class_weights=[1, 2, 3], alpha=0.5):
    """切り替え用の統一入口"""
    return (compute_wds_with_background_correction(mask, class_weights, alpha)
            if use_background_correction else
            compute_wds(mask, class_weights))


def classify_damage_level(wds_score):
    if wds_score < 0.2:
        return "Ⅰ（無〜軽微）"
    elif wds_score < 0.45:
        return "Ⅱ（軽度）"
    elif wds_score < 0.9:
        return "Ⅲ（中度）"
    else:
        return "Ⅳ（重度）"


import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerModel

class StochasticFuse(nn.Module):
    def __init__(self, in_channels, out_channels, drop_prob=0.1):
        super().__init__()
        self.drop_prob = drop_prob
        self.module = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)
        )

    def forward(self, x):
        if self.training and torch.rand(1).item() < self.drop_prob:
            # Conv1x1だけは必ず通してチャンネル整合性を保つ
            return self.module[0](x)
        return self.module(x)



class EMA:
    def __init__(self, model, decay=0.995):
        self.shadow = {}
        self.model = model
        self.decay = decay
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name])

# --- DropBlock ---
class DropBlock2D(nn.Module):
    def __init__(self, block_size=5, drop_prob=0.3):
        super().__init__()
        self.block_size = block_size
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.:
            return x
        gamma = self.drop_prob / (self.block_size ** 2)
        mask = (torch.rand(x.shape[0], 1, *x.shape[2:], device=x.device) < gamma).float()
        block_mask = F.max_pool2d(mask, self.block_size, stride=1, padding=self.block_size // 2)
        block_mask = 1 - block_mask
        return x * block_mask * (block_mask.numel() / block_mask.sum())


class CARAFEUpsample(nn.Module):
    """
    Content-Aware ReAssembly of FEatures (Upsample-only).
    実装ポイント:
      - 1x1でチャネル圧縮 → 予測カーネル (k*k*s*s チャンネル)
      - softmaxでk*k方向に正規化（s*s個の位置ごとに）
      - 入力をunfold(k)でパッチ化 → 加重和でC*(s*s, H, W)を作りPixelShuffle(s)
    """
    def __init__(self, channels, scale=2, kernel_size=5, compress_ratio=0.5):
        super().__init__()
        assert scale in (2, 3, 4), "scaleは2/3/4のみを想定（4は内部で2x×2に分解推奨）"
        self.scale = scale
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2

        inter_channels = max(1, int(channels * compress_ratio))
        self.reduce = nn.Conv2d(channels, inter_channels, kernel_size=1, bias=True)
        self.kernel_pred = nn.Conv2d(
            inter_channels,
            (kernel_size * kernel_size) * (scale * scale),
            kernel_size=3,
            padding=1,
            bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        s = self.scale
        k = self.kernel_size

        # 予測カーネル（B, s*s*k*k, H, W）
        kernel = self.kernel_pred(self.reduce(x))  # (B, s*s*k*k, H, W)
        kernel = kernel.view(B, s*s, k*k, H, W)
        # k*k次元で正規化（各アップサンプル位置ごと）
        kernel = F.softmax(kernel, dim=2)          # (B, s*s, k*k, H, W)

        # 入力をk×kのパッチへ (B, C*k*k, H*W) → (B, C, k*k, H, W)
        x_pad = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="reflect")
        patches = F.unfold(x_pad, kernel_size=k, padding=0, stride=1)  # (B, C*k*k, H*W)
        patches = patches.view(B, C, k*k, H, W)

        # 重み付き和で (B, C, s*s, H, W)
        #   各s*s位置に対して、k*kの重みを使ってパッチを集約
        weighted = torch.einsum('bckhw,bskhw->bcshw', patches, kernel)  # (B, C, s*s, H, W)
        weighted = weighted.view(B, C * (s*s), H, W)

        # PixelShuffleで (B, C, H*s, W*s)
        out = F.pixel_shuffle(weighted, upscale_factor=s)
        return out


class Segformer_CARAFE(nn.Module):
    """
    SegFormer-B2 encoder + StochasticFuse + DropBlock2D + CARAFEアップサンプル。
    （ASPP/CBAM/OCR無し）
    """
    def __init__(self, num_classes, backbone_name="nvidia/segformer-b2-finetuned-ade-512-512"):
        super().__init__()
        self.num_classes = num_classes

        # ---- SegFormer encoder ----
        self.backbone = SegformerModel.from_pretrained(backbone_name)
        hs = list(self.backbone.config.hidden_sizes)  # 例: [64, 128, 320, 512]

        # ---- 1x1 projections to 256ch ----
        self.linear_c1 = nn.Conv2d(hs[0], 256, 1)
        self.linear_c2 = nn.Conv2d(hs[1], 256, 1)
        self.linear_c3 = nn.Conv2d(hs[2], 256, 1)
        self.linear_c4 = nn.Conv2d(hs[3], 256, 1)

        # ---- StochasticFuse / DropBlock ----
        self.fuse = StochasticFuse(in_channels=256*4, out_channels=256, drop_prob=0.2)
        self.dropblock = DropBlock2D(block_size=5, drop_prob=0.2)

        # ---- CARAFE upsamplers ----
        # 2倍用（繰り返しで4倍/8倍を実現）
        self.up2_c2 = CARAFEUpsample(256, scale=2, kernel_size=5, compress_ratio=0.7)  # H/8 → H/4
        self.up2_c3_1 = CARAFEUpsample(256, scale=2, kernel_size=7, compress_ratio=0.7)  # H/16 → H/8
        self.up2_c3_2 = CARAFEUpsample(256, scale=2, kernel_size=5, compress_ratio=0.7)  # H/8  → H/4
        self.up2_c4_1 = CARAFEUpsample(256, scale=2, kernel_size=9, compress_ratio=0.7)  # H/32 → H/16
        self.up2_c4_2 = CARAFEUpsample(256, scale=2, kernel_size=7, compress_ratio=0.7)  # H/16 → H/8
        self.up2_c4_3 = CARAFEUpsample(256, scale=2, kernel_size=5, compress_ratio=0.7)  # H/8  → H/4

        # 最終ロジット H/4 → H（2倍×2段）
        self.up2_out_1 = CARAFEUpsample(num_classes, scale=2, kernel_size=5, compress_ratio=0.7)
        self.up2_out_2 = CARAFEUpsample(num_classes, scale=2, kernel_size=5, compress_ratio=0.7)

        # Aux出力（H/4で出してからHへCARAFE 2×2）
        self.aux2_head = nn.Conv2d(256, num_classes, 1)
        self.aux3_head = nn.Conv2d(256, num_classes, 1)
        self.aux4_head = nn.Conv2d(256, num_classes, 1)
        self.aux_up2_a = CARAFEUpsample(num_classes, scale=2, kernel_size=5, compress_ratio=0.7)
        self.aux_up2_b = CARAFEUpsample(num_classes, scale=2, kernel_size=5, compress_ratio=0.7)

        # ---- Main classifier ----
        self.classifier = nn.Conv2d(256, num_classes, 1)

    def forward(self, pixel_values):
        B, _, H, W = pixel_values.shape

        # Encoder
        outs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        h = outs.hidden_states  # [c1,c2,c3,c4] strides [4,8,16,32]

        # Project to 256ch
        c1 = self.linear_c1(h[0])     # [B,256,H/4,W/4]
        c2 = self.linear_c2(h[1])     # [B,256,H/8,W/8]
        c3 = self.linear_c3(h[2])     # [B,256,H/16,W/16]
        c4 = self.linear_c4(h[3])     # [B,256,H/32,W/32]

        # === CARAFEでH/4へ揃える ===
        c2r = self.up2_c2(c2)                                 # H/8 → H/4
        c3r = self.up2_c3_2(self.up2_c3_1(c3))                # H/16 → H/4
        c4r = self.up2_c4_3(self.up2_c4_2(self.up2_c4_1(c4))) # H/32 → H/4

        # Aux heads（H/4で作ってからCARAFEでHへ）
        aux2 = self.aux2_head(c2r)     # H/4
        aux3 = self.aux3_head(c3r)     # H/4
        aux4 = self.aux4_head(c4r)     # H/4
        aux2 = self.aux_up2_b(self.aux_up2_a(aux2))  # 2×→2×
        aux3 = self.aux_up2_b(self.aux_up2_a(aux3))
        aux4 = self.aux_up2_b(self.aux_up2_a(aux4))

        # === 低解像度(H/4)で融合 → DropBlock → 分類 ===
        fused = torch.cat([c1, c2r, c3r, c4r], dim=1)     # [B, 1024, H/4, W/4]
        x = self.dropblock(self.fuse(fused))              # [B, 256,  H/4, W/4]
        logits = self.classifier(x)                       # [B, K,    H/4, W/4]

        # === 最終ロジットをCARAFEでHへ ===
        logits = self.up2_out_2(self.up2_out_1(logits))   # 2×→2×

        return logits, [aux2, aux3, aux4]


from torchvision import transforms
from transformers import SegformerFeatureExtractor

def model(model_path="best_model2.pth", device="cpu"):
    model = Segformer_CARAFE(num_classes=4)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def norm_transform():
    extractor = SegformerFeatureExtractor(do_resize=False, do_normalize=True)
    return transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=extractor.image_mean, std=extractor.image_std)
    ])
