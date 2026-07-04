import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f'cv2.imread failed for {path}')
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def _read_mask(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f'cv2.imread failed for {path}')
    return m.astype(np.float32) / 255.0


def _ensure_min_short_edge(arr, min_size, interpolation):
    """Upscale so min(H, W) >= min_size; keep aspect ratio. No-op if already big enough."""
    H, W = arr.shape[:2]
    short = min(H, W)
    if short >= min_size:
        return arr
    scale = min_size / short
    new_W = int(round(W * scale))
    new_H = int(round(H * scale))
    return cv2.resize(arr, (new_W, new_H), interpolation=interpolation)


def _to_chw(arr):
    """numpy HxW or HxWxC (in [0,1]) -> torch [C,H,W] float32."""
    if arr.ndim == 2:
        arr = arr[None, ...]
    else:
        arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(arr))


def _sync_crop_flip(arrays, patch_size):
    """Random crop + h/v flips applied to all arrays in lockstep."""
    H, W = arrays[0].shape[:2]
    y = random.randint(0, H - patch_size)
    x = random.randint(0, W - patch_size)
    out = [a[y:y + patch_size, x:x + patch_size] for a in arrays]
    if random.random() < 0.5:
        out = [a[:, ::-1] for a in out]
    if random.random() < 0.5:
        out = [a[::-1] for a in out]
    return out


_IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')


class LOLDataset(Dataset):
    """Paired low / normal-light dataset over LOLv1, LOLv2-real, LOLv2-synthetic."""

    _DIRS = {
        ('lolv1', 'train'):           ('LOLv1/Train/input',                  'LOLv1/Train/target'),
        ('lolv1', 'test'):            ('LOLv1/Test/input',                   'LOLv1/Test/target'),
        ('lolv2_real', 'train'):      ('LOLv2/Real_captured/Train/Low',      'LOLv2/Real_captured/Train/Normal'),
        ('lolv2_real', 'test'):       ('LOLv2/Real_captured/Test/Low',       'LOLv2/Real_captured/Test/Normal'),
        ('lolv2_synthetic', 'train'): ('LOLv2/Synthetic/Train/Low',          'LOLv2/Synthetic/Train/Normal'),
        ('lolv2_synthetic', 'test'):  ('LOLv2/Synthetic/Test/Low',           'LOLv2/Synthetic/Test/Normal'),
    }

    def __init__(self, data_root, datasets, split='train', patch_size=512):
        assert split in ('train', 'test'), f'split must be train|test, got {split!r}'
        self.split = split
        self.patch_size = patch_size

        self.pairs = []
        for ds in datasets:
            key = (ds, split)
            if key not in self._DIRS:
                raise ValueError(f'Unknown dataset spec: {ds!r}')
            low_sub, high_sub = self._DIRS[key]
            low_dir  = os.path.join(data_root, low_sub)
            high_dir = os.path.join(data_root, high_sub)
            if not os.path.isdir(low_dir) or not os.path.isdir(high_dir):
                raise FileNotFoundError(f'Missing dir: {low_dir!r} or {high_dir!r}')
            for fname in sorted(os.listdir(low_dir)):
                if not fname.lower().endswith(_IMG_EXTS):
                    continue
                low_path  = os.path.join(low_dir,  fname)
                high_path = os.path.join(high_dir, fname)
                if os.path.isfile(low_path) and os.path.isfile(high_path):
                    self.pairs.append((low_path, high_path))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        low_path, high_path = self.pairs[idx]
        low  = _read_rgb(low_path)
        high = _read_rgb(high_path)
        name = os.path.splitext(os.path.basename(low_path))[0]

        ps = self.patch_size
        if self.split == 'train':
            low  = _ensure_min_short_edge(low,  ps, cv2.INTER_CUBIC)
            high = _ensure_min_short_edge(high, ps, cv2.INTER_CUBIC)
            low, high = _sync_crop_flip([low, high], ps)
        else:
            low  = cv2.resize(low,  (ps, ps), interpolation=cv2.INTER_CUBIC)
            high = cv2.resize(high, (ps, ps), interpolation=cv2.INTER_CUBIC)

        return {
            'low':  _to_chw(low).clamp_(0.0, 1.0),
            'high': _to_chw(high).clamp_(0.0, 1.0),
            'name': name,
        }


def _pad_to_multiple(arr: np.ndarray, multiple: int = 8):
    """右/下 padding 使 H 和 W 均为 multiple 的倍数, 返回 (padded, (orig_H, orig_W))."""
    H, W = arr.shape[:2]
    pad_H = (multiple - H % multiple) % multiple
    pad_W = (multiple - W % multiple) % multiple
    if pad_H == 0 and pad_W == 0:
        return arr, (H, W)
    if arr.ndim == 3:
        arr = np.pad(arr, ((0, pad_H), (0, pad_W), (0, 0)), mode='reflect')
    else:
        arr = np.pad(arr, ((0, pad_H), (0, pad_W)), mode='reflect')
    return arr, (H, W)


class LOLDatasetV3(Dataset):
    """LOL 数据集 v3.0 版本 (支持 LOLv1 + LOLv2-real + LOLv2-synthetic 混合).

    参数:
        data_root:  数据根目录, 如 r'F:\\low_light\\data' 或 '/mnt/data'
        datasets:   list[str], 可选 'lolv1' / 'lolv2_real' / 'lolv2_synthetic'
        split:      'train' 或 'test'
        patch_size: int 训练随机裁剪尺寸 (需为 8 的倍数), None 表示整图
        augment:    是否启用随机翻转; 默认 train=True, test=False

    返回 dict:
        'input':  Tensor [3, H, W] 值域 [0, 1]
        'target': Tensor [3, H, W] 值域 [0, 1]
        'name':   str 文件名 (不含扩展名)
    """

    _DIRS = {
        ('lolv1',           'train'): ('LOLv1/Train/input',                 'LOLv1/Train/target'),
        ('lolv1',           'test'):  ('LOLv1/Test/input',                  'LOLv1/Test/target'),
        ('lolv2_real',      'train'): ('LOLv2/Real_captured/Train/Low',     'LOLv2/Real_captured/Train/Normal'),
        ('lolv2_real',      'test'):  ('LOLv2/Real_captured/Test/Low',      'LOLv2/Real_captured/Test/Normal'),
        ('lolv2_synthetic', 'train'): ('LOLv2/Synthetic/Train/Low',         'LOLv2/Synthetic/Train/Normal'),
        ('lolv2_synthetic', 'test'):  ('LOLv2/Synthetic/Test/Low',          'LOLv2/Synthetic/Test/Normal'),
    }

    def __init__(
        self,
        data_root:  str,
        datasets:   list,
        split:      str   = 'train',
        patch_size: int   = 256,
        augment:    bool  = None,
    ):
        assert split in ('train', 'test'), f'split 必须为 train|test, 实际: {split!r}'
        assert patch_size is None or (patch_size % 8 == 0), \
            f'patch_size 必须为 8 的倍数, 实际: {patch_size}'

        self.split      = split
        self.patch_size = patch_size
        self.augment    = (split == 'train') if augment is None else augment

        self.pairs: list = []
        for ds in datasets:
            key = (ds, split)
            if key not in self._DIRS:
                raise ValueError(f'未知数据集规格: {ds!r}')
            low_sub, high_sub = self._DIRS[key]
            low_dir  = os.path.join(data_root, low_sub)
            high_dir = os.path.join(data_root, high_sub)
            if not os.path.isdir(low_dir) or not os.path.isdir(high_dir):
                raise FileNotFoundError(f'目录不存在: {low_dir!r} 或 {high_dir!r}')
            for fname in sorted(os.listdir(low_dir)):
                if not fname.lower().endswith(_IMG_EXTS):
                    continue
                lp = os.path.join(low_dir,  fname)
                hp = os.path.join(high_dir, fname)
                if os.path.isfile(lp) and os.path.isfile(hp):
                    self.pairs.append((lp, hp))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        low_path, high_path = self.pairs[idx]
        low  = _read_rgb(low_path)
        high = _read_rgb(high_path)
        name = os.path.splitext(os.path.basename(low_path))[0]

        ps = self.patch_size

        if ps is not None and self.augment:
            # 训练增强: 确保最短边 >= patch_size, 随机裁剪 + 水平/垂直翻转
            low  = _ensure_min_short_edge(low,  ps, cv2.INTER_CUBIC)
            high = _ensure_min_short_edge(high, ps, cv2.INTER_CUBIC)
            low, high = _sync_crop_flip([low, high], ps)

        elif ps is not None and not self.augment:
            # 验证/评估: 中心裁剪到 patch_size
            low  = _ensure_min_short_edge(low,  ps, cv2.INTER_CUBIC)
            high = _ensure_min_short_edge(high, ps, cv2.INTER_CUBIC)
            H, W = low.shape[:2]
            y = (H - ps) // 2
            x = (W - ps) // 2
            low  = low [y:y + ps, x:x + ps]
            high = high[y:y + ps, x:x + ps]

        else:
            # patch_size=None: 整图模式, padding 到 8 的倍数
            low,  _ = _pad_to_multiple(low,  8)
            high, _ = _pad_to_multiple(high, 8)

        return {
            'input':  _to_chw(low ).clamp_(0.0, 1.0),
            'target': _to_chw(high).clamp_(0.0, 1.0),
            'name':   name,
        }


class ExDarkSegDataset(Dataset):
    """ExDark images + pseudo masks for stage-2 SAM finetuning."""

    CLASS_MAP = {
        'Bicycle': 0, 'Boat': 1, 'Bottle':    2, 'Bus':    3,
        'Car':     4, 'Cat':  5, 'Chair':     6, 'Cup':    7,
        'Dog':     8, 'Motorbike': 9, 'People': 10, 'Table': 11,
    }

    def __init__(self, data_root, split='train', val_ratio=0.1,
                 patch_size=512, require_mask=True):
        assert split in ('train', 'val'), f'split must be train|val, got {split!r}'
        self.split = split
        self.patch_size = patch_size
        self.require_mask = require_mask

        img_root  = os.path.join(data_root, 'exdark', 'images')
        mask_root = os.path.join(data_root, 'exdark', 'pseudo_masks')

        all_items = []  # (img_path, mask_path_or_None, label)
        for cls_name, label in self.CLASS_MAP.items():
            cls_img_dir = os.path.join(img_root, cls_name)
            if not os.path.isdir(cls_img_dir):
                continue
            cls_mask_dir = os.path.join(mask_root, cls_name)
            for fname in sorted(os.listdir(cls_img_dir)):
                if not fname.lower().endswith(_IMG_EXTS):
                    continue
                img_path  = os.path.join(cls_img_dir,  fname)
                stem      = os.path.splitext(fname)[0]
                mask_path = os.path.join(cls_mask_dir, stem + '.png')
                has_mask  = os.path.isfile(mask_path)
                if require_mask and not has_mask:
                    continue
                all_items.append((img_path, mask_path if has_mask else None, label))

        # Deterministic split (seed 42)
        rng = random.Random(42)
        order = list(range(len(all_items)))
        rng.shuffle(order)
        n_val = int(round(len(all_items) * val_ratio))
        val_set = set(order[:n_val])
        if split == 'train':
            self.items = [all_items[i] for i in range(len(all_items)) if i not in val_set]
        else:
            self.items = [all_items[i] for i in sorted(val_set)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, mask_path, label = self.items[idx]
        img = _read_rgb(img_path)
        if mask_path is not None:
            mask = _read_mask(mask_path)
        else:
            mask = np.zeros(img.shape[:2], dtype=np.float32)
        name = os.path.splitext(os.path.basename(img_path))[0]

        ps = self.patch_size
        if self.split == 'train':
            img  = _ensure_min_short_edge(img,  ps, cv2.INTER_CUBIC)
            mask = _ensure_min_short_edge(mask, ps, cv2.INTER_NEAREST)
            img, mask = _sync_crop_flip([img, mask], ps)
        else:
            img  = cv2.resize(img,  (ps, ps), interpolation=cv2.INTER_CUBIC)
            mask = cv2.resize(mask, (ps, ps), interpolation=cv2.INTER_NEAREST)

        return {
            'image': _to_chw(img).clamp_(0.0, 1.0),
            'mask':  _to_chw(mask).clamp_(0.0, 1.0),
            'label': int(label),
            'name':  name,
        }
