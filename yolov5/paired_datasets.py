"""
MBUDet paired RGB+IR loader for YOLOv5 v6.1 (new file; upstream utils/datasets.py is untouched).

  - IR = reference modality. It is letterboxed exactly as in YOLOv5, and its labels drive the detection loss.
  - RGB = sensed modality, already resized straight to the IR size (SA, see make_rgb_sa.py). It follows
    the IR geometric pipeline step for step: same mosaic partners and centre, same letterbox, same
    random_perspective matrix, same flips. Each modality is replayed from one saved Python `random` state,
    and every geometric draw in v6.1 (mosaic, mixup, copy_paste, random_perspective) uses `random`.
  - HSV jitter is drawn per modality (augment_hsv uses np.random, and it is called once per image).
  - The RGB labels go through the same transform and are returned separately, for offset-label generation.

Batch layout: imgs (B, 6, H, W) uint8 = [IR BGR->RGB (3) | RGB BGR->RGB (3)].
"""
import os
import random
from multiprocessing.pool import ThreadPool

import numpy as np
import torch
from torch.utils.data import distributed
from tqdm import tqdm

from utils.augmentations import augment_hsv, letterbox, mixup, random_perspective
from utils.datasets import InfiniteDataLoader, LoadImagesAndLabels
from utils.general import NUM_THREADS
from utils.general import xywhn2xyxy, xyxy2xywhn
from utils.torch_utils import torch_distributed_zero_first


def _read_label(f):
    if os.path.isfile(f):
        with open(f) as fh:
            lb = [x.split() for x in fh.read().strip().splitlines() if len(x)]
        if lb:
            return np.array(lb, dtype=np.float32).reshape(-1, 5)
    return np.zeros((0, 5), dtype=np.float32)


class PairedDataset(LoadImagesAndLabels):
    def __init__(self, path, rgb_swap=("/ir/", "/rgb_sa/"), **kw):
        cache = kw.pop("cache_images", False)
        super().__init__(path, cache_images=False, **kw)   # IR: file list, labels, rect shapes, batch shapes
        a, b = (s.replace("/", os.sep) for s in rgb_swap)    # file lists use os.sep ("\" on Windows)
        self.rgb_files = [f.replace(a, b) for f in self.img_files]
        same = sum(r == i for r, i in zip(self.rgb_files, self.img_files))
        assert not same, f"RGB path swap {a!r} -> {b!r} did not change {same} IR paths, e.g. {self.img_files[0]}"
        missing = [f for f in self.rgb_files if not os.path.isfile(f)]
        assert not missing, f"{len(missing)} RGB pairs missing, e.g. {missing[:3]}"
        rgb_label_files = [f.replace(a, b) for f in self.label_files]
        self.mod = {
            "ir": dict(img_files=self.img_files, labels=self.labels,
                       imgs=[None] * self.n, img_npy=[None] * self.n, img_hw0=[None] * self.n, img_hw=[None] * self.n),
            "rgb": dict(img_files=self.rgb_files, labels=[_read_label(f) for f in rgb_label_files],
                        imgs=[None] * self.n, img_npy=[None] * self.n, img_hw0=[None] * self.n, img_hw=[None] * self.n),
        }
        self._use("ir")
        if cache == "ram":   # cache both modalities (resized to img_size), roughly 1 GB per modality per split here
            for m in ("ir", "rgb"):
                self._use(m)
                gb = 0
                for i, x in tqdm(enumerate(ThreadPool(NUM_THREADS).imap(self.load_image, range(self.n))),
                                 total=self.n, desc=f"caching {m}"):
                    self.mod[m]["imgs"][i], self.mod[m]["img_hw0"][i], self.mod[m]["img_hw"][i] = x
                    gb += x[0].nbytes
                self._use(m)
            self._use("ir")

    def _use(self, m):
        for k, v in self.mod[m].items():
            setattr(self, k, v)

    def _geometric(self, index, hyp):
        """One modality, geometric part of LoadImagesAndLabels.__getitem__ (v6.1). Returns img, labels (cls, xyxy px), shapes."""
        mosaic = self.mosaic and random.random() < hyp["mosaic"]
        if mosaic:
            img, labels = self.load_mosaic(index)
            shapes = None
            if random.random() < hyp["mixup"]:
                img, labels = mixup(img, labels, *self.load_mosaic(random.randint(0, self.n - 1)))
        else:
            img, (h0, w0), (h, w) = self.load_image(index)
            shape = self.batch_shapes[self.batch[index]] if self.rect else self.img_size
            img, ratio, pad = letterbox(img, shape, auto=False, scaleup=self.augment)
            shapes = (h0, w0), ((h / h0, w / w0), pad)
            labels = self.labels[index].copy()
            if labels.size:
                labels[:, 1:] = xywhn2xyxy(labels[:, 1:], ratio[0] * w, ratio[1] * h, padw=pad[0], padh=pad[1])
            if self.augment:
                img, labels = random_perspective(img, labels, degrees=hyp["degrees"], translate=hyp["translate"],
                                                 scale=hyp["scale"], shear=hyp["shear"], perspective=hyp["perspective"])
        return img, labels, shapes

    def __getitem__(self, index):
        index = self.indices[index]
        hyp = self.hyp
        state = random.getstate()
        out = {}
        for m in ("ir", "rgb"):
            random.setstate(state)          # identical geometric randomness for both modalities
            self._use(m)
            out[m] = self._geometric(index, hyp)
        self._use("ir")
        (img_ir, lab_ir, shapes), (img_rgb, lab_rgb, _) = out["ir"], out["rgb"]
        assert img_ir.shape == img_rgb.shape, (img_ir.shape, img_rgb.shape)
        H, W = img_ir.shape[:2]

        res = []
        for lab in (lab_ir, lab_rgb):
            if len(lab):
                lab[:, 1:5] = xyxy2xywhn(lab[:, 1:5], w=W, h=H, clip=True, eps=1E-3)
            res.append(lab)
        lab_ir, lab_rgb = res

        if self.augment:
            augment_hsv(img_ir, hgain=hyp["hsv_h"], sgain=hyp["hsv_s"], vgain=hyp["hsv_v"])     # per modality
            augment_hsv(img_rgb, hgain=hyp["hsv_h"], sgain=hyp["hsv_s"], vgain=hyp["hsv_v"])
            if random.random() < hyp["flipud"]:                                                  # shared draw
                img_ir, img_rgb = np.flipud(img_ir), np.flipud(img_rgb)
                for lab in (lab_ir, lab_rgb):
                    if len(lab):
                        lab[:, 2] = 1 - lab[:, 2]
            if random.random() < hyp["fliplr"]:                                                  # shared draw
                img_ir, img_rgb = np.fliplr(img_ir), np.fliplr(img_rgb)
                for lab in (lab_ir, lab_rgb):
                    if len(lab):
                        lab[:, 1] = 1 - lab[:, 1]

        outs = []
        for lab in (lab_ir, lab_rgb):
            t = torch.zeros((len(lab), 6))
            if len(lab):
                t[:, 1:] = torch.from_numpy(lab)
            outs.append(t)
        img = np.concatenate([img_ir, img_rgb], 2).transpose((2, 0, 1))      # HWC -> CHW (6)
        img = img[[2, 1, 0, 5, 4, 3]]                                        # BGR -> RGB per modality
        return torch.from_numpy(np.ascontiguousarray(img)), outs[0], outs[1], self.img_files[index], shapes

    @staticmethod
    def collate_train(batch):
        img, lir, lrgb, path, shapes = zip(*batch)
        for i, (a, b) in enumerate(zip(lir, lrgb)):
            a[:, 0] = i
            b[:, 0] = i
        return torch.stack(img, 0), torch.cat(lir, 0), torch.cat(lrgb, 0), path, shapes

    @staticmethod
    def collate_val(batch):   # same 4-tuple as upstream, so val.run() accepts this loader directly
        img, lir, _, path, shapes = zip(*batch)
        for i, a in enumerate(lir):
            a[:, 0] = i
        return torch.stack(img, 0), torch.cat(lir, 0), path, shapes


def create_paired_dataloader(path, imgsz, batch_size, stride, hyp=None, augment=False, cache=False, pad=0.0,
                             rect=False, rank=-1, workers=8, shuffle=False, train=True, rgb_swap=("/ir/", "/rgb_sa/"),
                             prefix=""):
    if rect and shuffle:
        shuffle = False
    with torch_distributed_zero_first(rank):
        dataset = PairedDataset(path, rgb_swap=rgb_swap, img_size=imgsz, batch_size=batch_size, augment=augment,
                                hyp=hyp, rect=rect, cache_images=cache, single_cls=False, stride=int(stride),
                                pad=pad, prefix=prefix)
    batch_size = min(batch_size, len(dataset))
    nw = min([os.cpu_count() // max(torch.cuda.device_count(), 1), batch_size if batch_size > 1 else 0, workers])
    sampler = None if rank == -1 else distributed.DistributedSampler(dataset, shuffle=shuffle)
    loader = InfiniteDataLoader(dataset, batch_size=batch_size, shuffle=shuffle and sampler is None, num_workers=nw,
                                sampler=sampler, pin_memory=True,
                                collate_fn=PairedDataset.collate_train if train else PairedDataset.collate_val)
    return loader, dataset
