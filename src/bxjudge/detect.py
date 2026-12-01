"""RF-DETR Nano and YOLO26 adapters for OpenCV BGR frames."""

from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np

from .config import Thresholds, load_thresholds
from .detector_config import CLASSES, disable_uploads, load_policy
from .types import Detection


class Detector(Protocol):
    def __call__(self, frame: np.ndarray, frame_idx: int) -> list[Detection]: ...


def _check_frame(frame: np.ndarray, frame_idx: int) -> None:
    if type(frame_idx) is not int or frame_idx < 0:
        raise ValueError("frame_idx must be a nonnegative source frame index")
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("expected BGR uint8 HWC frame")


def _confidence(value: float | None, cfg: dict) -> float:
    conf = cfg["confidence"] if value is None else value
    if not np.isfinite(conf) or not 0 <= conf <= 1:
        raise ValueError("confidence must be in [0, 1]")
    return conf


class RFDETRDetector:
    def __init__(
        self,
        weights: Path,
        conf: float | None = None,
        *,
        trt_manifest: Path | None = None,
        config: Path | str = "config/detection.yaml",
        thresholds: Thresholds | Path | str = "config/thresholds.yaml",
    ):
        cfg = load_policy(config)
        self.conf = _confidence(conf, cfg)
        th = (
            thresholds
            if isinstance(thresholds, Thresholds)
            else load_thresholds(thresholds)
        )
        self.inference_long_edge = th.infer_long_edge
        if not Path(weights).is_file():
            raise FileNotFoundError(weights)
        artifact = None
        if trt_manifest is not None:
            from .tensorrt import load_trt_manifest

            artifact = load_trt_manifest(
                trt_manifest, weights, self.inference_long_edge
            )
        self.runtime = (
            {"backend": "pytorch"}
            if artifact is None
            else {"backend": "tensorrt", **artifact}
        )
        self.batch_size = (
            int(artifact["max_batch_size"])
            if artifact is not None and artifact.get("dynamic_batch") is True
            else 1
        )
        disable_uploads()
        from rfdetr import RFDETRNano

        # The positional grid is built at the inference size (RF-DETR interpolates a
        # checkpoint's grid once at load), independent of any training policy block.
        self.model = RFDETRNano(
            pretrain_weights=str(Path(weights).resolve()),
            device=cfg["device"],
            resolution=self.inference_long_edge,
        )
        if tuple(self.model.class_names) != CLASSES:
            raise ValueError(f"RF-DETR checkpoint class names must be {CLASSES}")
        if artifact is not None:
            from .tensorrt import attach_tensorrt

            attach_tensorrt(self.model, artifact, cfg["device"])
        self._fast_trt_ready = (
            artifact is not None
            and artifact.get("dynamic_batch") is True
            and hasattr(self.model, "means")
            and hasattr(self.model, "stds")
            and hasattr(getattr(self.model, "model", None), "inference_model")
            and hasattr(getattr(self.model, "model", None), "postprocess")
        )
        self._mean_t = None
        self._std_t = None
        if self._fast_trt_ready:
            import torch

            dev = self.model.model.device
            self._mean_t = torch.tensor(self.model.means, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
            self._std_t = torch.tensor(self.model.stds, device=dev, dtype=torch.float32).view(1, 3, 1, 1)

    def _decode_result(self, result, frame_idx: int) -> list[Detection]:
        detections = []
        for box, score, cid in zip(
            result.xyxy, result.confidence, result.class_id, strict=True
        ):
            # Installed RF-DETR marks logit slot num_classes as __background__.
            # It can exceed a low evaluation threshold; it is not a fourth class.
            if int(cid) == len(CLASSES):
                continue
            if not 0 <= cid < len(CLASSES):
                raise ValueError(f"unexpected RF-DETR class slot: {cid}")
            detections.append(
                Detection(
                    frame_idx, CLASSES[int(cid)], tuple(map(float, box)), float(score)
                )
            )
        return detections

    def __call__(self, frame: np.ndarray, frame_idx: int) -> list[Detection]:
        _check_frame(frame, frame_idx)
        # RF-DETR predict documents RGB; decoder frames are BGR.
        result = self.model.predict(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            threshold=self.conf,
            include_source_image=False,
            # RF-DETR's native preprocessing resizes to an explicit H/W square,
            # independently of the checkpoint's training resolution.
            shape=(self.inference_long_edge, self.inference_long_edge),
        )
        return self._decode_result(result, frame_idx)

    def predict_batch(
        self, frames: list[np.ndarray], frame_indices: list[int]
    ) -> list[list[Detection]]:
        if len(frames) != len(frame_indices):
            raise ValueError("frames and frame_indices must have the same length")
        if not frames:
            return []
        if len(frames) == 1:
            return [self(frames[0], frame_indices[0])]
        for frame, fidx in zip(frames, frame_indices, strict=True):
            _check_frame(frame, fidx)
        if self._fast_trt_ready and len({f.shape[:2] for f in frames}) == 1:
            import torch
            import torch.nn.functional as F

            h, w = frames[0].shape[:2]
            dev = self.model.model.device
            edge = self.inference_long_edge
            with torch.inference_mode():
                x = torch.from_numpy(np.stack(frames, axis=0)).pin_memory().to(dev, non_blocking=True)
                x = x.flip(-1).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
                x = F.interpolate(
                    x, size=(edge, edge), mode="bilinear", align_corners=False, antialias=False
                )
                x = (x - self._mean_t) / self._std_t
                dets, labels = self.model.model.inference_model(x)
                target_sizes = torch.tensor([(h, w)] * len(frames), device=dev, dtype=torch.long)
                raw_results = self.model.model.postprocess(
                    {"pred_boxes": dets, "pred_logits": labels}, target_sizes=target_sizes
                )
            out: list[list[Detection]] = []
            for res, fidx in zip(raw_results, frame_indices, strict=True):
                scores = res["scores"].cpu().numpy()
                cids = res["labels"].cpu().numpy()
                boxes = res["boxes"].cpu().numpy()
                frame_dets: list[Detection] = []
                for box, score, cid in zip(boxes, scores, cids, strict=True):
                    if float(score) < self.conf or int(cid) == len(CLASSES):
                        continue
                    if not 0 <= int(cid) < len(CLASSES):
                        raise ValueError(f"unexpected RF-DETR class slot: {cid}")
                    frame_dets.append(
                        Detection(
                            fidx,
                            CLASSES[int(cid)],
                            tuple(map(float, box)),
                            float(score),
                        )
                    )
                out.append(frame_dets)
            return out
        rgb_frames = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]
        results = self.model.predict(
            rgb_frames,
            threshold=self.conf,
            include_source_image=False,
            shape=(self.inference_long_edge, self.inference_long_edge),
        )
        if not isinstance(results, list):
            results = [results]
        return [
            self._decode_result(res, fidx)
            for res, fidx in zip(results, frame_indices, strict=True)
        ]


class YOLODetector:
    def __init__(
        self,
        weights: Path,
        conf: float | None = None,
        *,
        config: Path | str = "config/detection.yaml",
        thresholds: Thresholds | Path | str = "config/thresholds.yaml",
    ):
        self.cfg = load_policy(config)
        self.conf = _confidence(conf, self.cfg)
        th = (
            thresholds
            if isinstance(thresholds, Thresholds)
            else load_thresholds(thresholds)
        )
        self.inference_long_edge = th.infer_long_edge
        if not Path(weights).is_file():
            raise FileNotFoundError(weights)
        disable_uploads()
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        if self.model.names != dict(enumerate(CLASSES)):
            raise ValueError(f"YOLO checkpoint class names must be {CLASSES}")

    def __call__(self, frame: np.ndarray, frame_idx: int) -> list[Detection]:
        _check_frame(frame, frame_idx)
        # Ultralytics numpy source documents BGR (its preprocessor converts RGB).
        result = self.model.predict(
            frame,
            conf=self.conf,
            device=self.cfg["device"],
            imgsz=self.inference_long_edge,
            verbose=False,
        )[0].boxes
        return [
            Detection(
                frame_idx, CLASSES[int(cid)], tuple(map(float, box)), float(score)
            )
            for box, score, cid in zip(
                result.xyxy.cpu().numpy(),
                result.conf.cpu().numpy(),
                result.cls.cpu().numpy(),
                strict=True,
            )
        ]


def load_detector(
    kind: Literal["rfdetr", "yolo26"],
    weights: Path,
    *,
    trt_manifest: Path | None = None,
    conf: float | None = None,
    config: Path | str = "config/detection.yaml",
    thresholds: Thresholds | Path | str = "config/thresholds.yaml",
) -> Detector:
    if kind == "rfdetr":
        return RFDETRDetector(
            weights,
            conf,
            config=config,
            thresholds=thresholds,
            trt_manifest=trt_manifest,
        )
    if trt_manifest is not None:
        raise ValueError("--trt-manifest requires the rfdetr detector")
    if kind == "yolo26":
        return YOLODetector(weights, conf, config=config, thresholds=thresholds)
    raise ValueError(f"unknown detector kind: {kind}")
