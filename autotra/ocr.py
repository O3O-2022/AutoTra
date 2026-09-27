"""글자 찾기·읽기 (OCR): RapidOCR(PP-OCRv6) 모델을 PyTorch로 변환해 GPU에서 실행.

onnxruntime-gpu는 이 PC의 PyTorch(CUDA 12)와 cuDNN이 맞지 않아 합성곱이 매우 느린 대체 모드로 돈다.
그래서 같은 ONNX 모델을 onnx2torch로 PyTorch 모듈로 바꿔 GPU에서 돌린다 (결과 차이 0.001 수준, 약 20배 빠름).
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import torch

# 언어별 인식 모델: None = PP-OCRv6 다국어 모델 (영어·중국어·일본어 등)
_REC_MODEL = {
    "ko": ("PP-OCRv5", "korean"),
    "fr": ("PP-OCRv5", "latin"),
    "de": ("PP-OCRv5", "latin"),
    "es": ("PP-OCRv5", "latin"),
    "ru": ("PP-OCRv5", "eslav"),
}


def _fix_same_padding(model):
    """onnx2torch가 못 읽는 auto_pad=SAME 을 명시적 패딩으로 바꾼다."""
    from onnx import helper

    for n in model.graph.node:
        attrs = {a.name: a for a in n.attribute}
        ap = attrs.get("auto_pad")
        if ap is None or ap.s not in (b"SAME_UPPER", b"SAME_LOWER"):
            continue
        if "kernel_shape" in attrs:
            ks = list(attrs["kernel_shape"].ints)
        else:
            w = next(i for i in model.graph.initializer if i.name == n.input[1])
            ks = list(w.dims[2:])
        st = list(attrs["strides"].ints) if "strides" in attrs else [1] * len(ks)
        begin, end = [], []
        for k, s in zip(ks, st):
            tot = max(k - s, 0)
            b = tot // 2 if ap.s == b"SAME_UPPER" else tot - tot // 2
            begin.append(b)
            end.append(tot - b)
        n.attribute.remove(ap)
        n.attribute.append(helper.make_attribute("pads", begin + end))
    return model


class _Top1:
    """인식 결과 대신 넘기는 가벼운 값: 디코더는 글자별 최댓값과 그 위치(argmax/max)만 쓴다.
    (전체 확률표 N x T x 18,710을 GPU→CPU로 복사하면 OCR 시간의 1/4이 여기에 든다)"""

    def __init__(self, idx: np.ndarray, prob: np.ndarray):
        self.idx, self.prob = idx, prob

    def argmax(self, axis=2):
        return self.idx

    def max(self, axis=2):
        return self.prob


class _TorchSession:
    """RapidOCR의 onnxruntime 세션 자리에 끼워 넣는 GPU 실행기. 나머지 기능(글자 목록 등)은 원래 세션에 맡긴다."""

    def __init__(self, orig, model_path: str, device: str):
        import onnx
        from onnx2torch import convert

        self.orig = orig
        self.device = device
        self.net = convert(_fix_same_padding(onnx.load(model_path))).to(device).eval()
        self.mean = self.std = None
        self.top1 = False          # 인식기: 최댓값만 넘김

    def set_norm(self, mean, std):
        self.mean = torch.tensor(mean, dtype=torch.float32, device=self.device)
        self.std = torch.tensor(std, dtype=torch.float32, device=self.device)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            t = torch.from_numpy(np.ascontiguousarray(x)).to(self.device)
            if t.dtype == torch.uint8:  # 검출기: 정규화를 GPU에서 (CPU numpy로는 프레임당 50ms)
                t = ((t.float() / 255 - self.mean) / self.std).permute(2, 0, 1)[None].contiguous()
            y = self.net(t)
            if isinstance(y, (list, tuple)):
                y = y[0]
            if self.top1 and y.dim() == 3:
                prob, idx = y.max(dim=2)
                return _Top1(idx.cpu().numpy(), prob.float().cpu().numpy())
            return y.float().cpu().numpy()

    def __getattr__(self, name):
        return getattr(self.orig, name)


class OCR:
    def __init__(self, lang: str = "en", device: str | None = None):
        from rapidocr import EngineType, LangRec, ModelType, OCRVersion, RapidOCR

        logging.getLogger("RapidOCR").setLevel(logging.WARNING)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        params = {"Global.log_level": "warning", "Global.use_cls": False,
                  "Global.text_score": 0.3, "Det.limit_type": "max",
                  "Det.box_thresh": 0.5, "Det.unclip_ratio": 1.6, "Rec.rec_batch_num": 16}
        if lang in _REC_MODEL:
            ver, lt = _REC_MODEL[lang]
            params.update({"Rec.ocr_version": OCRVersion(ver), "Rec.lang_type": LangRec(lt),
                           "Rec.model_type": ModelType.MOBILE, "Rec.engine_type": EngineType.ONNXRUNTIME})
        self.engine = RapidOCR(params=params)
        if self.device == "cuda":
            for part in (self.engine.text_det, self.engine.text_rec):
                sess = part.session
                path = self._model_path(sess)
                if path:
                    part.session = _TorchSession(sess, path, self.device)
            if isinstance(self.engine.text_rec.session, _TorchSession):
                self.engine.text_rec.session.top1 = True
            det = self.engine.text_det
            if isinstance(det.session, _TorchSession):
                det.session.set_norm(det.mean, det.std)
                orig_get = det.get_preprocess

                def get_preprocess(max_wh, _orig=orig_get):
                    pre = _orig(max_wh)
                    return pre.resize          # 크기만 맞추고 정규화는 GPU에서
                det.get_preprocess = get_preprocess

    @staticmethod
    def _model_path(sess) -> str | None:
        try:
            return sess.session._model_path  # onnxruntime 내부 속성
        except AttributeError:
            pass
        try:
            return str(Path(sess.session._sess.model_path))
        except AttributeError:
            return None

    def __call__(self, img_bgr: np.ndarray, max_side: int = 1920) -> list[tuple[np.ndarray, str, float]]:
        """반환: [(4x2 사각형(원본 좌표), 글자, 확신도), ...]"""
        h, w = img_bgr.shape[:2]
        s = min(1.0, max_side / max(h, w))
        img = cv2.resize(img_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img_bgr
        out = self.engine(img)
        if out.boxes is None or out.txts is None:
            return []
        res = []
        for box, txt, sc in zip(out.boxes, out.txts, out.scores):
            q = np.asarray(box, np.float32).reshape(4, 2) / s
            res.append((q, str(txt).strip(), float(sc)))
        return [r for r in res if r[1]]
