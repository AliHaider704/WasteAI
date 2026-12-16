# File: server/app/sources/ocr_signal.py
"""Conditional Apache-2.0 local OCR with strict material/hazard allowlist (Wave 4)."""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from app.config import get_settings
from app.imaging import PreparedImage
from app.sources.vision_clip import DATA_DIR, ClipError, _verify_sha256

LOG = logging.getLogger("wasteai.ocr")
DEFAULT_DICT_PATH = DATA_DIR / "ppocr_en_dict.json"
_DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_DET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# High-precision packaging & hazard tokens only; raw OCR text is never stored or logged.
ALLOWLIST_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("medical", re.compile(
        r"(?<![a-z0-9])(?:\d{1,4}\s*mg\s*/\s*ml|(?:50|100|200|250|400|500|850|1000)\s*mg|"
        r"mcg|tablets?|capsules?|caplets?|syringes?|sterile|pharma(?:cy|ceutical)?|"
        r"rx\s*only|paracetamol|acetaminophen|ibuprofen|amoxicillin|aspirin|panadol|"
        r"insulin|antibiotic|bandage|gauze|antiseptic|ointment|ampoule|vial|betadine|"
        r"surgical|kn95|n95|ffp2|analgesic|antihistamine|omeprazole|metformin|"
        r"diclofenac|azithromycin|ciprofloxacin|penicillin|augmentin|voltaren|brufen)(?![a-z0-9])|"
        r"(?:باراسيتامول|بنادول|مضاد\s*حيوي|أقراص|كبسولات|حقنة|سرنجة|معقم|صيدلية|مرهم|شراب\s*دوائي)",
        re.I,
    )),
    ("battery", re.compile(
        r"(?<![a-z])(?:li[\-\s]?ion|lithium|alkaline|ni[\-\s]?mh|ni[\-\s]?cd|cr\d{3,4}a?|"
        r"lr0?3|lr6|duracell|energizer|eveready|varta|rayovac|1\.5\s*v|3\.7\s*v|9\s*v|12\s*v|"
        r"\d{3,4}\s*mah|rechargeable)(?![a-z])|"
        r"(?<![a-z])(?:alkaline|batter(?:y|ies))\s+(?:aa|aaa)(?![a-z])|"
        r"(?<![a-z])(?:aa|aaa)\s+(?:batter(?:y|ies)|alkaline|1\.5\s*v)(?![a-z])|"
        r"(?:بطارية|بطاريات|ليثيوم|قلوية)",
        re.I,
    )),
    ("hazardous_chemical", re.compile(
        r"(?<![a-z])(?:bleach|clorox|corrosive|flammable|poison|toxic|insecticide|"
        r"pesticide|herbicide|solvent|acetone|turpentine|ammonia|caustic|hydrochloric|"
        r"sulfuric|drain\s*cleaner|aerosol|disinfectant|chlorine|thinner|motor\s*oil|"
        r"antifreeze|dettol|harpic|baygon|pif\s*paf|javel|lej[ií]a|bleichmittel|"
        r"hypochlorite|chlorbleiche|desinfizier\w*|danklorix|klorix|domestos|lysol|"
        r"pine[\-\s]?sol|white\s*king)(?![a-z])|"
        r"(?:كلوركس|مبيض|قاتل\s*حشرات|مبيد|مادة\s*كيميائية|قابل\s*للاشتعال|سام|ديتول)",
        re.I,
    )),
    ("carton_beverage", re.compile(
        r"(?<![a-z])(?:tetra\s*pak|tetrapak|tetra\s*brik|elopak|uht\s*milk|juice\s*blend|"
        r"fruit\s*juice|orange\s*juice|apple\s*juice|nectar|100%\s*juice|pur\s*jus|"
        r"almarai|nadec|kdd|suntop|lacnor)(?![a-z])|"
        r"(?:تترا\s*باك|حليب\s*طويل\s*الأمد|عصير|نكتار)",
        re.I,
    )),
    ("plastic_pet", re.compile(
        r"(?<![a-z])(?:pete|pet\s*1|rpet|mineral\s*water|spring\s*water|drinking\s*water|"
        r"purified\s*water|evian|aquafina|dasani|masafi)(?![a-z])|"
        r"(?:مياه\s*شرب|مياه\s*معدنية)",
        re.I,
    )),
    ("plastic_hdpe", re.compile(
        r"(?<![a-z])(?:hdpe|pe[\-\s]?hd|shampoo|conditioner|body\s*wash|shower\s*gel|"
        r"fabric\s*softener|laundry\s*detergent|dishwashing\s*liquid|liquid\s*soap|"
        r"pantene|sunsilk|head\s*&\s*shoulders|fairy|persil|ariel|tide)(?![a-z])|"
        r"(?:شامبو|بلسم|مسحوق\s*غسيل|سائل\s*جلي)",
        re.I,
    )),
    ("plastic_pvc", re.compile(r"(?<![a-z])(?:pvc|upvc|vinyl\s*pipe)(?![a-z])", re.I)),
    ("plastic_ldpe", re.compile(r"(?<![a-z])(?:ldpe|pe[\-\s]?ld|cling\s*film)(?![a-z])", re.I)),
    ("plastic_pp", re.compile(
        r"(?<![a-z])(?:polypropylene|pp\s*5|yoghurt|yogurt|margarine)(?![a-z])|"
        r"(?:لبن\s*زبادي|زبادي)",
        re.I,
    )),
    ("plastic_ps", re.compile(r"(?<![a-z])(?:polystyrene|styrofoam|eps\s*foam)(?![a-z])", re.I)),
    ("metal_aluminum", re.compile(
        r"(?<![a-z])(?:alumin(?:um|ium)|alu\s*41|energy\s*drink|red\s*bull|"
        r"monster\s*energy|soda\s*can)(?![a-z])|(?:ألمنيوم|مشروب\s*طاقة)",
        re.I,
    )),
    ("ewaste_small", re.compile(
        r"(?<![a-z])(?:usb|hdmi|bluetooth|wi[\-\s]?fi|charger|adapter|router|"
        r"earphones?|headphones?|power\s*bank|thinkpad)(?![a-z])|"
        r"(?:شاحن|سماعة|راوتر)",
        re.I,
    )),
)


def match_allowlist(texts: list[str]) -> dict[str, float]:
    """Map decoded text lines strictly through ALLOWLIST_RULES; returns normalized scores."""
    counts: dict[str, int] = {}
    for line in texts:
        for cat, pat in ALLOWLIST_RULES:
            if pat.search(line):
                counts[cat] = counts.get(cat, 0) + 1
    total = sum(counts.values())
    if not total:
        return {}
    return {cat: n / total for cat, n in counts.items()}


def _text_boxes(mask: np.ndarray, min_area: int = 16, max_boxes: int = 12) -> list[tuple[int, int, int, int]]:
    h, w = mask.shape
    m2 = mask[::2, ::2]
    h2, w2 = m2.shape
    vis = np.zeros((h2, w2), dtype=np.uint8)
    nz_y, nz_x = np.nonzero(m2)
    found: list[tuple[int, int, int, int, int]] = []
    for sy, sx in zip(nz_y.tolist(), nz_x.tolist(), strict=True):
        if vis[sy, sx]:
            continue
        stack = [(sy, sx)]
        vis[sy, sx] = 1
        y0 = y1 = sy
        x0 = x1 = sx
        cnt = 0
        while stack:
            cy, cx = stack.pop()
            cnt += 1
            y0, y1 = min(y0, cy), max(y1, cy)
            x0, x1 = min(x0, cx), max(x1, cx)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h2 and 0 <= nx < w2 and m2[ny, nx] and not vis[ny, nx]:
                    vis[ny, nx] = 1
                    stack.append((ny, nx))
        if cnt * 4 >= min_area:
            bh = (y1 - y0 + 1) * 2
            px, py = max(4, int(bh * 0.35)), max(3, int(bh * 0.35))
            found.append((max(0, x0 * 2 - px), max(0, y0 * 2 - py),
                          min(w, (x1 + 1) * 2 + px), min(h, (y1 + 1) * 2 + py), cnt))
    found.sort(key=lambda b: b[4], reverse=True)
    return [b[:4] for b in found[:max_boxes]]


class LocalOcrSignal:
    """Pure-NumPy + PIL PP-OCRv4 Det + PP-OCRv5 Mobile Rec with privacy-preserving allowlist."""

    def __init__(
        self,
        det_path: str | Path | None,
        rec_path: str | Path | None,
        dict_path: str | Path = DEFAULT_DICT_PATH,
        threads: int = 2,
        limit_side: int = 640,
        min_conf: float = 0.55,
        det_session=None,
        rec_session=None,
        expected_det_sha256: str = "",
        expected_rec_sha256: str = "",
    ) -> None:
        self.det_path = str(det_path) if det_path else ""
        self.rec_path = str(rec_path) if rec_path else ""
        self.dict_path = Path(dict_path)
        self.threads = max(1, int(threads))
        self.limit_side = int(limit_side)
        self.min_conf = float(min_conf)
        self.expected_det_sha256 = expected_det_sha256.strip().lower()
        self.expected_rec_sha256 = expected_rec_sha256.strip().lower()
        self._det = det_session
        self._rec = rec_session
        self._det_in = self._rec_in = ""
        self._chars: list[str] = []
        self.health = {"status": "down", "reason": "not_loaded", "checked_at": None, "latency_ms": None}
        if det_session is not None and rec_session is not None:
            self._bind()

    @classmethod
    def from_env(cls) -> LocalOcrSignal | None:
        if not get_settings().ocr_enabled:
            return None
        ocr = cls(
            os.getenv("OCR_DET_PATH"),
            os.getenv("OCR_REC_PATH"),
            dict_path=Path(os.getenv("OCR_DICT_PATH") or DEFAULT_DICT_PATH),
            threads=int(os.getenv("OCR_THREADS", "2")),
            expected_det_sha256=os.getenv("OCR_DET_SHA256", ""),
            expected_rec_sha256=os.getenv("OCR_REC_SHA256", ""),
        )
        try:
            ocr.load()
        except Exception as exc:
            LOG.warning("OCR_ENABLED=true but load failed: %s", type(exc).__name__)
            ocr.mark_down(f"load_error:{type(exc).__name__}")
        return ocr

    @property
    def ready(self) -> bool:
        return self._det is not None and self._rec is not None and bool(self._chars)

    def load(self) -> None:
        if self.ready:
            return
        p_det = Path(self.det_path).resolve() if self.det_path else None
        p_rec = Path(self.rec_path).resolve() if self.rec_path else None
        if p_det is None or not p_det.is_file() or p_rec is None or not p_rec.is_file():
            raise ClipError("ocr model files missing")
        if not self.dict_path.is_file():
            raise ClipError("ocr dict missing")
        _verify_sha256(p_det, self.expected_det_sha256)
        _verify_sha256(p_rec, self.expected_rec_sha256)
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        self._det = ort.InferenceSession(str(p_det), sess_options=opts, providers=["CPUExecutionProvider"])
        self._rec = ort.InferenceSession(str(p_rec), sess_options=opts, providers=["CPUExecutionProvider"])
        self._bind()

    def _bind(self) -> None:
        raw = json.loads(self.dict_path.read_text(encoding="utf-8"))
        flat = [c for row in raw.get("char_rows", []) for c in row]
        self._chars = ["blank", *flat, " "]
        self._det_in = self._det.get_inputs()[0].name
        self._rec_in = self._rec.get_inputs()[0].name
        self.health = {"status": "up", "reason": "loaded", "checked_at": None, "latency_ms": None}

    def mark_down(self, reason: str) -> None:
        self.health = {"status": "down", "reason": reason, "checked_at": int(time.time()), "latency_ms": None}

    def _ctc_decode(self, logits: np.ndarray) -> str | None:
        ids = logits.argmax(axis=1)
        confs = logits.max(axis=1)
        chars, picked, prev = [], [], 0
        for idx, cf in zip(ids.tolist(), confs.tolist(), strict=True):
            if idx != 0 and idx != prev and idx < len(self._chars):
                chars.append(self._chars[idx])
                picked.append(cf)
            prev = idx
        txt = "".join(chars).strip()
        return txt if (txt and picked and float(np.mean(picked)) >= self.min_conf) else None

    def _scan_image(self, src_img: Image.Image) -> dict[str, float]:
        img = src_img if src_img.mode == "RGB" else src_img.convert("RGB")
        # Boost contrast gently only on flat low-contrast labels without mutating caller image.
        if float(np.asarray(img, dtype=np.float32).std()) < 42.0:
            img = ImageOps.autocontrast(img, cutoff=1)
        w, h = img.size
        scale = min(1.0, self.limit_side / max(1, w, h))
        rw = max(32, int(round((w * scale) / 32)) * 32)
        rh = max(32, int(round((h * scale) / 32)) * 32)
        rgb = np.asarray(img.resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        arr = (rgb - _DET_MEAN) / _DET_STD
        det_in = np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)
        prob = np.asarray(self._det.run(None, {self._det_in: det_in})[0], dtype=np.float32)[0, 0]
        sx, sy = w / rw, h / rh
        decoded: list[str] = []
        for x0, y0, x1, y1 in _text_boxes(prob > 0.22, min_area=12, max_boxes=16):
            cx0, cy0, cx1, cy1 = int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)
            if cx1 - cx0 < 8 or cy1 - cy0 < 6:
                continue
            crop = img.crop((cx0, cy0, cx1, cy1))
            cw, ch = crop.size
            tw = max(16, min(320, int(round(48 * cw / max(1, ch)))))
            c_rgb = np.asarray(crop.resize((tw, 48), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            c_arr = (c_rgb - 0.5) / 0.5
            rec_in = np.ascontiguousarray(c_arr.transpose(2, 0, 1)[None], dtype=np.float32)
            logits = np.asarray(self._rec.run(None, {self._rec_in: rec_in})[0], dtype=np.float32)[0]
            txt = self._ctc_decode(logits)
            if txt:
                decoded.append(txt)
        scores = match_allowlist(decoded)
        decoded.clear()
        return scores

    def extract_scores(
        self, prepared: PreparedImage, roi: PreparedImage | None = None
    ) -> dict[str, float]:
        """Run Det+Rec (cropped ROI first) and return ONLY allowlisted category scores."""
        if not self.ready:
            return {}
        if roi is not None:
            scores = self._scan_image(roi.image)
            if scores:
                return scores
        return self._scan_image(prepared.image)

    def selftest(self) -> dict:
        t0 = time.perf_counter()
        reason = "ok"
        if not self.ready:
            reason = "model_not_loaded"
        else:
            try:
                img = Image.linear_gradient("L").resize((64, 64)).convert("RGB")
                self.extract_scores(PreparedImage(img, "selftest"))
            except Exception as exc:
                reason = f"inference_error:{type(exc).__name__}"
        self.health = {
            "status": "up" if reason == "ok" else "down",
            "reason": reason,
            "checked_at": int(time.time()),
            "latency_ms": int((time.perf_counter() - t0) * 1000),
        }
        return self.health
