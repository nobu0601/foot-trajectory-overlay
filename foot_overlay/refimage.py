"""参照ツール（GUI_openCV の CountLineSettingDLL）と同じ見た目の確認用画像を作る。

出力する画像（接頭語 = [駅名]_[カメラ番号]）:
  [接頭語]_RoiIm.jpg      歩行者カウント解析設定の確認用（断面・矢印・面積方式の線・キャプション）
  [動画/画像の名前]_CntIm.jpg  カウント線の確認用（線・矢印・キャプション・mode=[x]）
  [接頭語]_BwIm<番号>.jpg  線ごとの車イス・ベビーカ解析設定の確認用（断面・矢印・エリア）

表示は参照ツールの Config.json（disp_ratio・padding_ratio・draw_bw_flag・矢印のキャプション）に従う。
色（RGB）: 追跡方式の線 (0,255,255)・断面の辺 (255,127,255)・中心線/頂点 (255,0,255)・
面積方式の線 (255,69,0)・IN の矢印 (255,192,0)・OUT の矢印 (0,255,0)・車イスエリア 青。
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LINE_THICK = 6  # OBJ_LINE_THICKNESS
CENTER_THICK = 1
NODE_SIZE = 5
NODE_THICK = 3
ARROW_PAD = 40
CONFIG_NAME = "Config.json"


def _bgr(r: int, g: int, b: int) -> tuple[int, int, int]:
    return (b, g, r)


C_COUNT = _bgr(0, 255, 255)  # line_disp（追跡方式の線）とそのキャプション
C_EDGE = _bgr(255, 127, 255)  # 断面の辺
C_NODE = _bgr(255, 0, 255)  # 断面の頂点・中心線
C_PED = _bgr(255, 69, 0)  # line_ped（面積方式の線）
C_IN = _bgr(255, 192, 0)  # IN の矢印
C_OUT = _bgr(0, 255, 0)  # OUT の矢印
C_AREA = (255, 0, 0)  # 車イスエリア（BGR で青）
C_WHITE = (255, 255, 255)


@dataclass
class RefConfig:
    disp_ratio: int = 100
    padding_ratio: int = 20
    draw_bw_flag: int = 1
    in_arrow_caption: str = "①"
    out_arrow_caption: str = "②"


def load_ref_config(folders: list[Path] | None = None) -> RefConfig:
    """参照ツールの Config.json を読む（なければ既定値）。"""
    cfg = RefConfig()
    candidates = list(folders or [])
    candidates.append(Path.cwd())
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).parent)
    if os.environ.get("LOCALAPPDATA"):
        candidates.append(Path(os.environ["LOCALAPPDATA"]) / "FootTrajectoryCounter")
    for folder in candidates:
        path = folder / CONFIG_NAME
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            cfg.disp_ratio = min(max(int(data.get("disp_ratio", cfg.disp_ratio)), 50), 200)
            cfg.padding_ratio = min(max(int(data.get("padding_ratio", cfg.padding_ratio)), 0), 50)
            cfg.draw_bw_flag = 1 if int(data.get("draw_bw_flag", cfg.draw_bw_flag)) else 0
            cfg.in_arrow_caption = str(data.get("in_arrow_caption", cfg.in_arrow_caption))
            cfg.out_arrow_caption = str(data.get("out_arrow_caption", cfg.out_arrow_caption))
        except (OSError, ValueError, TypeError):
            continue
        break
    return cfg


# ---- 文字（参照ツールは Meiryo UI の太字・MS ゴシック。無ければ代わりのフォント） ----

def _find_font(names: tuple[str, ...]) -> str | None:
    windir = os.environ.get("WINDIR", r"C:\Windows")
    for name in names:
        for folder in (Path(windir) / "Fonts", Path("/usr/share/fonts/opentype/noto"), Path("/usr/share/fonts/truetype")):
            if (folder / name).is_file():
                return str(folder / name)
    return None


@lru_cache(maxsize=16)
def _font(kind: str, size: int):
    names = {
        "meiryo": ("meiryob.ttc", "meiryo.ttc", "YuGothB.ttc", "msgothic.ttc", "NotoSansCJK-Bold.ttc"),
        "gothic": ("msgothic.ttc", "meiryo.ttc", "YuGothM.ttc", "NotoSansCJK-Regular.ttc"),
    }[kind]
    path = _find_font(names)
    if path is None:
        return None
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return None


def _put_text(img: np.ndarray, text: str, org: tuple[float, float], kind: str, scale: float, color) -> None:
    """参照ツールの _putText と同じ位置（org は文字の左・基準線）に、輪郭なしで描く。"""
    size = int(40 * scale)
    font = _font(kind, size)
    x, y = int(org[0]), int(org[1])
    if font is None:
        cv2.putText(img, text.encode("ascii", "replace").decode(), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
        return
    pil = Image.fromarray(img[:, :, ::-1])
    ImageDraw.Draw(pil).text((x, y - size // 2), text, font=font, fill=(color[2], color[1], color[0]))
    img[:, :, :] = np.asarray(pil)[:, :, ::-1]


# ---- 描画 ----

class _View:
    """元の画像の座標を、表示（拡大縮小と余白つき）の座標にする。"""

    def __init__(self, width: int, height: int, cfg: RefConfig):
        self.rw, self.rh = int(width * cfg.disp_ratio / 100), int(height * cfg.disp_ratio / 100)
        self.pw, self.ph = int(self.rw * (cfg.padding_ratio + 100) / 100), int(self.rh * (cfg.padding_ratio + 100) / 100)
        self.fx, self.fy = (self.pw - self.rw) // 2, (self.ph - self.rh) // 2
        self.ratio = cfg.disp_ratio / 100

    def base(self, frame: np.ndarray) -> np.ndarray:
        canvas = np.zeros((self.ph, self.pw, 3), np.uint8)
        canvas[self.fy:self.fy + self.rh, self.fx:self.fx + self.rw] = cv2.resize(
            frame, (self.rw, self.rh), interpolation=cv2.INTER_CUBIC)
        return canvas

    def pt(self, p) -> tuple[int, int]:
        return int(p[0] * self.ratio + self.fx), int(p[1] * self.ratio + self.fy)


def _cosine(p1, p2, p3, p4) -> float:
    a = np.subtract(p2, p1, dtype=float)
    b = np.subtract(p4, p3, dtype=float)
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float("inf") if n == 0 else float(a @ b / n)


def _caption_byte_len(text: str) -> int:
    return len(text.encode("cp932", errors="replace"))


def _center_lines(quad: list[tuple[int, int]]) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """断面の中心線2本（透視を考慮。計算できなければ辺の中点どうしを結ぶ）。"""
    pts = np.array(quad, np.float32)
    try:
        h = cv2.getPerspectiveTransform(np.array([[0, 0], [0, 1], [1, 1], [1, 0]], np.float32), pts)
        def conv(x: float, y: float) -> tuple[int, int]:
            v = h @ np.array([x, y, 1.0])
            return int(v[0] / v[2]), int(v[1] / v[2])
        return [(conv(0, 0.5), conv(1, 0.5)), (conv(0.5, 0), conv(0.5, 1))]
    except cv2.error:
        mid = lambda a, b: ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
        return [(mid(quad[0], quad[1]), mid(quad[2], quad[3])), (mid(quad[1], quad[2]), mid(quad[3], quad[0]))]


def _draw_caption(img: np.ndarray, name: str, bw: int, line_disp, draw_bw: bool) -> None:
    start, end = line_disp
    vec = (end[0] - start[0], end[1] - start[1])
    cos = _cosine(start, end, (0, 0), (1, 0))
    mode_text = f"mode=[{bw}]"

    def put(offset: tuple[int, int], mode_offset: tuple[int, int]) -> None:
        _put_text(img, name, (start[0] + offset[0], start[1] + offset[1]), "meiryo", 1, C_COUNT)
        if draw_bw:
            cv2.putText(img, mode_text, (start[0] + mode_offset[0], start[1] + mode_offset[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, C_COUNT, 2)

    if vec[1] > 0:
        if cos < 0.6:
            put((50, 0), (50, 40))
        else:
            pad = 8 * 16 if (draw_bw and _caption_byte_len(name) < 8) else _caption_byte_len(name) * 16
            shift = -pad - int((1 - cos) * 100)
            put((shift, 20), (shift, 60))
    else:
        put((-50, 20), (-50, 60))


def _draw_arrows(img: np.ndarray, in_arrow, out_arrow, origin_in, origin_out, cfg: RefConfig) -> None:
    for (s, e), origin, color, text in (
        (in_arrow, origin_in, C_IN, cfg.in_arrow_caption),
        (out_arrow, origin_out, C_OUT, cfg.out_arrow_caption),
    ):
        vec = (e[0] - s[0], e[1] - s[1])
        norm = float(np.hypot(*vec)) or 1.0
        tip = (origin[0] + vec[0], origin[1] + vec[1])
        cv2.arrowedLine(img, origin, tip, color, LINE_THICK, 8, 0, 0.4)
        _put_text(img, text, (tip[0] - 24 + ARROW_PAD * vec[0] / norm, tip[1] + ARROW_PAD * vec[1] / norm),
                  "gothic", 1.2, color)


def _shifted_area(poly: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """参照ツールの DrawCountArea と同じく、線と重ならないよう両端を少しずらす。"""
    p = [list(map(float, q)) for q in poly]
    if len(p) < 3:
        return poly

    def shift(idx: int, a: list[float], b: list[float]) -> bool:
        d = np.subtract(b, a)
        n = float(np.hypot(*d))
        if n == 0:
            return False
        p[idx] = list(np.add(p[idx], d * (2 * LINE_THICK / n)))
        return True

    if not (shift(1, p[1], p[2]) and shift(0, p[0], p[-1])):
        return poly
    return [(int(x), int(y)) for x, y in p]


def draw_reference(frame: np.ndarray, lines: list[dict], cfg: RefConfig, mode: int, name: str,
                   only: int | None = None) -> np.ndarray:
    """mode 0 = RoiIm / 1 = CntIm / 3 = BwIm（only = 描く線の番号）。

    lines の各要素: {"name", "bw_flag", "values"（Session.coord_values）}
    """
    h, w = frame.shape[:2]
    view = _View(w, h, cfg)
    img = view.base(frame)
    draw_bw = True if mode in (0, 3) else bool(cfg.draw_bw_flag)
    for index, ln in enumerate(lines):
        if mode == 3 and index != only:
            continue
        v = ln["values"]
        disp = [view.pt(p) for p in v["line_disp"]]
        ped = [view.pt(p) for p in v["line_ped"]]
        quad = [view.pt(p) for p in v["cross_section"]]
        in_a = [view.pt(p) for p in v["in_arrow"]]
        out_a = [view.pt(p) for p in v["out_arrow"]]
        full = mode in (0, 3)
        if full:
            # 断面の辺・中心線・頂点
            for i in range(4):
                cv2.line(img, quad[i], quad[(i + 1) % 4], C_EDGE, LINE_THICK, 8, 0)
            for a, b in _center_lines(quad):
                cv2.line(img, a, b, C_NODE, CENTER_THICK, 8, 0)
            for q in quad:
                cv2.circle(img, q, NODE_SIZE, C_NODE, NODE_THICK, 8, 0)
            cv2.circle(img, in_a[0], NODE_SIZE, C_IN, NODE_THICK, 8, 0)
        # 追跡方式の線とキャプション
        cv2.line(img, disp[0], disp[1], C_COUNT, LINE_THICK, 8, 0)
        _draw_caption(img, ln["name"], int(ln["bw_flag"]), disp, draw_bw)
        if full:
            cv2.line(img, ped[0], ped[1], C_PED, LINE_THICK, 8, 0)
            _draw_arrows(img, (in_a[0], in_a[1]), (out_a[0], out_a[1]), in_a[0], out_a[0], cfg)
        else:
            mid = ((ped[0][0] + ped[1][0]) // 2, (ped[0][1] + ped[1][1]) // 2)
            vec = (in_a[1][0] - in_a[0][0], in_a[1][1] - in_a[0][1])
            ovec = (out_a[1][0] - out_a[0][0], out_a[1][1] - out_a[0][1])
            _draw_arrows(img, (mid, (mid[0] + vec[0], mid[1] + vec[1])),
                         (mid, (mid[0] + ovec[0], mid[1] + ovec[1])), mid, mid, cfg)
        if mode == 3:
            for poly in v["area"]:
                pts = _shifted_area([view.pt(p) for p in poly])
                for i in range(len(pts)):
                    cv2.line(img, pts[i], pts[(i + 1) % len(pts)], C_AREA, LINE_THICK, 8, 0)
    _put_text(img, name, (5, 30), "gothic", 1, C_WHITE)
    return img


def save_jpeg(path: Path, img: np.ndarray, quality: int = 95) -> None:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"画像のエンコードに失敗しました: {path}")
    path.write_bytes(buf.tobytes())
