"""通行量解析システムのカウント線設定ファイル（[駅名]_[カメラ番号]_Coord.json）の書き出し・読み込み。

形式は「通行量解析システム要領書」2.2 のカウント線設定ツールの出力に合わせる。

  line_disp_*    追跡方式（model_flag=1）で使うカウント線。このツールで引いた線をそのまま書く
  line_ped_*     面積方式（model_flag=0）で使うカウント線。このツールでは line_disp と同じ線を書く
  count_dir      向き別の情報。dir_idc は line_ped の始点→終点を見て、右から左への移動が 0、その逆が 1
  area           車イス・ベビーカの追跡方式で使う From/To エリア。線を画像の端まで延ばして画像を2つに分ける
  cross_section  線の上に人の背丈ぶん立ち上げた四角形（断面）
  in/out_arrow   断面の中心から IN / OUT の向きに引いた矢印
  flag           線ごとの車イス・ベビーカ解析の対象(0)/対象外(1)
  cam_flag       カメラの車イス・ベビーカ解析の対象(0)/対象外(1)
  model_flag     人数カウントの方式（0: 面積方式、1: 追跡方式）

このツールの IN は「始点→終点を向いて左側から右側へ通過すること」なので、
line_ped を同じ向きで書くと IN の dir_idc は 1、OUT は 0 になる。
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .counting import CountLine

COORD_SUFFIX = "_Coord.json"
NAME_MAX = 20  # カウント線名称の最大文字数（要領書 2.2 (5)）
MODEL_AREA, MODEL_TRACK = 0, 1

# 断面（cross_section）の高さ = 線の端に立つ人の背丈の目安（画像の高さに対する割合）。
# 既存のカウント線設定ファイル（約3,900本）の断面の高さを、線の端の y 座標で直線近似した値
HEIGHT_SLOPE, HEIGHT_BASE = 0.447, 0.078
# 矢印の長さ = 線の長さ × ARROW_RATIO（ARROW_MIN～ARROW_MAX px）
ARROW_RATIO, ARROW_MIN, ARROW_MAX = 0.2, 40.0, 120.0
_BAD_FILE_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


@dataclass
class CoordSettings:
    """カウント線設定ファイルのカメラ単位の設定。"""

    station: str = ""  # 駅名（例: ikebukuro）。ファイル名に使う
    camera: str = ""  # カメラ番号（例: M115）。ファイル名に使う
    name: str = ""  # カメラ・場所の名前（例: 出入口1）
    model_flag: int = MODEL_TRACK
    cam_flag: int = 0

    @classmethod
    def from_dict(cls, d: dict | None, video: str = "") -> "CoordSettings":
        station, camera, name = parse_video_name(video)
        d = d or {}
        return cls(
            station=str(d.get("station", station)),
            camera=str(d.get("camera", camera)),
            name=str(d.get("name", name)),
            model_flag=MODEL_AREA if int(d.get("model_flag", MODEL_TRACK)) == MODEL_AREA else MODEL_TRACK,
            cam_flag=1 if int(d.get("cam_flag", 0)) else 0,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def filename(self) -> str:
        return coord_filename(self.station, self.camera)


def parse_video_name(name: str) -> tuple[str, str, str]:
    """動画名から (駅名, カメラ番号, カメラ名) を推定する。

    ikebukuro_M115_20260601_dl.mp4 → ("ikebukuro", "M115", "")
    赤坂見附駅_M213_半 ES2 B2F.jpg  → ("赤坂見附駅", "M213", "半 ES2 B2F")
    """
    stem = Path(name).name.split(".")[0] if name else ""
    parts = stem.split("_")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        return stem, "", ""
    rest = parts[2:]
    if not rest or re.fullmatch(r"\d{8}", rest[0]) or rest == ["dl"]:
        return parts[0], parts[1], ""
    return parts[0], parts[1], "_".join(rest)


STATION_TABLE_NAME = "StationNameTable.json"


def load_station_table(path: Path) -> dict[str, str]:
    """駅名変換表（{"convert_list": [{"jpn": "渋谷駅", "eng": "shibuya"}, ...]}）を {和名: 英名} で返す。"""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return {str(e["jpn"]): str(e["eng"]) for e in data.get("convert_list", []) if "jpn" in e and "eng" in e}


def default_station_table() -> Path | None:
    """既定の駅名変換表（実行場所・exe の隣・利用者ごとの設定フォルダの順に探す）。"""
    import os
    import sys

    folders = [Path.cwd(), Path(sys.argv[0]).resolve().parent if sys.argv and sys.argv[0] else Path.cwd()]
    if getattr(sys, "frozen", False):
        folders.append(Path(sys.executable).parent)
    if os.environ.get("LOCALAPPDATA"):
        folders.append(Path(os.environ["LOCALAPPDATA"]) / "FootTrajectoryCounter")
    for folder in folders:
        if (folder / STATION_TABLE_NAME).is_file():
            return folder / STATION_TABLE_NAME
    return None


def convert_station(station: str, table: dict[str, str] | None) -> str:
    """和名の駅名を駅名変換表で英名にする（表になければそのまま）。"""
    return (table or {}).get(station, station)


def coord_filename(station: str, camera: str) -> str:
    parts = [_BAD_FILE_CHARS.sub("", p).strip() for p in (station, camera)]
    return "_".join(p for p in parts if p) or "camera"


def coord_name(station: str, camera: str) -> str:
    return coord_filename(station, camera) + COORD_SUFFIX


def find_coord_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.glob(f"*{COORD_SUFFIX}") if p.is_file())


def line_name_problem(name: str) -> str:
    """カウント線名称が要領書の決まりに合わなければ理由を返す（合っていれば空）。"""
    if len(name) > NAME_MAX:
        return f"カウント線名称は{NAME_MAX}文字以内にしてください（いま {len(name)} 文字）。"
    if " " in name or "," in name:
        return "カウント線名称に半角スペースと「,」は使えません。"
    return ""


def line_name_duplicates(names: list[str]) -> str:
    """カウント線名称の重複・空欄の理由を返す（問題がなければ空）。"""
    seen: set[str] = set()
    for name in names:
        n = name.strip()
        if not n:
            return "カウント線の名称に空白文字のみが設定されています。"
        if n in seen:
            return "カウント線の名称に重複があります。"
        seen.add(n)
    return ""


def sanitize_line_name(name: str) -> str:
    return name.replace(" ", "").replace(",", "")[:NAME_MAX]


# ---- 図形 ----


def _border_points(line: CountLine, w: int, h: int) -> list[tuple[float, float]]:
    """線を両方向に延ばしたとき、画像の外枠（0～w, 0～h）と交わる点。"""
    (x1, y1), (x2, y2) = line.p1, line.p2
    dx, dy = x2 - x1, y2 - y1
    out: list[tuple[float, float]] = []
    eps = 1e-9
    if abs(dx) > eps:
        for x in (0.0, float(w)):
            y = y1 + (x - x1) * dy / dx
            if -eps <= y <= h + eps:
                out.append((x, min(max(y, 0.0), float(h))))
    if abs(dy) > eps:
        for y in (0.0, float(h)):
            x = x1 + (y - y1) * dx / dy
            if -eps <= x <= w + eps:
                out.append((min(max(x, 0.0), float(w)), y))
    uniq: list[tuple[float, float]] = []
    for p in out:
        if all(math.dist(p, q) > 1e-6 for q in uniq):
            uniq.append(p)
    return uniq


def _edge(p: tuple[int, int], w: int, h: int) -> int:
    """外枠のどの辺にあるか（0: 上, 1: 右, 2: 下, 3: 左。角は先に当たる辺）。"""
    x, y = p
    if y == 0:
        return 0
    if x == w:
        return 1
    if y == h:
        return 2
    return 3


def _perimeter(p: tuple[int, int], w: int, h: int) -> int:
    """左上の角から時計回り（画面上）に外枠をたどった道のり。"""
    x, y = p
    edge = _edge(p, w, h)
    return (x, w + y, w + h + (w - x), 2 * w + h + (h - y))[edge]


def split_areas(line: CountLine, w: int, h: int) -> tuple[list[list[int]], list[list[int]]]:
    """線を延ばして画像を2つに分けたエリア（どちらも最初の2点が分け目）。

    1つ目のエリアは、分け目の2点目から時計回りに外枠をたどる側（画像の左上の角を含む側）。
    分け目の座標は既存の設定ファイルと同じく小数点以下を切り捨てる。
    """
    pts = _border_points(line, w, h)
    if len(pts) < 2:
        raise ValueError("長さのない線からエリアは作れません。")
    cut = [(math.floor(x + 1e-6), math.floor(y + 1e-6)) for x, y in pts[:2]]
    q1, q2 = sorted(cut, key=lambda p: _edge(p, w, h))
    corners = [(0, 0), (w, 0), (w, h), (0, h)]
    total = 2 * (w + h)

    def walk(start: tuple[int, int], end: tuple[int, int], clockwise: bool) -> list[tuple[int, int]]:
        s, e = _perimeter(start, w, h), _perimeter(end, w, h)
        span = (e - s) % total if clockwise else (s - e) % total
        found = []
        for c in corners:
            pc = _perimeter(c, w, h)
            dist = (pc - s) % total if clockwise else (s - pc) % total
            if 0 < dist < span:
                found.append((dist, c))
        return [c for _, c in sorted(found)]

    first = [q1, q2, *walk(q2, q1, True)]
    second = [q1, q2, *walk(q2, q1, False)]
    return [list(p) for p in first], [list(p) for p in second]


def person_height(y: float, h: int) -> float:
    """画像の y の位置に立つ人の背丈の目安（px）。"""
    return h * (HEIGHT_SLOPE * y / h + HEIGHT_BASE)


def cross_section(line: CountLine, h: int) -> list[list[int]]:
    """線の両端から真上に人の背丈ぶん立ち上げた四角形 [始点, 始点の上, 終点の上, 終点]。"""
    a = (round(line.x1), round(line.y1))
    b = (round(line.x2), round(line.y2))

    def top(p: tuple[int, int]) -> list[int]:
        return [p[0], max(0, round(p[1] - person_height(p[1], h)))]

    return [list(a), top(a), top(b), list(b)]


def _diagonal_center(q: list[list[int]]) -> tuple[float, float]:
    """四角形の対角線の交点（つぶれた四角形なら頂点の平均）。"""
    (ax, ay), (bx, by), (cx, cy), (dx, dy) = q
    d1, d2 = (cx - ax, cy - ay), (dx - bx, dy - by)
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return (ax + bx + cx + dx) / 4, (ay + by + cy + dy) / 4
    t = ((bx - ax) * d2[1] - (by - ay) * d2[0]) / den
    return ax + t * d1[0], ay + t * d1[1]


def _text(value) -> str:
    return json.dumps(value)


# ---- 線ごとの項目（自動で決める値と、手で決めた値） ----

# 手で決められる項目。CountLine.coord に、このキーで手で決めた値を持つ（ないキーは自動で決める）
#   line_ped / in_arrow / out_arrow: [[x, y], [x, y]]（始点, 終点）
#   cross_section: [[x, y]] × 4
#   area: [area○-1 の多角形, area○-2 の多角形]
#   count_dir: [IN, OUT] の dict（dir_caption, dir_idc, dir_name, from_area, to_area）。
#              from_area / to_area はその線のエリアの番号（1 = area○-1、2 = area○-2）
#   line_disp_swap: True なら line_disp を終点→始点の順に書く（線の位置と IN の向きは変わらない）
OVERRIDE_KEYS = ("line_ped", "area", "cross_section", "in_arrow", "out_arrow", "count_dir")  # 自動で決める順
# 画面で座標を編集する項目（area1 / area2 は area の1つ目・2つ目）
POINT_ITEMS = ("line_disp", "line_ped", "cross_section", "in_arrow", "out_arrow", "area1", "area2")
POINT_COUNTS = {"line_disp": 2, "line_ped": 2, "cross_section": 4, "in_arrow": 2, "out_arrow": 2}


def _centroid(poly) -> np.ndarray:
    return np.mean(np.asarray(poly, dtype=np.float64), axis=0)


def auto_count_dir(line: CountLine, ped: list, areas: list) -> list[dict]:
    """向き別の情報を、線の IN の向き・面積方式の線・エリアから決める。

    dir_idc: line_ped の始点→終点を見て、右から左への移動が 0、その逆が 1（要領書 2.2）。
    From/To: IN は線の A 側（始点→終点を向いて左側）から B 側への移動。
    """
    n = np.array(line.in_direction())
    d = np.asarray(ped[1], dtype=np.float64) - np.asarray(ped[0], dtype=np.float64)
    right = np.array([-d[1], d[0]])  # 画像の座標（y が下向き）で、進む向きの右手側
    idc_in = 0 if float(n @ right) < 0 else 1
    first_is_a = line.signed_distance(_centroid(areas[0])[None, :])[0] < 0
    src, dst = (1, 2) if first_is_a else (2, 1)
    return [
        {"dir_caption": "①", "dir_idc": idc_in, "dir_name": "in", "from_area": src, "to_area": dst},
        {"dir_caption": "②", "dir_idc": 1 - idc_in, "dir_name": "out", "from_area": dst, "to_area": src},
    ]


def line_values(line: CountLine, width: int, height: int, coord: dict | None = None) -> dict:
    """線1本分の、ファイルに書く値（手で決めた値があればそれ、なければ自動で決めた値）。

    自動で決める値は、手で決めた値に合わせる（例: 断面を手で決めたら、矢印はその断面の中心から引く）。
    """
    coord = line.coord if coord is None else coord
    ln = CountLine(round(line.x1), round(line.y1), round(line.x2), round(line.y2))
    v: dict = {"line_disp": [[int(ln.x1), int(ln.y1)], [int(ln.x2), int(ln.y2)]]}
    if coord.get("line_disp_swap"):
        v["line_disp"].reverse()
    v["line_ped"] = coord.get("line_ped") or [list(p) for p in v["line_disp"]]
    v["area"] = coord.get("area") or list(split_areas(ln, width, height))
    v["cross_section"] = coord.get("cross_section") or cross_section(ln, height)
    cx, cy = _diagonal_center(v["cross_section"])
    nx, ny = ln.in_direction()
    size = min(ARROW_MAX, max(ARROW_MIN, ARROW_RATIO * ln.length()))
    start = [round(cx), round(cy)]
    v["in_arrow"] = coord.get("in_arrow") or [start, [round(cx + nx * size), round(cy + ny * size)]]
    v["out_arrow"] = coord.get("out_arrow") or [list(start), [round(cx - nx * size), round(cy - ny * size)]]
    v["count_dir"] = coord.get("count_dir") or auto_count_dir(ln, v["line_ped"], v["area"])
    return v


def item_points(values: dict, item: str) -> list[list[int]]:
    if item in ("area1", "area2"):
        return values["area"][int(item[-1]) - 1]
    return values[item]


def with_item_points(coord: dict, values: dict, item: str, points: list) -> dict:
    """item の座標を points にした、手で決めた値（line_disp は線そのものなので扱わない）。"""
    check_points(item, points)
    out = json.loads(json.dumps(coord))
    if item in ("area1", "area2"):
        areas = json.loads(json.dumps(values["area"]))
        areas[int(item[-1]) - 1] = points
        out["area"] = areas
    else:
        out[item] = points
    return out


def parse_points(text: str) -> list[list[int]]:
    """「[[100, 200], [300, 400]]」や「100,200 300,400」のような文字列を座標の並びにする。"""
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    if not numbers or len(numbers) % 2:
        raise ValueError("座標は x, y の組で入力してください（例: [[100, 200], [300, 400]]）。")
    values = [round(float(n)) for n in numbers]
    return [[values[i], values[i + 1]] for i in range(0, len(values), 2)]


def check_points(item: str, points: list) -> None:
    need = POINT_COUNTS.get(item)
    if need is not None and len(points) != need:
        raise ValueError(f"{item} は {need} 点で指定してください（いま {len(points)} 点）。")
    if item in ("area1", "area2") and len(points) < 3:
        raise ValueError("エリアは3点以上の多角形で指定してください。")
    if item != "cross_section" and need == 2 and points[0] == points[1]:
        raise ValueError(f"{item} の始点と終点が同じです。")


def check_count_dir(dirs: list[dict]) -> None:
    if len(dirs) != 2:
        raise ValueError("count_dir は IN と OUT の2つが必要です。")
    for d in dirs:
        if not str(d.get("dir_caption", "")).strip() or not str(d.get("dir_name", "")).strip():
            raise ValueError("dir_caption と dir_name は空にできません。")
        if d.get("dir_idc") not in (0, 1):
            raise ValueError("dir_idc は 0 か 1 です。")
        if d.get("from_area") not in (1, 2) or d.get("to_area") not in (1, 2):
            raise ValueError("from_area / to_area は、その線のエリア（area○-1 か area○-2）を選んでください。")
        if d["from_area"] == d["to_area"]:
            raise ValueError("from_area と to_area が同じです。")


# ---- 書き出し ----


def build_coord(lines: list[CountLine], width: int, height: int, settings: CoordSettings) -> dict:
    """カウント線を、カウント線設定ファイルの中身（dict）にする。"""
    areas: list[dict] = []
    count_line: list[dict] = []
    for i, src in enumerate(lines, start=1):
        v = line_values(src, width, height)
        names = (f"area{i}-1", f"area{i}-2")
        areas += [{"area_name": names[0], "polygon": _text(v["area"][0])},
                  {"area_name": names[1], "polygon": _text(v["area"][1])}]
        (disp_s, disp_e), (ped_s, ped_e) = v["line_disp"], v["line_ped"]
        count_line.append({
            "count_dir": [{**d, "from_area": names[d["from_area"] - 1], "to_area": names[d["to_area"] - 1]}
                          for d in v["count_dir"]],
            "cross_section": _text(v["cross_section"]),
            "flag": 1 if src.bw_flag else 0,
            "in_arrow_end": _text(v["in_arrow"][1]),
            "in_arrow_start": _text(v["in_arrow"][0]),
            "line_disp_end": _text(disp_e),
            "line_disp_start": _text(disp_s),
            "line_name": sanitize_line_name(src.label(i - 1)),
            "line_ped_end": _text(ped_e),
            "line_ped_start": _text(ped_s),
            "out_arrow_end": _text(v["out_arrow"][1]),
            "out_arrow_start": _text(v["out_arrow"][0]),
        })
    return {"traffic_target": {
        "area": areas,
        "cam_flag": settings.cam_flag,
        "count_line": count_line,
        "model_flag": settings.model_flag,
        "name": settings.name,
    }}


def dumps_coord(data: dict) -> bytes:
    """既存の設定ファイルと同じ書式（キーの名前順・4字下げ・CRLF・UTF-8）のバイト列。"""
    text = json.dumps(data, ensure_ascii=False, indent=4, sort_keys=True)
    return text.replace("\n", "\r\n").encode("utf-8")


def write_coord(path: Path, lines: list[CountLine], width: int, height: int, settings: CoordSettings) -> None:
    """カウント線設定ファイルを書く（書きかけのファイルが残らないよう、一時ファイルから置き換える）。"""
    payload = dumps_coord(build_coord(lines, width, height, settings))
    fd, tmp = tempfile.mkstemp(prefix=".coord-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ---- 読み込み ----


def is_coord(data) -> bool:
    return isinstance(data, dict) and isinstance(data.get("traffic_target"), dict)


def _point(value) -> list[float]:
    return json.loads(value) if isinstance(value, str) else list(value)


def read_coord(path: Path, width: int, height: int) -> tuple[list[CountLine], dict, str]:
    """カウント線設定ファイルを読む。戻り値は (線, カメラ単位の設定, 利用者向けの注意書き)。

    線は line_disp（追跡方式の線）を使い、IN の矢印の向きに合わせて始点と終点を並べる。
    ほかの項目（line_ped・断面・矢印・エリア・count_dir）は、自動で決める値と違えば手で決めた値として残す
    （読み込んで書き出しても、ファイルの中身が変わらないように）。
    エリアの大きさが画像と違えば、座標を大きさの比で合わせる。
    """
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not is_coord(data):
        raise ValueError("カウント線設定ファイル（traffic_target）ではありません。")
    target = data["traffic_target"]
    polygons = {a["area_name"]: _point(a["polygon"]) for a in target.get("area", [])}
    corners = [p for poly in polygons.values() for p in poly]
    sx = sy = 1.0
    note = ""
    if corners:
        src_w, src_h = max(p[0] for p in corners), max(p[1] for p in corners)
        if src_w > 0 and src_h > 0 and (src_w, src_h) != (width, height):
            sx, sy = width / src_w, height / src_h
            note = f"画像の大きさが違うため（{src_w}×{src_h} → {width}×{height}）、座標を拡大・縮小しました。"
    lines = []
    for entry in target.get("count_line", []):
        s, e = _point(entry["line_disp_start"]), _point(entry["line_disp_end"])
        ln = CountLine(s[0] * sx, s[1] * sy, e[0] * sx, e[1] * sy, str(entry.get("line_name", "")).strip(),
                       bw_flag=1 if int(entry.get("flag", 0)) else 0)
        if ln.length() == 0:
            continue
        if _in_vector_disagrees(ln, entry, polygons, sx, sy):
            ln = ln.reversed()
        ln.coord = _file_overrides(ln, entry, polygons, len(lines) + 1, width, height, sx, sy)
        lines.append(ln)
    settings: dict = {
        "name": str(target.get("name", "")),
        "model_flag": int(target.get("model_flag", MODEL_TRACK)),
        "cam_flag": int(target.get("cam_flag", 0)),
    }
    match = re.fullmatch(r"(.+)_([^_]+)", path.name[: -len(COORD_SUFFIX)]) if path.name.endswith(COORD_SUFFIX) else None
    if match:
        settings["station"], settings["camera"] = match.groups()
    return lines, settings, note


def _file_values(entry: dict, polygons: dict, index: int, sx: float, sy: float) -> dict:
    """ファイルの1本分の値を、CountLine.coord と同じ形にする（読めない項目は入れない）。"""
    scaled = (sx, sy) != (1.0, 1.0)

    def pts(values) -> list[list]:
        return [[round(x * sx), round(y * sy)] if scaled else [x, y] for x, y in values]

    out: dict = {}
    try:
        for key in ("line_ped", "in_arrow", "out_arrow"):
            if f"{key}_start" in entry and f"{key}_end" in entry:
                out[key] = pts([_point(entry[f"{key}_start"]), _point(entry[f"{key}_end"])])
        if "cross_section" in entry:
            section = pts(_point(entry["cross_section"]))
            if len(section) == 4:
                out["cross_section"] = section
    except (TypeError, ValueError):
        pass
    names = (f"area{index}-1", f"area{index}-2")
    if all(n in polygons for n in names):
        out["area"] = [pts(polygons[n]) for n in names]
    dirs = []
    for d in entry.get("count_dir", []):
        refs = []
        for key in ("from_area", "to_area"):
            m = re.fullmatch(r"area(\d+)-([12])", str(d.get(key, "")))
            refs.append(int(m.group(2)) if m and int(m.group(1)) == index else None)
        dirs.append({"dir_caption": str(d.get("dir_caption", "")), "dir_idc": d.get("dir_idc"),
                     "dir_name": str(d.get("dir_name", "")), "from_area": refs[0], "to_area": refs[1]})
    try:
        check_count_dir(dirs)
        out["count_dir"] = dirs
    except ValueError:
        pass
    return out


def _file_overrides(ln: CountLine, entry: dict, polygons: dict, index: int, width: int, height: int,
                    sx: float, sy: float) -> dict:
    """ファイルの値のうち、自動で決める値と違うものだけを手で決めた値として返す。"""
    found = _file_values(entry, polygons, index, sx, sy)
    coord: dict = {}
    try:
        start = _point(entry["line_disp_start"])
        if [round(start[0] * sx), round(start[1] * sy)] == [round(ln.x2), round(ln.y2)] and ln.length() > 0:
            coord["line_disp_swap"] = True  # ファイルの線は、IN の向きから見て終点→始点の順に書かれている
    except (KeyError, TypeError, ValueError):
        pass
    for key in OVERRIDE_KEYS:  # 自動の値はほかの手で決めた値で変わるので、決める順に比べる
        if key in found and found[key] != line_values(ln, width, height, coord)[key]:
            coord[key] = found[key]
    return coord


def _in_vector_disagrees(ln: CountLine, entry: dict, polygons: dict, sx: float, sy: float) -> bool:
    """ファイルの IN の向きが、ln の IN（法線の向き）と逆か。"""
    n = np.array(ln.in_direction())
    if "in_arrow_start" in entry and "in_arrow_end" in entry:
        a, b = _point(entry["in_arrow_start"]), _point(entry["in_arrow_end"])
        v = np.array([(b[0] - a[0]) * sx, (b[1] - a[1]) * sy])
        if np.hypot(*v) > 0:
            return float(v @ n) < 0
    for d in entry.get("count_dir", []):
        if d.get("dir_name") == "in" and d.get("from_area") in polygons:
            centre = np.mean(polygons[d["from_area"]], axis=0) * [sx, sy]
            return ln.signed_distance(centre[None, :])[0] > 0  # From エリアが B 側なら逆
    return False
