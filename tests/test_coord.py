import json

import pytest

from foot_overlay.coord import (
    CoordSettings,
    build_coord,
    cross_section,
    dumps_coord,
    line_name_problem,
    parse_video_name,
    read_coord,
    split_areas,
    write_coord,
)
from foot_overlay.counting import CountLine
from foot_overlay.session import Session

from test_lines_edit import make_session

W, H = 1280, 960


def P(text):
    return json.loads(text)


def test_video_names_give_station_and_camera():
    assert parse_video_name("ikebukuro_M115_20260601_dl.mp4") == ("ikebukuro", "M115", "")
    assert parse_video_name("赤坂見附駅_M213_半 ES2 B2F.jpg") == ("赤坂見附駅", "M213", "半 ES2 B2F")
    assert parse_video_name("v.mp4") == ("v", "", "")
    assert CoordSettings.from_dict(None, "akasaka_C102_20260601_dl.mp4").filename == "akasaka_C102"


def test_areas_split_the_image_like_the_manual_example():
    # 要領書の例（Akasaka-mitsuke_M213）: 線 (85,670)→(1117,638)
    first, second = split_areas(CountLine(85, 670, 1117, 638), W, H)
    assert first == [[1280, 632], [0, 672], [0, 0], [1280, 0]]
    assert second == [[1280, 632], [0, 672], [0, 960], [1280, 960]]


@pytest.mark.parametrize("line, first, second", [
    # 線を延ばすと上辺と下辺に当たる（縦に近い線）
    (CountLine(656, 255, 747, 425), [[519, 0], [1033, 960], [0, 960], [0, 0]],
     [[519, 0], [1033, 960], [1280, 960], [1280, 0]]),
    # 上辺と左辺（左上の角を切り取る）
    (CountLine(146, 703, 370, 432), [[727, 0], [0, 879], [0, 0]],
     [[727, 0], [0, 879], [0, 960], [1280, 960], [1280, 0]]),
])
def test_areas_for_steep_lines_match_existing_files(line, first, second):
    assert split_areas(line, W, H) == (first, second)


def test_in_direction_and_dir_idc():
    # 始点→終点が右向きの水平線。IN = 左側（画面の上）から右側（画面の下）へ
    data = build_coord([CountLine(100, 500, 1100, 500, "No.1")], W, H, CoordSettings(name="出入口1"))
    t = data["traffic_target"]
    assert (t["model_flag"], t["cam_flag"], t["name"]) == (1, 0, "出入口1")
    ln = t["count_line"][0]
    assert P(ln["line_disp_start"]) == P(ln["line_ped_start"]) == [100, 500]
    assert P(ln["line_disp_end"]) == P(ln["line_ped_end"]) == [1100, 500]
    din, dout = ln["count_dir"]
    assert (din["dir_name"], din["dir_caption"], din["dir_idc"]) == ("in", "①", 1)
    assert (dout["dir_name"], dout["dir_caption"], dout["dir_idc"]) == ("out", "②", 0)
    # area1-1 は左上の角を含む側（画面の上）。IN は上から下なので area1-1 → area1-2
    assert (din["from_area"], din["to_area"]) == ("area1-1", "area1-2")
    assert (dout["from_area"], dout["to_area"]) == ("area1-2", "area1-1")
    a, b = P(ln["in_arrow_start"]), P(ln["in_arrow_end"])
    assert b[1] > a[1] and a == P(ln["out_arrow_start"]) and P(ln["out_arrow_end"])[1] < a[1]


def test_reversed_line_swaps_from_and_to():
    t = build_coord([CountLine(1100, 500, 100, 500)], W, H, CoordSettings())["traffic_target"]
    din = t["count_line"][0]["count_dir"][0]
    assert (din["from_area"], din["to_area"]) == ("area1-2", "area1-1")


def test_cross_section_rises_from_the_line():
    section = cross_section(CountLine(85, 670, 1117, 638), H)
    assert section[0] == [85, 670] and section[3] == [1117, 638]
    assert section[1][0] == 85 and section[2][0] == 1117
    assert 670 - section[1][1] == pytest.approx(0.447 * 670 + 0.078 * H, abs=1)
    top = cross_section(CountLine(10, 20, 200, 20), H)
    assert top[1][1] == 0  # 画像の外にははみ出さない


def test_multiple_lines_and_flags():
    lines = [CountLine(432, 271, 714, 268, "※No.2", bw_flag=1), CountLine(731, 264, 908, 258, "※No.2+1")]
    t = build_coord(lines, W, H, CoordSettings(model_flag=0, cam_flag=1))["traffic_target"]
    assert [a["area_name"] for a in t["area"]] == ["area1-1", "area1-2", "area2-1", "area2-2"]
    assert [ln["flag"] for ln in t["count_line"]] == [1, 0]
    assert [ln["line_name"] for ln in t["count_line"]] == ["※No.2", "※No.2+1"]
    assert (t["model_flag"], t["cam_flag"]) == (0, 1)
    assert t["count_line"][1]["count_dir"][0]["from_area"].startswith("area2-")


def test_file_format_matches_existing_tool(tmp_path):
    path = tmp_path / "akasaka_C102_Coord.json"
    write_coord(path, [CountLine(22, 764, 1255, 844, "※No.7")], W, H, CoordSettings(name="出入口1"))
    raw = path.read_bytes()
    assert raw.startswith(b'{\r\n    "traffic_target": {\r\n        "area": [')
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\\u" not in raw
    data = json.loads(raw.decode("utf-8"))
    ln = data["traffic_target"]["count_line"][0]
    assert list(ln) == sorted(ln)  # キーは名前順
    assert all(isinstance(ln[k], str) for k in ("cross_section", "line_disp_start", "in_arrow_end"))
    assert ln["cross_section"].startswith("[[22, 764], ")
    assert raw == dumps_coord(data)


def test_roundtrip_keeps_lines_names_flags_and_direction(tmp_path):
    path = tmp_path / "x_C1_Coord.json"
    lines = [CountLine(100, 500, 1100, 520, "改札口", 1), CountLine(600, 900, 640, 300, "", 0)]
    write_coord(path, lines, W, H, CoordSettings(name="場所", model_flag=0, cam_flag=1))
    back, settings, note = read_coord(path, W, H)
    assert note == ""
    assert [(ln.x1, ln.y1, ln.x2, ln.y2, ln.bw_flag) for ln in back] == [
        (100, 500, 1100, 520, 1), (600, 900, 640, 300, 0)]
    assert [ln.name for ln in back] == ["改札口", "L2"]
    assert settings == {"name": "場所", "model_flag": 0, "cam_flag": 1, "station": "x", "camera": "C1"}


def test_reading_a_file_from_the_old_tool_follows_its_in_arrow(tmp_path):
    # 既存ツールの line_disp は IN の向きと関係なく並ぶことがある（akasaka_C102 の2本目）
    entry = {
        "count_dir": [
            {"dir_caption": "①", "dir_idc": 0, "dir_name": "in", "from_area": "area1-2", "to_area": "area1-1"},
            {"dir_caption": "②", "dir_idc": 1, "dir_name": "out", "from_area": "area1-1", "to_area": "area1-2"},
        ],
        "cross_section": "[[731, 264], [731, 72], [923, 72], [908, 258]]", "flag": 0,
        "in_arrow_end": "[812, 111]", "in_arrow_start": "[824, 170]",
        "line_disp_end": "[908, 258]", "line_disp_start": "[731, 264]", "line_name": "※No.2+1 ",
        "line_ped_end": "[915, 226]", "line_ped_start": "[726, 265]",
        "out_arrow_end": "[836, 229]", "out_arrow_start": "[824, 170]",
    }
    data = {"traffic_target": {"area": [
        {"area_name": "area1-1", "polygon": "[[1280, 245], [0, 288], [0, 0], [1280, 0]]"},
        {"area_name": "area1-2", "polygon": "[[1280, 245], [0, 288], [0, 960], [1280, 960]]"},
    ], "cam_flag": 0, "count_line": [entry], "model_flag": 1, "name": "出入口1前"}}
    path = tmp_path / "akasaka_C102_Coord.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    ln = read_coord(path, W, H)[0][0]
    assert ln.name == "※No.2+1"
    assert ln.in_direction()[1] < 0  # IN は画面の上向き（下のエリアから上のエリアへ）
    # 書き直しても IN の向き（From/To エリア）は元のまま
    out = build_coord([ln], W, H, CoordSettings())["traffic_target"]["count_line"][0]["count_dir"][0]
    assert (out["from_area"], out["to_area"]) == ("area1-2", "area1-1")


def test_reading_scales_to_a_different_image_size(tmp_path):
    path = tmp_path / "s_A1_Coord.json"
    write_coord(path, [CountLine(100, 500, 1100, 500)], W, H, CoordSettings())
    back, _, note = read_coord(path, 640, 480)
    assert note and (back[0].x1, back[0].y1, back[0].x2) == (50, 250, 550)


def test_line_name_rules():
    assert line_name_problem("改札口") == ""
    assert line_name_problem("No.1 a")
    assert line_name_problem("a,b")
    assert line_name_problem("あ" * 21)
    t = build_coord([CountLine(0, 10, 50, 10, "a b,c")], 100, 100, CoordSettings())["traffic_target"]
    assert t["count_line"][0]["line_name"] == "abc"


def test_session_saves_coord_file_and_settings(tmp_path):
    s = make_session(tmp_path)
    s.add_line(CountLine(150, 0, 150, 199, "改札口"))
    s.set_line_flag(0, 1)
    s.set_coord(CoordSettings(station="ikebukuro", camera="M115", name="出入口1", model_flag=0, cam_flag=1))
    s.save()
    path = s.dir / "ikebukuro_M115_Coord.json"
    t = json.loads(path.read_text(encoding="utf-8"))["traffic_target"]
    assert (t["name"], t["model_flag"], t["cam_flag"]) == ("出入口1", 0, 1)
    assert t["count_line"][0]["flag"] == 1
    again = Session(s.dir)
    assert again.coord == s.coord and again.lines[0].bw_flag == 1
    # 駅名・カメラ番号を変えると、前の名前のファイルは残らない
    again.set_coord(CoordSettings(station="ueno", camera="H112"))
    again.save()
    assert (s.dir / "ueno_H112_Coord.json").is_file() and not path.exists()


def test_session_imports_coord_and_count_lines_json(tmp_path):
    s = make_session(tmp_path)
    coord = tmp_path / "akasaka_C102_Coord.json"
    write_coord(coord, [CountLine(150, 0, 150, 199, "No.1", 1)], 300, 200,
                CoordSettings(name="出入口1", model_flag=0))
    s.import_lines(coord)
    assert [(ln.name, ln.bw_flag) for ln in s.lines] == [("No.1", 1)]
    assert (s.coord.station, s.coord.camera, s.coord.name, s.coord.model_flag) == ("akasaka", "C102", "出入口1", 0)
    assert (s.counts[0].in_count, s.counts[0].out_count) == (1, 1)
    from foot_overlay.counting import export_lines_json

    old = tmp_path / "count_lines.json"
    export_lines_json(old, [CountLine(10, 20, 30, 40, "旧形式")], 300, 200)
    s.import_lines(old, replace=False)
    assert [ln.name for ln in s.lines] == ["No.1", "旧形式"]
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        s.import_lines(bad)


# ---------- 手で決める値（GUIから変える項目） ----------

def _session(tmp_path):
    import numpy as np
    from foot_overlay.counting import CountLine
    from foot_overlay.session import Session
    return Session, CountLine, np


def test_override_points_and_reset(tmp_path):
    from foot_overlay.coord import line_values
    from foot_overlay.counting import CountLine
    from foot_overlay.session import Session
    s = Session.__new__(Session)
    s.width, s.height = 1280, 960
    s.lines = [CountLine(100, 400, 900, 500)]
    s.counts = []
    s.recount = lambda: None
    auto = s.coord_values(0)["line_ped"]
    s.set_coord_points(0, "line_ped", [[10, 20], [30, 40]])
    assert s.coord_values(0)["line_ped"] == [[10, 20], [30, 40]]
    assert s.is_coord_manual(0, "line_ped")
    # 線を動かしても手動の値は動かない
    s.lines[0].x1 = 200
    assert s.coord_values(0)["line_ped"] == [[10, 20], [30, 40]]
    s.reset_coord_item(0, "line_ped")
    assert not s.is_coord_manual(0, "line_ped")
    assert s.coord_values(0)["line_ped"] == line_values(s.lines[0], 1280, 960)["line_ped"] != [[10, 20], [30, 40]]
    assert auto


def test_override_validation_and_reverse():
    import pytest
    from foot_overlay.coord import check_points, parse_points
    from foot_overlay.counting import CountLine
    assert parse_points("100,200 300,400") == [[100, 200], [300, 400]]
    assert parse_points("[[1,2],[3,4]]") == [[1, 2], [3, 4]]
    with pytest.raises(ValueError):
        check_points("line_ped", [[1, 2]])
    with pytest.raises(ValueError):
        check_points("area1", [[1, 2], [3, 4]])
    ln = CountLine(0, 0, 10, 10, coord={"in_arrow": [[1, 1], [2, 2]]})
    r = ln.reversed()
    assert r.coord["out_arrow"] == [[1, 1], [2, 2]] and "in_arrow" not in r.coord
    assert CountLine(0, 0, 10, 10).reversed().coord == {}
    assert ln.scaled(2, 2).coord["in_arrow"] == [[2, 2], [4, 4]]


def test_station_table_and_duplicates(tmp_path):
    from foot_overlay.coord import convert_station, line_name_duplicates, load_station_table
    f = tmp_path / "t.json"
    f.write_text('{"convert_list":[{"jpn":"渋谷駅","eng":"shibuya"}]}', encoding="utf-8")
    table = load_station_table(f)
    assert convert_station("渋谷駅", table) == "shibuya" and convert_station("池袋", table) == "池袋"
    assert line_name_duplicates(["a", "b"]) == ""
    assert "重複" in line_name_duplicates(["a", "a"]) and "空白" in line_name_duplicates(["a", " "])


def test_confirm_images_and_still_image(tmp_path):
    import numpy as np
    from foot_overlay.counting import CountLine
    from foot_overlay.session import Session, write_result
    from foot_overlay.tracking import TrackingResult
    out = tmp_path / "赤坂見附駅_M213_半ES2_overlay"
    write_result(out, tmp_path / "赤坂見附駅_M213_半ES2.jpg", TrackingResult(np.full((480, 640, 3), 90, np.uint8), 30.0, 1), {}, 5, 10)
    s = Session(out)
    s.add_line(CountLine(100, 240, 500, 240, "L1"))
    files = s.write_confirm_images(tmp_path / "o")
    assert sorted(p.name for p in files) == sorted(["赤坂見附駅_M213_Coord.json", "赤坂見附駅_M213_RoiIm.jpg", "赤坂見附駅_M213_半ES2_CntIm.jpg", "赤坂見附駅_M213_BwIm1.jpg"])
    assert all(p.stat().st_size > 0 for p in files)
    assert s.confirm_dir() == tmp_path / "赤坂見附駅_M213_半ES2"
