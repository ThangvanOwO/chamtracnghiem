"""
Tạo 14 template JSON cho tất cả biến thể phiếu trắc nghiệm QM-2025 A4.

Layout phát hiện từ ảnh mẫu thực tế:
  - Part I: LUÔN dùng cột 10 hàng. ≤30 câu → 3 cột, 31-40 → 4 cột.
  - Part II: Blocks xếp tuần tự trái→phải, y=1189 CỐ ĐỊNH.
  - Part III: Dùng 6-block positions đã calibrate, y=1490/1522/1555 CỐ ĐỊNH.
  - SBD/Mã đề: vị trí cố định (góc trên phải).

Chạy: python gen_templates.py
Kết quả: tạo 14 file JSON trong ../templates/
"""

import json, os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "templates")

# ════════════════════════════════════════════════════════════
#  VARIANT REGISTRY
# ════════════════════════════════════════════════════════════

VARIANTS = [
    {"id": "24_06_00",       "p1": 24, "p2": 6, "p3": 0,
     "folder": "24-06-00---QM-2025---A4---Ky-kiem-tra",
     "desc": "24 TN, 6 ĐS"},

    {"id": "26_02_00_C",     "p1": 26, "p2": 2, "p3": 0,
     "folder": "26-02-00---QM-2025---A4---Ky-kiem-tra---C",
     "desc": "26 TN, 2 ĐS (variant C)"},

    {"id": "26_02_06_TL",    "p1": 26, "p2": 2, "p3": 6,
     "folder": "26-02-06-TL-QM-2025---A4---Ky-kiem-tra",
     "desc": "26 TN, 2 ĐS, 6 điền số + TL"},

    {"id": "28_00_00",       "p1": 28, "p2": 0, "p3": 0,
     "folder": "28-00-00---QM-2025---A4---Ky-kiem-tra",
     "desc": "28 TN only"},

    {"id": "28_02_00",       "p1": 28, "p2": 2, "p3": 0,
     "folder": "28-02-00---QM-2025---A4---Ky-kiem-tra",
     "desc": "28 TN, 2 ĐS"},

    {"id": "28_02_04",       "p1": 28, "p2": 2, "p3": 4,
     "folder": "28-02-04---QM-2025---A4---Ky-kiem-tra",
     "desc": "28 TN, 2 ĐS, 4 điền số"},

    {"id": "28_03_00",       "p1": 28, "p2": 3, "p3": 0,
     "folder": "28-03-00---QM-2025---A4---Ky-kiem-tra",
     "desc": "28 TN, 3 ĐS"},

    {"id": "28_04_00",       "p1": 28, "p2": 4, "p3": 0,
     "folder": "28-04-00---QM-2025---A4---Ky-kiem-tra",
     "desc": "28 TN, 4 ĐS"},

    {"id": "28_08_00",       "p1": 28, "p2": 8, "p3": 0,
     "folder": "28-08-00---QM-2025---A4---Ky-kiem-tra",
     "desc": "28 TN, 8 ĐS"},

    {"id": "30_04_06_TL",    "p1": 30, "p2": 4, "p3": 6,
     "folder": "30-04-06-TL-QM-2025---A4---Ky-kiem-tra",
     "desc": "30 TN, 4 ĐS, 6 điền số + TL"},

    {"id": "32_02_00_O",     "p1": 32, "p2": 2, "p3": 0,
     "folder": "32-02-00---QM-2025---A4---Ky-kiem-tra---O-ghi-diem",
     "desc": "32 TN, 2 ĐS (ô ghi điểm)"},

    {"id": "32_04_00",       "p1": 32, "p2": 4, "p3": 0,
     "folder": "32-04-00---QM-2025---A4---Ky-kiem-tra",
     "desc": "32 TN, 4 ĐS"},

    {"id": "40_00_00",       "p1": 40, "p2": 0, "p3": 0,
     "folder": "40-00-00---QM-2025---A4--Ky-kiem-tra",
     "desc": "40 TN only"},

    {"id": "40_04_00_TL",    "p1": 40, "p2": 4, "p3": 0,
     "folder": "40-04-00-TL---QM-2025---A4---Ky-kiem-tra",
     "desc": "40 TN, 4 ĐS + TL"},
]

# ════════════════════════════════════════════════════════════
#  LAYOUT CONSTANTS (tham chiếu từ template_default.json đã calibrate
#  + xác nhận bằng ảnh mẫu tất cả 13 biến thể)
# ════════════════════════════════════════════════════════════

WARP_W, WARP_H = 1400, 1920

# ── Part I ──
# X-positions 4 cột (chung cho mọi biến thể), step_x giữa A/B/C/D
P1_COL_X = [83, 431, 782, 1131]
P1_STEP_X = [72.3, 74, 73, 73]
P1_START_Y = 691
P1_STEP_Y = 33.1
# Layout luôn dùng cột 10 hàng:
#   ≤10 câu → 1 cột, ≤20 → 2 cột, ≤30 → 3 cột, ≤40 → 4 cột
#   Cột cuối cùng có thể ít hơn 10 hàng

# ── Part II ── (y CỐ ĐỊNH = 1189 cho mọi biến thể)
P2_START_Y = 1189
P2_STEP_X = 73
P2_STEP_Y = 33
P2_ROWS = ["a", "b", "c", "d"]
# X-positions tuần tự từ trái → phải (lấy từ layout 8-block đã calibrate)
P2_ALL_X = [82, 229, 431, 578, 782, 928, 1131, 1277]

# ── Part III ── (y CỐ ĐỊNH cho mọi biến thể)
P3_SIGN_Y = 1490
P3_COMMA_Y = 1522
P3_DIGIT_START_Y = 1555
P3_DIGIT_STEP_Y = 33.1
# 6-block positions đã calibrate (từ template_default.json)
P3_ALL_BLOCKS = [
    {"sign_x": 81,   "cols_x": [90,  124, 159, 192]},
    {"sign_x": 313,  "cols_x": [324, 357, 391, 425]},
    {"sign_x": 547,  "cols_x": [557, 591, 624, 659]},
    {"sign_x": 780,  "cols_x": [790, 823, 858, 892]},
    {"sign_x": 1013, "cols_x": [1023, 1057, 1091, 1125]},
    {"sign_x": 1247, "cols_x": [1257, 1290, 1324, 1359]},
]

# ── SBD + Mã đề ── (cùng vị trí cho mọi biến thể)
SBD_COLS_X = [1057, 1085, 1113, 1141, 1169, 1197]
MADE_COLS_X = [1292, 1321, 1345]
DIGIT_Y = [173, 206, 249, 285, 326, 363, 401, 440, 480, 517]

# Detection params
DETECTION = {
    "fill_threshold": 0.38,
    "bubble_radius": 13,
    "morph_kernel_size": 3,
    "circularity_threshold": 0.6,
    "bubble_protect_radius": 16,
}


# ════════════════════════════════════════════════════════════
#  GENERATORS
# ════════════════════════════════════════════════════════════

def _part1_columns(n_questions):
    """
    Tạo config Part I: phân bổ n câu vào cột 10 hàng.
    Luôn dùng cột 10 hàng; cột cuối có thể ít hơn.
    ≤30 câu → 3 cột; 31-40 → 4 cột.
    """
    if n_questions <= 10:
        n_cols = 1
    elif n_questions <= 20:
        n_cols = 2
    elif n_questions <= 30:
        n_cols = 3
    else:
        n_cols = 4

    cols = []
    remaining = n_questions
    q = 1
    for i in range(n_cols):
        n_rows = min(10, remaining)
        cols.append({
            "start_x": P1_COL_X[i],
            "start_y": P1_START_Y + (2 if i > 0 else 0),
            "step_x": P1_STEP_X[i],
            "step_y": P1_STEP_Y,
            "q_start": q,
            "num_rows": n_rows,
        })
        q += n_rows
        remaining -= n_rows
    return cols


def _part2_blocks(n_questions):
    """Tạo config Part II: tuần tự từ trái dùng vị trí 8-block standard."""
    if n_questions == 0:
        return []
    blocks = []
    for i in range(min(n_questions, 8)):
        blocks.append({
            "start_x": P2_ALL_X[i],
            "start_y": P2_START_Y,
            "q": i + 1,
        })
    return blocks


def _part3_blocks(n_questions):
    """Tạo config Part III: lấy n block đầu tiên từ 6-block calibrated."""
    if n_questions == 0:
        return []
    blocks = []
    for i in range(min(n_questions, 6)):
        src = P3_ALL_BLOCKS[i]
        blocks.append({
            "sign_x": src["sign_x"],
            "cols_x": list(src["cols_x"]),
            "q": i + 1,
        })
    return blocks


def generate_template(variant):
    """Tạo template dict cho 1 biến thể."""
    n1, n2, n3 = variant["p1"], variant["p2"], variant["p3"]

    p1_cols = _part1_columns(n1)
    max_rows = max(c["num_rows"] for c in p1_cols)

    template = {
        "name": f"Phiếu QM-2025 A4 — {variant['desc']}",
        "description": f"Template {variant['id']}: {n1} TN, {n2} ĐS, {n3} điền số",
        "variant_id": variant["id"],
        "variant_folder": variant["folder"],
        "version": "1.0",
        "needs_calibration": True,

        "warp": {"width": WARP_W, "height": WARP_H},
        "detection": DETECTION,

        "part1": {
            "num_rows": max_rows,
            "choices": ["A", "B", "C", "D"],
            "columns": p1_cols,
        },

        "part2": {
            "step_x": P2_STEP_X,
            "step_y": P2_STEP_Y,
            "rows": P2_ROWS,
            "blocks": _part2_blocks(n2),
        },

        "part3": {
            "sign_y": P3_SIGN_Y if n3 > 0 else 0,
            "comma_y": P3_COMMA_Y if n3 > 0 else 0,
            "digit_start_y": P3_DIGIT_START_Y if n3 > 0 else 0,
            "digit_step_y": P3_DIGIT_STEP_Y,
            "num_digit_cols": 4,
            "blocks": _part3_blocks(n3),
        },

        "sbd": {"cols_x": SBD_COLS_X, "digit_y": DIGIT_Y},
        "made": {"cols_x": MADE_COLS_X, "digit_y": DIGIT_Y},
    }

    return template


def main():
    os.makedirs(TEMPLATES_DIR, exist_ok=True)

    print(f"{'='*60}")
    print(f"  Tạo {len(VARIANTS)} template trong {TEMPLATES_DIR}")
    print(f"{'='*60}\n")

    for v in VARIANTS:
        template = generate_template(v)
        filename = f"template_{v['id']}.json"
        path = os.path.join(TEMPLATES_DIR, filename)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(template, f, ensure_ascii=False, indent=4)

        n_cols = len(template["part1"]["columns"])
        n_p2 = len(template["part2"]["blocks"])
        n_p3 = len(template["part3"]["blocks"])
        print(f"  [OK] {filename:40s}  P1={v['p1']:2d}({n_cols}col)  P2={n_p2}  P3={n_p3}")

    print(f"\n  Tổng: {len(VARIANTS)} template")
    print(f"  Dùng: python cham_variants.py --calibrate <variant> <image>")


if __name__ == "__main__":
    main()
