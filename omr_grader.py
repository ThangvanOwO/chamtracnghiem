"""
==========================================================================
 HỆ THỐNG CHẤM BÀI TRẮC NGHIỆM OMR (Optical Mark Recognition)
 Phiếu trắc nghiệm Việt Nam - OpenCV thuần (không Deep Learning)
==========================================================================
Cấu trúc phiếu:
  - Phần I  : 40 câu ABCD, 4 cột x 10 hàng
  - Phần II : 8 câu, mỗi câu a/b/c/d x Đúng/Sai
  - Phần III: 6 câu điền số (dấu trừ, dấu phẩy, 4 cột số 0-9)

Tọa độ bubble đã calibrate bằng HoughCircles trên ảnh warped 1400x1920.

Chống nhiễu chữ in (A, B, C, D, số thứ tự...) — 3 LỚP BẢO VỆ:
  LỚP 1) erase_printed_text(): tô TRẮNG chữ in trên ảnh warped TRƯỚC threshold
         → Xóa mạnh vùng rộng nhưng BẢO VỆ bubble bằng lỗ tròn (punch-holes)
  LỚP 2) Morphological opening: loại nét mảnh còn sót (viền, stroke nhỏ)
  LỚP 3) mask_printed_text(): tô ĐEN vùng text trên threshold (safety net)
"""

import cv2
import numpy as np
import os

# ╔════════════════════════════════════════════════════════════════════════╗
# ║                        CẤU HÌNH CHUNG                               ║
# ╚════════════════════════════════════════════════════════════════════════╝

# --- Kích thước ảnh warped (sau perspective transform) ---
WARP_WIDTH = 1400
WARP_HEIGHT = 1920

# --- Tham số phát hiện bubble ---
# Ngưỡng tỷ lệ pixel đen / tổng pixel trong vòng tròn
# Bubble rỗng (viền) ~0.05-0.12 trên ảnh cleaned
# Bubble đã tô        ~0.45-0.85
# Chỉnh trong khoảng 0.28 - 0.45 tùy chất lượng in/scan
FILL_THRESHOLD = 0.35

# Bán kính bubble (pixel trên ảnh warped, đo từ HoughCircles ~11-14)
BUBBLE_RADIUS = 13

# Kích thước kernel morphological opening (LỚP 2) để loại nét chữ in
# Kernel 5x5 loại nét < 5px (chữ in ~2-3px, viền bubble ~2px)
# === CHỈNH KERNEL Ở ĐÂY === (5=an toàn, 7=mạnh hơn nhưng có thể phá bubble nhạt)
MORPH_KERNEL_SIZE = 5

# Ngưỡng circularity (hình tròn = 1.0, chữ cái < 0.5)
# Bubble tô đặc: circularity ~0.7-1.0
# Chữ cái A,B,C,D: circularity ~0.2-0.5
# === CHỈNH CIRCULARITY Ở ĐÂY === (0=tắt, 0.4-0.7=lọc text, >0.7=quá strict)
CIRCULARITY_THRESHOLD = 0.6

# Bán kính vùng bảo vệ bubble khi xóa text (LỚP 1)
# Phải >= BUBBLE_RADIUS để không xóa vào bubble
# +3px margin an toàn cho sai lệch warp nhẹ
BUBBLE_PROTECT_RADIUS = BUBBLE_RADIUS + 3

# ╔════════════════════════════════════════════════════════════════════════╗
# ║              TỌA ĐỘ PHẦN I - 40 câu ABCD (4 cột x 10 hàng)        ║
# ╚════════════════════════════════════════════════════════════════════════╝
# start_x, start_y: tâm bubble đầu tiên (lựa chọn A, câu 1 của cột)
# step_x: khoảng cách ngang giữa A→B→C→D (~73px)
# step_y: khoảng cách dọc giữa các câu (~33px)
PART1_COLS = [
    {"start_x": 83,   "start_y": 691, "step_x": 72.3, "step_y": 33.1, "q_start": 1},   # Cột 1: Q1-Q10
    {"start_x": 431,  "start_y": 693, "step_x": 74,   "step_y": 33.1, "q_start": 11},  # Cột 2: Q11-Q20
    {"start_x": 782,  "start_y": 693, "step_x": 73,   "step_y": 33.1, "q_start": 21},  # Cột 3: Q21-Q30
    {"start_x": 1131, "start_y": 693, "step_x": 73,   "step_y": 33.1, "q_start": 31},  # Cột 4: Q31-Q40
]
PART1_NUM_ROWS = 10
PART1_CHOICES = ["A", "B", "C", "D"]

# ╔════════════════════════════════════════════════════════════════════════╗
# ║       TỌA ĐỘ PHẦN II - 8 câu x (a/b/c/d) x (Đúng/Sai)           ║
# ╚════════════════════════════════════════════════════════════════════════╝
# Mỗi block: start_x = tâm cột Đúng, start_x + step = tâm cột Sai
PART2_BLOCKS = [
    {"start_x": 82,   "start_y": 1189, "q": 1},
    {"start_x": 229,  "start_y": 1189, "q": 2},
    {"start_x": 431,  "start_y": 1189, "q": 3},
    {"start_x": 578,  "start_y": 1189, "q": 4},
    {"start_x": 782,  "start_y": 1189, "q": 5},
    {"start_x": 928,  "start_y": 1189, "q": 6},
    {"start_x": 1131, "start_y": 1189, "q": 7},
    {"start_x": 1277, "start_y": 1189, "q": 8},
]
PART2_STEP_X = 73   # Khoảng cách Đúng → Sai
PART2_STEP_Y = 33   # Khoảng cách a → b → c → d
PART2_ROWS = ["a", "b", "c", "d"]

# ╔════════════════════════════════════════════════════════════════════════╗
# ║      TỌA ĐỘ PHẦN III - 6 câu điền số (dấu trừ, phẩy, 4 cột 0-9) ║
# ╚════════════════════════════════════════════════════════════════════════╝
# Mỗi câu: sign_x = tâm bubble dấu trừ, cols_x = [4 tâm cột số]
PART3_BLOCKS = [
    {"sign_x": 73,   "cols_x": [82,  116, 151, 184],  "q": 1},
    {"sign_x": 305,  "cols_x": [316, 349, 383, 417],  "q": 2},
    {"sign_x": 539,  "cols_x": [549, 583, 616, 651],  "q": 3},
    {"sign_x": 772,  "cols_x": [782, 815, 850, 884],  "q": 4},
    {"sign_x": 1005, "cols_x": [1015, 1049, 1083, 1117], "q": 5},
    {"sign_x": 1239, "cols_x": [1249, 1282, 1316, 1351], "q": 6},
]
PART3_SIGN_Y = 1490         # Hàng dấu trừ (-)
PART3_COMMA_Y = 1522        # Hàng dấu phẩy (.)
PART3_DIGIT_START_Y = 1555  # Hàng chữ số 0
PART3_DIGIT_STEP_Y = 33.1   # Bước giữa các hàng 0→1→...→9
PART3_NUM_DIGIT_COLS = 4

# ╔════════════════════════════════════════════════════════════════════════╗
# ║     TỌA ĐỘ SỐ BÁO DANH (6 chữ số) + MÃ ĐỀ (3 chữ số)            ║
# ╚════════════════════════════════════════════════════════════════════════╝
# Vùng góc trên bên phải, mỗi cột có 10 bubble (digits 0-9)
# Tọa độ x cho từng cột (calibrated bằng HoughCircles)
SBD_COLS_X = [1057, 1085, 1113, 1141, 1169, 1197]  # 6 cột Số báo danh
MADE_COLS_X = [1292, 1321, 1345]                     # 3 cột Mã đề
# Tọa độ y cho hàng digit 0-9 (không đều nên dùng mảng tường minh)
SBD_MADE_DIGIT_Y = [173, 206, 249, 285, 326, 363, 401, 440, 480, 517]

# ╔════════════════════════════════════════════════════════════════════════╗
# ║    VÙNG CHỮ IN CẦN XÓA (aggressive — dùng với bubble protection)  ║
# ╚════════════════════════════════════════════════════════════════════════╝
# Mỗi vùng (x1, y1, x2, y2) sẽ bị xóa trắng/đen, NGOẠI TRỪ vùng tròn
# quanh mỗi bubble center (punch-holes). Nhờ đó có thể phủ RẤT RỘNG mà
# không phá hủy dữ liệu bubble.

def _build_text_erase_regions():
    """
    Tạo danh sách vùng chữ in cần xóa — RỘNG TỐI ĐA.
    Bubble được bảo vệ bởi punch-holes nên không sợ mất dữ liệu.
    """
    # === CHỈNH VÙNG MASK Ở ĐÂY ===
    regions = []

    # --- Phần I: Header "A B C D" + banner "PHẦN I" ---
    # Phủ TOÀN BỘ từ banner đến sát row 1 (y=590→680)
    # Chữ A,B,C,D thực tế ở y=655-668 → phải phủ đến y≥670
    # Bubble row 1 ở y=660 nhưng ĐƯỢC BẢO VỆ bởi punch-holes
    for cfg in PART1_COLS:
        sx = cfg["start_x"]
        ex = sx + 3 * cfg["step_x"]
        regions.append((sx - 30, 590, ex + 30, 680))
        # Số thứ tự câu bên trái: "1", "2", ..., "10"
        y_top = int(cfg["start_y"] - 15)
        y_bot = int(cfg["start_y"] + (PART1_NUM_ROWS - 1) * cfg["step_y"] + 22)
        regions.append((sx - 60, y_top, sx - 3, y_bot))

    # Banner "PHẦN I" phía trên
    regions.append((15, 570, 1385, 595))

    # --- Phần II: Header "Câu N" + "Đúng Sai" + label "a) b) c) d)" ---
    regions.append((25, 1095, 1375, 1188))
    for blk in PART2_BLOCKS:
        sx = blk["start_x"]
        y_top = blk["start_y"] - 12
        y_bot = int(blk["start_y"] + 3 * PART2_STEP_Y + 12)
        regions.append((sx - 35, y_top, sx - 3, y_bot))

    # --- Phần III: Header "Câu N" + label "0"-"9" ---
    # CHÚ Ý: KHÔNG mask sign(-) và comma(.) — chỉ mask label số
    regions.append((25, 1305, 1375, 1400))
    for blk in PART3_BLOCKS:
        first_col_x = blk["cols_x"][0]
        y_top = int(PART3_DIGIT_START_Y - 8)
        y_bot = int(PART3_DIGIT_START_Y + 9 * PART3_DIGIT_STEP_Y + 15)
        regions.append((first_col_x - 45, y_top, first_col_x - 3, y_bot))

    # --- SBD + Mã đề: Label "0"-"9" bên trái ---
    sbd_left = min(SBD_COLS_X) - 45
    sbd_right = min(SBD_COLS_X) - 3
    regions.append((sbd_left, SBD_MADE_DIGIT_Y[0] - 8, sbd_right, SBD_MADE_DIGIT_Y[-1] + 15))
    made_left = min(MADE_COLS_X) - 45
    made_right = min(MADE_COLS_X) - 3
    regions.append((made_left, SBD_MADE_DIGIT_Y[0] - 8, made_right, SBD_MADE_DIGIT_Y[-1] + 15))

    return regions


TEXT_ERASE_REGIONS = _build_text_erase_regions()


def _collect_all_bubble_centers():
    """Thu thập TẤT CẢ tâm bubble trên phiếu → dùng cho punch-holes bảo vệ."""
    centers = []
    # Part I: 4 cột × 10 hàng × 4 lựa chọn = 160 bubble
    for cfg in PART1_COLS:
        for ci in range(4):
            for ri in range(PART1_NUM_ROWS):
                cx = int(cfg["start_x"] + ci * cfg["step_x"])
                cy = int(cfg["start_y"] + ri * cfg["step_y"])
                centers.append((cx, cy))
    # Part II: 8 block × 4 hàng × 2 cột = 64 bubble
    for blk in PART2_BLOCKS:
        for ci in range(2):
            for ri in range(4):
                cx = int(blk["start_x"] + ci * PART2_STEP_X)
                cy = int(blk["start_y"] + ri * PART2_STEP_Y)
                centers.append((cx, cy))
    # Part III: 6 câu × (1 sign + 4 comma + 4×10 digits)
    for blk in PART3_BLOCKS:
        centers.append((int(blk["sign_x"]), PART3_SIGN_Y))
        for col_x in blk["cols_x"]:
            centers.append((int(col_x), PART3_COMMA_Y))
            for d in range(10):
                cy = int(PART3_DIGIT_START_Y + d * PART3_DIGIT_STEP_Y)
                centers.append((int(col_x), cy))
    # SBD + Mã đề
    for cx in list(SBD_COLS_X) + list(MADE_COLS_X):
        for cy in SBD_MADE_DIGIT_Y:
            centers.append((int(cx), int(cy)))
    return centers


ALL_BUBBLE_CENTERS = _collect_all_bubble_centers()


def _build_erase_mask():
    """
    Pre-compute erase mask 1 lần duy nhất khi load module.
    Pixel=255 → sẽ bị xóa (trắng trên warped, đen trên threshold).
    Pixel=0   → được giữ nguyên (bao gồm vùng bubble).
    """
    mask = np.zeros((WARP_HEIGHT, WARP_WIDTH), dtype=np.uint8)
    # Phủ tất cả vùng text
    for (x1, y1, x2, y2) in TEXT_ERASE_REGIONS:
        x1c = max(0, int(x1))
        y1c = max(0, int(y1))
        x2c = min(WARP_WIDTH, int(x2))
        y2c = min(WARP_HEIGHT, int(y2))
        mask[y1c:y2c, x1c:x2c] = 255
    # Đục lỗ tròn (punch-holes) tại mỗi bubble center → bảo vệ bubble
    for (cx, cy) in ALL_BUBBLE_CENTERS:
        cv2.circle(mask, (cx, cy), BUBBLE_PROTECT_RADIUS, 0, -1)
    return mask


ERASE_MASK = _build_erase_mask()


# ╔════════════════════════════════════════════════════════════════════════╗
# ║                    HÀM TIỆN ÍCH CƠ BẢN                             ║
# ╚════════════════════════════════════════════════════════════════════════╝

def order_points(pts):
    """Sắp xếp 4 điểm theo thứ tự: trên-trái, trên-phải, dưới-phải, dưới-trái."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # top-left: tổng nhỏ nhất
    rect[2] = pts[np.argmax(s)]   # bottom-right: tổng lớn nhất
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    return rect


# ╔════════════════════════════════════════════════════════════════════════╗
# ║          BƯỚC 1: PHÁT HIỆN 4 GÓC ĐEN (Corner Markers)              ║
# ╚════════════════════════════════════════════════════════════════════════╝

def detect_corners(image):
    """
    Tìm 4 ô vuông đen lớn ở 4 góc phiếu.
    Dùng adaptive threshold + contour + approxPolyDP.
    Trả về 4 điểm đã sắp xếp [TL, TR, BR, BL].
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Adaptive threshold chịu ánh sáng không đều
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 10
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = image.shape[:2]
    min_area = (w * h) * 0.0003
    max_area = (w * h) * 0.008

    squares = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) == 4:
            x, y, bw, bh = cv2.boundingRect(approx)
            aspect = bw / float(bh)
            if 0.6 < aspect < 1.6:
                cx = x + bw // 2
                cy = y + bh // 2
                squares.append((cx, cy, area))

    # Fallback: thử simple threshold nếu adaptive không đủ
    if len(squares) < 4:
        _, thresh2 = cv2.threshold(blurred, 80, 255, cv2.THRESH_BINARY_INV)
        contours2, _ = cv2.findContours(thresh2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours2:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            if len(approx) == 4:
                x, y, bw, bh = cv2.boundingRect(approx)
                aspect = bw / float(bh)
                if 0.6 < aspect < 1.6:
                    cx = x + bw // 2
                    cy = y + bh // 2
                    if not any(abs(cx - sx) < 30 and abs(cy - sy) < 30 for sx, sy, _ in squares):
                        squares.append((cx, cy, area))

    squares.sort(key=lambda s: s[2], reverse=True)
    if len(squares) < 4:
        raise ValueError(f"Không tìm đủ 4 góc đen. Chỉ thấy {len(squares)}.")

    # Chọn 4 điểm gần 4 góc ảnh nhất
    candidates = np.array([(s[0], s[1]) for s in squares[:20]], dtype="float32")
    corners = _pick_four_corners(candidates, w, h)
    return order_points(corners)


def _pick_four_corners(candidates, img_w, img_h):
    """Từ danh sách ứng viên, chọn 4 điểm gần 4 góc ảnh nhất."""
    targets = np.array([[0, 0], [img_w, 0], [img_w, img_h], [0, img_h]], dtype="float32")
    chosen = []
    used = set()
    for t in targets:
        best_idx, best_dist = -1, float("inf")
        for i, c in enumerate(candidates):
            if i in used:
                continue
            d = np.linalg.norm(c - t)
            if d < best_dist:
                best_dist = d
                best_idx = i
        chosen.append(candidates[best_idx])
        used.add(best_idx)
    return np.array(chosen, dtype="float32")


# ╔════════════════════════════════════════════════════════════════════════╗
# ║          BƯỚC 2: PERSPECTIVE TRANSFORM (Nắn thẳng ảnh)              ║
# ╚════════════════════════════════════════════════════════════════════════╝

def warp_perspective(image, corners):
    """Nắn ảnh nghiêng thành hình chữ nhật WARP_WIDTH x WARP_HEIGHT."""
    dst = np.array([
        [0, 0], [WARP_WIDTH - 1, 0],
        [WARP_WIDTH - 1, WARP_HEIGHT - 1], [0, WARP_HEIGHT - 1]
    ], dtype="float32")
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(image, M, (WARP_WIDTH, WARP_HEIGHT))


# ╔════════════════════════════════════════════════════════════════════════╗
# ║   LỚP 1: XÓA CHỮ IN TRÊN ẢNH WARPED (Smart Erase + Punch-holes)  ║
# ╚════════════════════════════════════════════════════════════════════════╝

def erase_printed_text(warped_img):
    """
    LỚP 1 (MẠNH NHẤT): Tô TRẮNG chữ in trên ảnh warped TRƯỚC threshold.

    Kỹ thuật punch-holes:
      - Phủ HCN trắng lên TOÀN BỘ vùng text (kể cả chồng lên bubble)
      - Nhưng ĐỤC LỖ TRÒN (punch-holes) tại mỗi bubble center
      - → Text GIỮA các bubble bị xóa triệt để
      - → Bubble được BẢO VỆ nguyên vẹn

    Ưu điểm: có thể phủ vùng rất rộng (y=590-680 cho header ABCD)
    mà KHÔNG mất dữ liệu bubble row 1.
    """
    result = warped_img.copy()
    # Áp dụng pre-computed mask: nơi ERASE_MASK=255 → tô trắng
    result[ERASE_MASK == 255] = [255, 255, 255]
    return result


# ╔════════════════════════════════════════════════════════════════════════╗
# ║   BƯỚC 3: TIỀN XỬ LÝ — 3 LỚP BẢO VỆ                              ║
# ╚════════════════════════════════════════════════════════════════════════╝

def preprocess(warped):
    """
    Pipeline 3 lớp:
      LỚP 1: erase_printed_text() đã áp dụng TRƯỚC hàm này (trên warped BGR)
      LỚP 2: Morphological opening (loại nét mảnh còn sót)
      LỚP 3: mask_printed_text() (safety net cuối cùng)
    Trả về: gray, thresh, cleaned
    """
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 15, 8
    )

    # === LỚP 2: Morphological opening ===
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
    )
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # (Mask text đã tắt — dùng calibrate.py để căn tọa độ tránh chữ in)

    return gray, thresh, cleaned


def mask_printed_text(thresh_img):
    """
    LỚP 3 (safety net): Tô ĐEN vùng text trên ảnh threshold.
    Cũng dùng ERASE_MASK với punch-holes để bảo vệ bubble.
    """
    result = thresh_img.copy()
    # Nơi ERASE_MASK=255 → tô đen (=0) trên threshold
    result[ERASE_MASK == 255] = 0
    return result


# ╔════════════════════════════════════════════════════════════════════════╗
# ║        BƯỚC 4: KIỂM TRA BUBBLE CÓ ĐƯỢC TÔ ĐEN KHÔNG               ║
# ╚════════════════════════════════════════════════════════════════════════╝

def is_bubble_filled(cleaned_img, cx, cy, radius=BUBBLE_RADIUS,
                     threshold=FILL_THRESHOLD):
    """
    Kiểm tra bubble tại (cx, cy) trên ảnh đã làm sạch.
    2 bước kiểm tra:
      1) Fill ratio: tỷ lệ pixel đen trong vòng tròn > threshold
      2) Circularity: hình dạng vùng tô phải gần tròn (loại chữ cái)
    Trả về: (is_filled: bool, fill_ratio: float)
    """
    h, w = cleaned_img.shape[:2]
    x1 = max(0, int(cx - radius))
    y1 = max(0, int(cy - radius))
    x2 = min(w, int(cx + radius))
    y2 = min(h, int(cy + radius))

    roi = cleaned_img[y1:y2, x1:x2]
    if roi.size == 0:
        return False, 0.0

    # Bước 1: Tính fill ratio bằng circular mask
    mask = np.zeros_like(roi)
    cv2.circle(mask, (int(cx - x1), int(cy - y1)), radius, 255, -1)

    masked = cv2.bitwise_and(roi, mask)
    total = cv2.countNonZero(mask)
    filled = cv2.countNonZero(masked)
    ratio = filled / total if total > 0 else 0

    if ratio <= threshold:
        return False, ratio

    # Bước 2: Circularity check (nếu bật)
    # Chữ cái (A, B, C, D) có circularity thấp (~0.2-0.4)
    # Bubble tô đặc có circularity cao (~0.7-1.0)
    if CIRCULARITY_THRESHOLD > 0:
        contours, _ = cv2.findContours(masked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            perimeter = cv2.arcLength(largest, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                if circularity < CIRCULARITY_THRESHOLD:
                    return False, ratio  # Hình dạng không tròn → chữ in, không phải bubble

    return True, ratio


# ╔════════════════════════════════════════════════════════════════════════╗
# ║      BƯỚC 5a: TRÍCH XUẤT ĐÁP ÁN PHẦN I (40 câu ABCD)             ║
# ╚════════════════════════════════════════════════════════════════════════╝

def extract_part1(cleaned_img):
    """
    Đọc 40 câu trắc nghiệm ABCD.
    Trả về:
      answers: {1: 'A', 2: 'C', ...}  ('X'=tô nhiều, ''=không tô)
      details: {1: {'A': 0.05, 'B': 0.72, ...}, ...}  (fill ratio)
    """
    answers = {}
    details = {}

    for cfg in PART1_COLS:
        sx, sy = cfg["start_x"], cfg["start_y"]
        dx, dy = cfg["step_x"], cfg["step_y"]
        q_start = cfg["q_start"]

        for row in range(PART1_NUM_ROWS):
            q = q_start + row
            cy = sy + row * dy
            filled_choices = []
            ratios = {}

            for ci, choice in enumerate(PART1_CHOICES):
                cx = sx + ci * dx
                is_filled, ratio = is_bubble_filled(cleaned_img, cx, cy)
                ratios[choice] = round(ratio, 3)
                if is_filled:
                    filled_choices.append(choice)

            details[q] = ratios
            if len(filled_choices) == 1:
                answers[q] = filled_choices[0]
            elif len(filled_choices) > 1:
                answers[q] = "X"  # Tô nhiều lựa chọn
            else:
                answers[q] = ""   # Không tô

    return answers, details


# ╔════════════════════════════════════════════════════════════════════════╗
# ║   BƯỚC 5b: TRÍCH XUẤT ĐÁP ÁN PHẦN II (8 câu x a/b/c/d x Đ/S)    ║
# ╚════════════════════════════════════════════════════════════════════════╝

def extract_part2(cleaned_img):
    """
    Đọc 8 câu Đúng/Sai cho mỗi ý a, b, c, d.
    Trả về:
      answers: {1: {'a': 'Dung', 'b': 'Sai', ...}, ...}
      details: {1: {'a': {'Dung': 0.7, 'Sai': 0.05}, ...}, ...}
    """
    answers = {}
    details = {}

    for blk in PART2_BLOCKS:
        q = blk["q"]
        sx, sy = blk["start_x"], blk["start_y"]
        q_ans, q_det = {}, {}

        for ri, label in enumerate(PART2_ROWS):
            cy = sy + ri * PART2_STEP_Y
            # Cột Đúng
            is_dung, r_dung = is_bubble_filled(cleaned_img, sx, cy)
            # Cột Sai
            is_sai, r_sai = is_bubble_filled(cleaned_img, sx + PART2_STEP_X, cy)

            q_det[label] = {"Dung": round(r_dung, 3), "Sai": round(r_sai, 3)}

            if is_dung and not is_sai:
                q_ans[label] = "Dung"
            elif is_sai and not is_dung:
                q_ans[label] = "Sai"
            elif is_dung and is_sai:
                q_ans[label] = "X"   # Tô cả hai
            else:
                q_ans[label] = ""    # Không tô

        answers[q] = q_ans
        details[q] = q_det

    return answers, details


# ╔════════════════════════════════════════════════════════════════════════╗
# ║       BƯỚC 5c: TRÍCH XUẤT ĐÁP ÁN PHẦN III (6 câu điền số)        ║
# ╚════════════════════════════════════════════════════════════════════════╝

def extract_part3(cleaned_img):
    """
    Đọc 6 câu điền số: dấu trừ (-), dấu phẩy (.), 4 cột số 0-9.
    Mỗi cột chọn digit có fill_ratio cao nhất (nếu > threshold).
    Trả về:
      answers: {1: '1234', 2: '-5.67', ...}
      details: fill ratios chi tiết
    """
    answers = {}
    details = {}

    for blk in PART3_BLOCKS:
        q = blk["q"]
        cols_x = blk["cols_x"]
        q_det = {}

        # 1) Kiểm tra dấu trừ (-)
        is_neg, r_neg = is_bubble_filled(cleaned_img, blk["sign_x"], PART3_SIGN_Y)
        q_det["sign"] = round(r_neg, 3)

        # 2) Kiểm tra dấu phẩy (.) - cột nào được tô
        comma_col = -1
        comma_filled_count = 0
        comma_ratios = []
        for ci, cx in enumerate(cols_x):
            is_f, r = is_bubble_filled(cleaned_img, cx, PART3_COMMA_Y)
            comma_ratios.append(round(r, 3))
            if is_f:
                comma_col = ci
                comma_filled_count += 1
        if comma_filled_count > 1:
            comma_col = -1  # Tô trùng → hủy dấu phẩy
        q_det["comma"] = comma_ratios

        # 3) Đọc 4 cột số (mỗi cột: chọn digit 0-9 có ratio cao nhất)
        #    Nếu tô trùng (2+ digit cùng cột) → hủy cột đó
        digits = []
        digit_det = []
        for ci, cx in enumerate(cols_x):
            best_digit, best_ratio = -1, 0.0
            filled_count = 0
            col_ratios = {}
            for d in range(10):
                cy = PART3_DIGIT_START_Y + d * PART3_DIGIT_STEP_Y
                is_f, r = is_bubble_filled(cleaned_img, cx, cy)
                col_ratios[d] = round(r, 3)
                if is_f:
                    filled_count += 1
                    if r > best_ratio:
                        best_ratio = r
                        best_digit = d
            if filled_count > 1:
                best_digit = -1  # Tô trùng → hủy cột
            digits.append(best_digit)
            digit_det.append(col_ratios)
        q_det["digits"] = digit_det
        details[q] = q_det

        # 4) Ghép chuỗi số
        num_str = ""
        for i, d in enumerate(digits):
            if i == comma_col and num_str:
                num_str += "."
            if d >= 0:
                num_str += str(d)
        if is_neg and num_str:
            num_str = "-" + num_str

        answers[q] = num_str

    return answers, details


# ╔════════════════════════════════════════════════════════════════════════╗
# ║                      CHẤM ĐIỂM (Grading)                            ║
# ╚════════════════════════════════════════════════════════════════════════╝

def extract_sbd_made(cleaned_img):
    """
    Đọc Số báo danh (6 chữ số) và Mã đề (3 chữ số).
    Mỗi cột chọn digit có fill_ratio cao nhất (nếu > threshold).
    Trả về: (sbd_str, made_str, details_dict)
    """
    def _read_digit_cols(cols_x, digit_y_list):
        digits = []
        det = []
        for cx in cols_x:
            best_d, best_r = -1, 0.0
            col_r = {}
            for d, cy in enumerate(digit_y_list):
                is_f, r = is_bubble_filled(cleaned_img, cx, cy)
                col_r[d] = round(r, 3)
                if is_f and r > best_r:
                    best_r = r
                    best_d = d
            digits.append(best_d)
            det.append(col_r)
        return digits, det

    sbd_digits, sbd_det = _read_digit_cols(SBD_COLS_X, SBD_MADE_DIGIT_Y)
    made_digits, made_det = _read_digit_cols(MADE_COLS_X, SBD_MADE_DIGIT_Y)

    sbd_str = "".join(str(d) if d >= 0 else "?" for d in sbd_digits)
    made_str = "".join(str(d) if d >= 0 else "?" for d in made_digits)

    details = {"sbd": sbd_det, "made": made_det}
    return sbd_str, made_str, details


# ╔════════════════════════════════════════════════════════════════════════╗
# ║                      CHẤM ĐIỂM (Grading)                            ║
# ╚════════════════════════════════════════════════════════════════════════╝

def grade_part1(student, correct):
    """So sánh Part I. Trả về (score, results_dict)."""
    results = {}
    score = 0
    for q in range(1, 41):
        s = student.get(q, "")
        c = correct.get(q, "")
        ok = (s == c and s not in ("", "X"))
        if ok:
            score += 1
        results[q] = {"student": s, "correct": c, "is_correct": ok}
    return score, results


def grade_part2(student, correct):
    """So sánh Part II. Trả về (score, results_dict). 1 điểm nếu đúng cả 4 ý."""
    results = {}
    score = 0
    for q in range(1, 9):
        q_res = {}
        n_correct = 0
        for row in PART2_ROWS:
            s = student.get(q, {}).get(row, "")
            c = correct.get(q, {}).get(row, "")
            ok = (s == c and s not in ("", "X"))
            if ok:
                n_correct += 1
            q_res[row] = {"student": s, "correct": c, "is_correct": ok}
        if n_correct == 4:
            score += 1
        results[q] = q_res
    return score, results


def grade_part3(student, correct):
    """So sánh Part III. Trả về (score, results_dict)."""
    results = {}
    score = 0
    for q in range(1, 7):
        s = student.get(q, "")
        c = correct.get(q, "")
        ok = (s == c and s != "")
        if ok:
            score += 1
        results[q] = {"student": s, "correct": c, "is_correct": ok}
    return score, results


# ╔════════════════════════════════════════════════════════════════════════╗
# ║                  VẼ KẾT QUẢ LÊN ẢNH (Visualization)                ║
# ╚════════════════════════════════════════════════════════════════════════╝

# Màu sắc (BGR)
COLOR_CORRECT   = (0, 200, 0)     # Xanh lá  - đáp án HS đúng
COLOR_WRONG     = (0, 0, 220)     # Đỏ       - đáp án HS sai
COLOR_RIGHT_ANS = (0, 220, 0)     # Xanh lá đậm - đáp án đúng (khi HS sai)
THICKNESS_MARK  = 3


def draw_results_part1(image, results):
    """Vẽ vòng tròn kết quả cho Part I."""
    for q, res in results.items():
        col_idx = (q - 1) // 10
        row_idx = (q - 1) % 10
        if col_idx >= len(PART1_COLS):
            continue
        cfg = PART1_COLS[col_idx]
        cy = int(cfg["start_y"] + row_idx * cfg["step_y"])

        for ci, choice in enumerate(PART1_CHOICES):
            cx = int(cfg["start_x"] + ci * cfg["step_x"])
            # Đánh dấu đáp án học sinh
            if choice == res["student"]:
                color = COLOR_CORRECT if res["is_correct"] else COLOR_WRONG
                cv2.circle(image, (cx, cy), BUBBLE_RADIUS + 3, color, THICKNESS_MARK)
            # Đánh dấu đáp án đúng nếu HS sai
            if choice == res["correct"] and not res["is_correct"]:
                cv2.circle(image, (cx, cy), BUBBLE_RADIUS + 5, COLOR_RIGHT_ANS, THICKNESS_MARK)
    return image


def draw_results_part2(image, results):
    """Vẽ vòng tròn kết quả cho Part II."""
    for q, q_res in results.items():
        blk = PART2_BLOCKS[q - 1]
        sx, sy = blk["start_x"], blk["start_y"]
        for ri, label in enumerate(PART2_ROWS):
            res = q_res[label]
            cy = int(sy + ri * PART2_STEP_Y)
            for ci, col_name in enumerate(["Dung", "Sai"]):
                cx = int(sx + ci * PART2_STEP_X)
                if col_name == res["student"]:
                    color = COLOR_CORRECT if res["is_correct"] else COLOR_WRONG
                    cv2.circle(image, (cx, cy), BUBBLE_RADIUS + 3, color, THICKNESS_MARK)
                if col_name == res["correct"] and not res["is_correct"]:
                    cv2.circle(image, (cx, cy), BUBBLE_RADIUS + 5, COLOR_RIGHT_ANS, THICKNESS_MARK)
    return image


def _parse_p3_string(s, num_cols=4):
    """Parse Part III answer string → (is_neg, comma_col, digits[4])."""
    if not s or s == '-':
        return False, -1, [-1] * num_cols
    is_neg = s.startswith('-')
    s = s.lstrip('-')
    comma_col = -1
    if '.' in s:
        comma_col = s.index('.')
        s = s.replace('.', '')
    digits = [-1] * num_cols
    for i, ch in enumerate(s):
        if i < num_cols:
            digits[i] = int(ch)
    return is_neg, comma_col, digits


def draw_results_part3(image, results, student_details):
    """Vẽ kết quả Part III: khoanh đỏ bubble sai, xanh bubble đúng."""
    for q, res in results.items():
        blk = PART3_BLOCKS[q - 1]
        q_det = student_details.get(q, {})
        is_correct = res["is_correct"]
        mark_color = COLOR_CORRECT if is_correct else COLOR_WRONG

        # --- Khoanh bubble học sinh đã tô ---
        # Sign
        sign_r = q_det.get("sign", 0)
        if sign_r > FILL_THRESHOLD:
            cv2.circle(image, (int(blk["sign_x"]), PART3_SIGN_Y),
                       BUBBLE_RADIUS + 3, mark_color, THICKNESS_MARK)
        # Comma
        for ci, r in enumerate(q_det.get("comma", [])):
            if r > FILL_THRESHOLD and ci < len(blk["cols_x"]):
                cx = int(blk["cols_x"][ci])
                cv2.circle(image, (cx, PART3_COMMA_Y),
                           BUBBLE_RADIUS + 3, mark_color, THICKNESS_MARK)
        # Digits
        for ci, col_ratios in enumerate(q_det.get("digits", [])):
            if ci >= len(blk["cols_x"]):
                continue
            cx = int(blk["cols_x"][ci])
            for d, r in col_ratios.items():
                if r > FILL_THRESHOLD:
                    cy = int(PART3_DIGIT_START_Y + int(d) * PART3_DIGIT_STEP_Y)
                    cv2.circle(image, (cx, cy),
                               BUBBLE_RADIUS + 3, mark_color, THICKNESS_MARK)

        # --- Nếu sai: khoanh XANH đáp án đúng ---
        if not is_correct and res["correct"]:
            c_neg, c_comma, c_digits = _parse_p3_string(res["correct"])
            # Sign đúng
            if c_neg:
                cv2.circle(image, (int(blk["sign_x"]), PART3_SIGN_Y),
                           BUBBLE_RADIUS + 5, COLOR_RIGHT_ANS, THICKNESS_MARK)
            # Comma đúng
            if 0 <= c_comma < len(blk["cols_x"]):
                cx = int(blk["cols_x"][c_comma])
                cv2.circle(image, (cx, PART3_COMMA_Y),
                           BUBBLE_RADIUS + 5, COLOR_RIGHT_ANS, THICKNESS_MARK)
            # Digits đúng
            for ci, d in enumerate(c_digits):
                if 0 <= d <= 9 and ci < len(blk["cols_x"]):
                    cx = int(blk["cols_x"][ci])
                    cy = int(PART3_DIGIT_START_Y + d * PART3_DIGIT_STEP_Y)
                    cv2.circle(image, (cx, cy),
                               BUBBLE_RADIUS + 5, COLOR_RIGHT_ANS, THICKNESS_MARK)

        # --- Text đáp án ---
        first_cx = blk["cols_x"][0]
        text_y = PART3_SIGN_Y - 25
        cv2.putText(image, f"={res['student']}",
                    (int(first_cx - 10), int(text_y)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, mark_color, 2)
        if not is_correct:
            cv2.putText(image, f"({res['correct']})",
                        (int(first_cx - 10), int(text_y - 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_RIGHT_ANS, 2)
    return image


# ╔════════════════════════════════════════════════════════════════════════╗
# ║              CALIBRATION: VẼ LƯỚI BUBBLE DỰ KIẾN                    ║
# ╚════════════════════════════════════════════════════════════════════════╝

def draw_bubble_grid(warped_image):
    """Vẽ tất cả vị trí bubble dự kiến lên ảnh warped (debug/calibration)."""
    vis = warped_image.copy()

    # Part I: vòng tròn xanh lá
    for cfg in PART1_COLS:
        for row in range(PART1_NUM_ROWS):
            cy = int(cfg["start_y"] + row * cfg["step_y"])
            for ci in range(4):
                cx = int(cfg["start_x"] + ci * cfg["step_x"])
                cv2.circle(vis, (cx, cy), BUBBLE_RADIUS, (0, 255, 0), 1)

    # Part II: vòng tròn xanh dương
    for blk in PART2_BLOCKS:
        for ri in range(4):
            cy = int(blk["start_y"] + ri * PART2_STEP_Y)
            for ci in range(2):
                cx = int(blk["start_x"] + ci * PART2_STEP_X)
                cv2.circle(vis, (cx, cy), BUBBLE_RADIUS, (255, 100, 0), 1)

    # SBD + Mã đề: vòng tròn tím
    for cx in SBD_COLS_X + MADE_COLS_X:
        for cy in SBD_MADE_DIGIT_Y:
            cv2.circle(vis, (int(cx), int(cy)), BUBBLE_RADIUS, (200, 0, 200), 1)

    # Part III: vòng tròn đỏ
    for blk in PART3_BLOCKS:
        # Dấu trừ
        cv2.circle(vis, (int(blk["sign_x"]), PART3_SIGN_Y), BUBBLE_RADIUS, (0, 0, 255), 1)
        for cx in blk["cols_x"]:
            # Dấu phẩy
            cv2.circle(vis, (int(cx), PART3_COMMA_Y), BUBBLE_RADIUS, (0, 0, 255), 1)
            # Số 0-9
            for d in range(10):
                cy = int(PART3_DIGIT_START_Y + d * PART3_DIGIT_STEP_Y)
                cv2.circle(vis, (int(cx), cy), BUBBLE_RADIUS, (0, 0, 255), 1)

    # Vẽ vùng erase mask (vàng mờ = vùng xóa, lỗ tròn = bubble bảo vệ)
    overlay = vis.copy()
    for (x1, y1, x2, y2) in TEXT_ERASE_REGIONS:
        cv2.rectangle(overlay, (max(0, int(x1)), max(0, int(y1))),
                       (min(WARP_WIDTH, int(x2)), min(WARP_HEIGHT, int(y2))),
                       (0, 200, 255), -1)
    # Đục lỗ tròn (hiển thị vùng bảo vệ bubble)
    for (cx, cy) in ALL_BUBBLE_CENTERS:
        cv2.circle(overlay, (cx, cy), BUBBLE_PROTECT_RADIUS, vis[cy, cx].tolist() if 0 <= cy < WARP_HEIGHT and 0 <= cx < WARP_WIDTH else (255,255,255), -1)
    cv2.addWeighted(overlay, 0.25, vis, 0.75, 0, vis)

    return vis


# ╔════════════════════════════════════════════════════════════════════════╗
# ║                     PIPELINE CHÍNH (Main)                            ║
# ╚════════════════════════════════════════════════════════════════════════╝

def process_sheet(image_path, correct_answers=None, debug=False, pre_warped=False):
    """
    Pipeline đầy đủ: phát hiện góc → warp → tiền xử lý → đọc đáp án → chấm điểm.

    Tham số:
      image_path      : đường dẫn ảnh phiếu
      correct_answers : dict với keys 'part1', 'part2', 'part3'
        part1: {1: 'A', 2: 'B', ...}
        part2: {1: {'a': 'Dung', 'b': 'Sai', ...}, ...}
        part3: {1: '1234', 2: '-5.67', ...}
      debug           : True → lưu ảnh calibration + threshold
      pre_warped      : True → bỏ qua detect corner (ảnh đã thẳng)
    """
    print(f"\n{'='*60}")
    print(f"  Xử lý: {os.path.basename(image_path)}")
    print(f"{'='*60}")

    # --- Load ảnh ---
    image = cv2.imread(image_path)
    if image is None:
        print(f"[LỖI] Không đọc được ảnh: {image_path}")
        return None

    # --- Bước 1-2: Detect corners + Warp ---
    if pre_warped:
        warped = cv2.resize(image, (WARP_WIDTH, WARP_HEIGHT))
        print(f"[OK] Ảnh pre-warped ({WARP_WIDTH}x{WARP_HEIGHT})")
    else:
        try:
            corners = detect_corners(image)
            print(f"[OK] 4 góc đen: {corners.astype(int).tolist()}")
        except ValueError as e:
            print(f"[LỖI] {e}")
            return None
        warped = warp_perspective(image, corners)
        print(f"[OK] Warped → {WARP_WIDTH}x{WARP_HEIGHT}")

    # --- Bước 3: Tiền xử lý ---
    # (Text erasure đã tắt — dùng calibrate.py để căn tọa độ tránh chữ in)
    gray, thresh, cleaned = preprocess(warped)
    print("[OK] Threshold + Morphological opening")

    # --- Debug output ---
    base = os.path.splitext(image_path)[0]
    if debug:
        cv2.imwrite(f"{base}_calibration.jpg", draw_bubble_grid(warped))
        cv2.imwrite(f"{base}_thresh.jpg", thresh)
        cv2.imwrite(f"{base}_cleaned.jpg", cleaned)
        print(f"[DEBUG] Đã lưu: _calibration.jpg, _thresh.jpg, _cleaned.jpg")

    # --- Bước 4-5: Đọc đáp án ---
    sbd, made, sbd_det = extract_sbd_made(cleaned)
    p1_ans, p1_det = extract_part1(cleaned)
    p2_ans, p2_det = extract_part2(cleaned)
    p3_ans, p3_det = extract_part3(cleaned)

    # --- In kết quả ---
    print(f"\n  SỐ BÁO DANH: {sbd}")
    print(f"  MÃ ĐỀ      : {made}")
    _print_answers(p1_ans, p2_ans, p3_ans)

    # --- Bước 6: Chấm điểm (nếu có đáp án đúng) ---
    result_image = warped.copy()
    total_score = None

    if correct_answers:
        scores = {}
        if "part1" in correct_answers:
            s, r = grade_part1(p1_ans, correct_answers["part1"])
            scores["part1"] = s
            draw_results_part1(result_image, r)
            print(f"\n  Phần I  : {s}/40")

        if "part2" in correct_answers:
            s, r = grade_part2(p2_ans, correct_answers["part2"])
            scores["part2"] = s
            draw_results_part2(result_image, r)
            print(f"  Phần II : {s}/8")

        if "part3" in correct_answers:
            s, r = grade_part3(p3_ans, correct_answers["part3"])
            scores["part3"] = s
            draw_results_part3(result_image, r, p3_det)
            print(f"  Phần III: {s}/6")

        total_score = sum(scores.values())
        max_score = sum([40 if "part1" in scores else 0,
                         8 if "part2" in scores else 0,
                         6 if "part3" in scores else 0])
        print(f"  ─────────────────")
        print(f"  TỔNG ĐIỂM: {total_score}/{max_score}")

        # Ghi điểm to ở góc trên ảnh kết quả
        cv2.putText(result_image, f"DIEM: {total_score}/{max_score}",
                    (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 220), 3)

    # Ghi SBD + Mã đề lên ảnh
    cv2.putText(result_image, f"SBD: {sbd}  MD: {made}",
                (30, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 0, 0), 2)

    # --- Lưu ảnh kết quả ---
    out_path = f"{base}_result.jpg"
    cv2.imwrite(out_path, result_image)
    print(f"\n[OK] Ảnh kết quả: {out_path}")

    return {
        "sbd": sbd, "made": made,
        "part1": p1_ans, "part2": p2_ans, "part3": p3_ans,
        "score": total_score,
        "details": {"sbd": sbd_det, "part1": p1_det, "part2": p2_det, "part3": p3_det},
    }


def _print_answers(p1, p2, p3):
    """In đáp án học sinh ra console."""
    print("\n  ── Đáp án học sinh ──")
    print("  Phần I:")
    for q in range(1, 41):
        a = p1.get(q, "")
        flag = " [!]" if a in ("X", "") else ""
        end = "  " if q % 5 != 0 else "\n"
        print(f"    Q{q:2d}: {a or '-'}{flag}", end=end)
    if 40 % 5 != 0:
        print()

    print("  Phần II:")
    for q in range(1, 9):
        qa = p2.get(q, {})
        parts = [f"{r}={qa.get(r, '-')}" for r in PART2_ROWS]
        print(f"    Q{q}: {', '.join(parts)}")

    print("  Phần III:")
    for q in range(1, 7):
        print(f"    Q{q}: {p3.get(q, '-') or '-'}")


# ╔════════════════════════════════════════════════════════════════════════╗
# ║                      XỬ LÝ HÀNG LOẠT                                ║
# ╚════════════════════════════════════════════════════════════════════════╝

def batch_process(folder, correct_answers=None, debug=False):
    """Chấm tất cả ảnh .jpg/.png trong thư mục."""
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    skip = ("_result", "_calibration", "_thresh", "_cleaned", "_simtest")
    files = [f for f in os.listdir(folder)
             if f.lower().endswith(exts) and not any(s in f for s in skip)]
    print(f"Tìm thấy {len(files)} ảnh trong {folder}")
    results = {}
    for fname in sorted(files):
        path = os.path.join(folder, fname)
        results[fname] = process_sheet(path, correct_answers, debug=debug)
    return results


# ╔════════════════════════════════════════════════════════════════════════╗
# ║          ĐÁP ÁN MẪU (thay đổi theo đề thi thực tế)                 ║
# ╚════════════════════════════════════════════════════════════════════════╝

SAMPLE_CORRECT = {
    "part1": {i: ["A", "B", "C", "D"][(i - 1) % 4] for i in range(1, 41)},
    "part2": {q: {"a": "Dung", "b": "Sai", "c": "Dung", "d": "Sai"} for q in range(1, 9)},
    "part3": {1: "1234", 2: "-5.67", 3: "0042", 4: "8", 5: "-9999", 6: "31.41"},
}


# ╔════════════════════════════════════════════════════════════════════════╗
# ║      TEST: Tạo phiếu mô phỏng (tô bubble lên ảnh trắng)           ║
# ╚════════════════════════════════════════════════════════════════════════╝

def create_test_sheet(blank_path, output_path, ans_p1=None, ans_p2=None, ans_p3=None,
                      sbd_str=None, made_str=None):
    """
    Tô bubble lên phiếu trắng để tạo ảnh test.
    ans_p1: {1: 'A', 2: 'C', ...}
    ans_p2: {1: {'a': 'Dung', 'b': 'Sai', ...}, ...}
    ans_p3: {1: {'sign': False, 'comma_col': -1, 'digits': [1,2,3,4]}, ...}
    sbd_str: '002568' (6 chữ số)
    made_str: '001' (3 chữ số)
    """
    image = cv2.imread(blank_path)
    if image is None:
        return None
    corners = detect_corners(image)
    warped = warp_perspective(image, corners)

    r = BUBBLE_RADIUS - 2  # Tô nhỏ hơn bubble thật một chút

    # Tô Part I (hỗ trợ tô trùng: "AC" → tô cả A và C)
    if ans_p1:
        choice_map = {"A": 0, "B": 1, "C": 2, "D": 3}
        for q, ans in ans_p1.items():
            col_idx, row_idx = (q - 1) // 10, (q - 1) % 10
            cfg = PART1_COLS[col_idx]
            cy = int(cfg["start_y"] + row_idx * cfg["step_y"])
            for ch in str(ans):
                if ch in choice_map:
                    ci = choice_map[ch]
                    cx = int(cfg["start_x"] + ci * cfg["step_x"])
                    cv2.circle(warped, (cx, cy), r, (0, 0, 0), -1)

    # Tô Part II (hỗ trợ tô trùng: "X" → tô cả Đúng và Sai)
    if ans_p2:
        col_map = {"Dung": 0, "Sai": 1}
        for q, q_ans in ans_p2.items():
            blk = PART2_BLOCKS[q - 1]
            for ri, label in enumerate(PART2_ROWS):
                a = q_ans.get(label, "")
                if a == "X":
                    cy = int(blk["start_y"] + ri * PART2_STEP_Y)
                    for ci in range(2):
                        cx = int(blk["start_x"] + ci * PART2_STEP_X)
                        cv2.circle(warped, (cx, cy), r, (0, 0, 0), -1)
                elif a in col_map:
                    cx = int(blk["start_x"] + col_map[a] * PART2_STEP_X)
                    cy = int(blk["start_y"] + ri * PART2_STEP_Y)
                    cv2.circle(warped, (cx, cy), r, (0, 0, 0), -1)

    # Tô Part III
    if ans_p3:
        for q, data in ans_p3.items():
            blk = PART3_BLOCKS[q - 1]
            if data.get("sign"):
                cv2.circle(warped, (int(blk["sign_x"]), PART3_SIGN_Y), r, (0, 0, 0), -1)
            # comma_col: int hoặc list[int] (tô trùng)
            cc = data.get("comma_col", -1)
            ccs = cc if isinstance(cc, list) else [cc]
            for c in ccs:
                if 0 <= c < len(blk["cols_x"]):
                    cv2.circle(warped, (int(blk["cols_x"][c]), PART3_COMMA_Y), r, (0, 0, 0), -1)
            # digits: mỗi phần tử là int hoặc list[int] (tô trùng)
            for ci, d in enumerate(data.get("digits", [])):
                ds = d if isinstance(d, list) else [d]
                for dd in ds:
                    if 0 <= dd <= 9 and ci < len(blk["cols_x"]):
                        cx = int(blk["cols_x"][ci])
                        cy = int(PART3_DIGIT_START_Y + dd * PART3_DIGIT_STEP_Y)
                        cv2.circle(warped, (cx, cy), r, (0, 0, 0), -1)

    # Tô SBD
    if sbd_str:
        for ci, ch in enumerate(sbd_str):
            if ci < len(SBD_COLS_X) and ch.isdigit():
                d = int(ch)
                cx = SBD_COLS_X[ci]
                cy = SBD_MADE_DIGIT_Y[d]
                cv2.circle(warped, (int(cx), int(cy)), r, (0, 0, 0), -1)

    # Tô Mã đề
    if made_str:
        for ci, ch in enumerate(made_str):
            if ci < len(MADE_COLS_X) and ch.isdigit():
                d = int(ch)
                cx = MADE_COLS_X[ci]
                cy = SBD_MADE_DIGIT_Y[d]
                cv2.circle(warped, (int(cx), int(cy)), r, (0, 0, 0), -1)

    cv2.imwrite(output_path, warped)
    print(f"[TEST] Phiếu mô phỏng: {output_path}")
    return output_path


# ╔════════════════════════════════════════════════════════════════════════╗
# ║                          ENTRY POINT                                 ║
# ╚════════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    import sys

    test_image = r"c:\Users\Thang\Downloads\tracnghiem\QM.jpg"
    if len(sys.argv) > 1:
        test_image = sys.argv[1]

    # ────────────────────────────────────────────────────────
    # MODE 1: Calibration - chạy trước với phiếu trắng
    # ────────────────────────────────────────────────────────
    print("╔" + "═" * 58 + "╗")
    print("║  MODE 1: Calibration trên phiếu trắng                    ║")
    print("╚" + "═" * 58 + "╝")
    process_sheet(test_image, correct_answers=None, debug=True)

    # ────────────────────────────────────────────────────────
    # MODE 2: Test mô phỏng - tô bubble + chấm điểm
    # ────────────────────────────────────────────────────────
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║  MODE 2: Test mô phỏng (tô bubble ảo + chấm điểm)       ║")
    print("╚" + "═" * 58 + "╝")

    sim_p1 = {i: ["A", "B", "C", "D"][(i - 1) % 4] for i in range(1, 41)}
    sim_p2 = {q: {"a": "Dung", "b": "Sai", "c": "Dung", "d": "Sai"} for q in range(1, 9)}
    sim_p3 = {
        1: {"sign": False, "comma_col": -1, "digits": [1, 2, 3, 4]},
        2: {"sign": True,  "comma_col":  1, "digits": [5, 6, 7, -1]},
        3: {"sign": False, "comma_col": -1, "digits": [0, 0, 4, 2]},
        4: {"sign": False, "comma_col": -1, "digits": [-1, -1, -1, 8]},
        5: {"sign": True,  "comma_col": -1, "digits": [9, 9, 9, 9]},
        6: {"sign": False, "comma_col":  2, "digits": [3, 1, 4, 1]},
    }

    base = os.path.splitext(test_image)[0]
    sim_path = f"{base}_simtest.jpg"
    create_test_sheet(test_image, sim_path, sim_p1, sim_p2, sim_p3,
                      sbd_str="002568", made_str="001")

    sim_result = process_sheet(
        sim_path,
        correct_answers=SAMPLE_CORRECT,
        debug=False,
        pre_warped=True,
    )

    if sim_result:
        n = sum(1 for q in range(1, 41) if sim_result["part1"].get(q) == sim_p1[q])
        print(f"\n  ── Xác minh mô phỏng ──")
        print(f"  Phần I  : {n}/40 bubble đúng")
        print(f"  Phần III: {sim_result['part3']}")
        if n == 40:
            print("  ✓ PASS: 100% chính xác!")
        else:
            print(f"  ✗ FAIL: Chỉ đúng {n}/40")

    # ────────────────────────────────────────────────────────
    # MODE 3: Test 59% — bài thi đạt ~32/54 điểm
    # ────────────────────────────────────────────────────────
    import random
    random.seed(42)

    print("\n" + "╔" + "═" * 58 + "╗")
    print("║  MODE 3: Test 59% (mô phỏng ~32/54 điểm)                 ║")
    print("╚" + "═" * 58 + "╝")

    # --- Part I: 24/40 đúng, 16 sai ---
    correct_p1 = {i: ["A", "B", "C", "D"][(i - 1) % 4] for i in range(1, 41)}
    wrong_q1 = set(random.sample(range(1, 41), 16))
    stu_p1 = {}
    for i in range(1, 41):
        if i in wrong_q1:
            stu_p1[i] = random.choice([c for c in "ABCD" if c != correct_p1[i]])
        else:
            stu_p1[i] = correct_p1[i]

    # --- Part II: 5/8 đúng, 3 sai (đổi 1 ý → sai cả câu) ---
    wrong_q2 = set(random.sample(range(1, 9), 3))
    stu_p2 = {}
    for q in range(1, 9):
        if q in wrong_q2:
            stu_p2[q] = {"a": "Sai", "b": "Sai", "c": "Dung", "d": "Sai"}
        else:
            stu_p2[q] = {"a": "Dung", "b": "Sai", "c": "Dung", "d": "Sai"}

    # --- Part III: 3/6 đúng, 3 sai (đổi 1 digit) ---
    all_p3 = {
        1: {"sign": False, "comma_col": -1, "digits": [1, 2, 3, 4]},
        2: {"sign": True,  "comma_col":  1, "digits": [5, 6, 7, -1]},
        3: {"sign": False, "comma_col": -1, "digits": [0, 0, 4, 2]},
        4: {"sign": False, "comma_col": -1, "digits": [-1, -1, -1, 8]},
        5: {"sign": True,  "comma_col": -1, "digits": [9, 9, 9, 9]},
        6: {"sign": False, "comma_col":  2, "digits": [3, 1, 4, 1]},
    }
    wrong_q3 = set(random.sample(range(1, 7), 3))
    stu_p3 = {}
    for q in range(1, 7):
        if q in wrong_q3:
            d = {k: v for k, v in all_p3[q].items()}
            d["digits"] = list(d["digits"])
            for idx, dig in enumerate(d["digits"]):
                if dig >= 0:
                    d["digits"][idx] = (dig + 3) % 10  # đổi digit
                    break
            stu_p3[q] = d
        else:
            stu_p3[q] = all_p3[q]

    sim59_path = f"{base}_sim59.jpg"
    create_test_sheet(test_image, sim59_path, stu_p1, stu_p2, stu_p3,
                      sbd_str="001234", made_str="002")

    sim59_result = process_sheet(
        sim59_path,
        correct_answers=SAMPLE_CORRECT,
        debug=False,
        pre_warped=True,
    )

    if sim59_result:
        print(f"\n  ── Chi tiết 59% ──")
        print(f"  Part I  sai: câu {sorted(wrong_q1)}")
        print(f"  Part II sai: câu {sorted(wrong_q2)}")
        print(f"  Part III sai: câu {sorted(wrong_q3)}")

    # ────────────────────────────────────────────────────────
    # MODE 4: Test tô trùng — 5 trường hợp phải bị hủy
    # ────────────────────────────────────────────────────────
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║  MODE 4: Test tô trùng (5 trường hợp phải bị hủy)        ║")
    print("╚" + "═" * 58 + "╝")

    # Bắt đầu từ đáp án đúng, thêm 5 chỗ tô trùng
    dup_p1 = {i: ["A", "B", "C", "D"][(i - 1) % 4] for i in range(1, 41)}
    dup_p1[5]  = "AC"   # ① Part I Q5: tô cả A + C → X → mất 1 điểm
    dup_p1[18] = "BD"   # ② Part I Q18: tô cả B + D → X → mất 1 điểm

    dup_p2 = {q: {"a": "Dung", "b": "Sai", "c": "Dung", "d": "Sai"} for q in range(1, 9)}
    dup_p2[4] = {"a": "X", "b": "Sai", "c": "Dung", "d": "Sai"}  # ③ Part II Q4 ý a: tô cả Đúng+Sai → mất Q4

    dup_p3 = {
        1: {"sign": False, "comma_col": -1,    "digits": [[1, 4], 2, 3, 4]},  # ④ Q1 cột 1: tô cả 1+4 → hủy cột
        2: {"sign": True,  "comma_col": [0, 2], "digits": [5, 6, 7, -1]},     # ⑤ Q2: tô 2 dấu phẩy → hủy comma
        3: {"sign": False, "comma_col": -1,    "digits": [0, 0, 4, 2]},
        4: {"sign": False, "comma_col": -1,    "digits": [-1, -1, -1, 8]},
        5: {"sign": True,  "comma_col": -1,    "digits": [9, 9, 9, 9]},
        6: {"sign": False, "comma_col":  2,    "digits": [3, 1, 4, 1]},
    }

    dup_path = f"{base}_simdup.jpg"
    create_test_sheet(test_image, dup_path, dup_p1, dup_p2, dup_p3,
                      sbd_str="002568", made_str="001")

    dup_result = process_sheet(
        dup_path,
        correct_answers=SAMPLE_CORRECT,
        debug=False,
        pre_warped=True,
    )

    if dup_result:
        print(f"\n  ── Xác minh tô trùng ──")
        p1 = dup_result["part1"]
        print(f"  ① Q5  = '{p1.get(5, '?')}' (đúng=A, tô AC)  → {'✓ HỦY' if p1.get(5) in ('X', '') else '✗ LỖI'}")
        print(f"  ② Q18 = '{p1.get(18, '?')}' (đúng=B, tô BD)  → {'✓ HỦY' if p1.get(18) in ('X', '') else '✗ LỖI'}")
        p2 = dup_result["part2"]
        q4a = p2.get(4, {}).get("a", "?")
        print(f"  ③ Q4.a = '{q4a}' (tô Đ+S)            → {'✓ HỦY' if q4a in ('X', '') else '✗ LỖI'}")
        p3 = dup_result["part3"]
        print(f"  ④ P3.Q1 = '{p3.get(1, '?')}' (đúng=1234, cột1 tô 1+4) → {'✓ HỦY cột' if p3.get(1) != '1234' else '✗ LỖI'}")
        print(f"  ⑤ P3.Q2 = '{p3.get(2, '?')}' (đúng=-5.67, 2 comma)    → {'✓ HỦY comma' if p3.get(2) != '-5.67' else '✗ LỖI'}")

    # ────────────────────────────────────────────────────────
    # MODE 5: Chấm ảnh thật (uncomment khi có ảnh đã tô)
    # ────────────────────────────────────────────────────────
    # result = process_sheet("path/to/filled_sheet.jpg", SAMPLE_CORRECT, debug=True)

    # ────────────────────────────────────────────────────────
    # MODE 6: Chấm hàng loạt
    # ────────────────────────────────────────────────────────
    # results = batch_process(r"path\to\folder", SAMPLE_CORRECT, debug=True)
