"""
HỆ THỐNG CHẤM TRẮC NGHIỆM TỰ ĐỘNG
====================================
Streamlit web app — dành cho giáo viên.

Cách chạy:
  streamlit run app.py

Workflow:
  1. Nhập cấu trúc đề (số câu P1/P2/P3)
  2. Nhập đáp án (Excel / JSON / thủ công)
  3. Upload ảnh phiếu thi
  4. Xem kết quả + Tải Excel
"""

import os, sys, json, io, tempfile, time
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np

# ── Setup paths ──
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
TEMPLATES_DIR = ROOT_DIR / "templates"
ANSWERS_DIR = ROOT_DIR / "answers"
ANSWERS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
import hi as grader

# ╔═══════════════════════════════════════════════════════════╗
# ║                    PAGE CONFIG                             ║
# ╚═══════════════════════════════════════════════════════════╝

st.set_page_config(
    page_title="Chấm Trắc Nghiệm",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──
st.markdown("""
<style>
    .stApp { max-width: 1400px; margin: 0 auto; }
    .score-big { font-size: 2.5rem; font-weight: bold; color: #2F5496; }
    .score-pass { color: #27AE60; }
    .score-fail { color: #E74C3C; }
    div[data-testid="stMetric"] { background: #f8f9fa; border-radius: 8px; padding: 12px; }
</style>
""", unsafe_allow_html=True)


# ╔═══════════════════════════════════════════════════════════╗
# ║                    SESSION STATE                           ║
# ╚═══════════════════════════════════════════════════════════╝

def init_state():
    defaults = {
        "num_p1": 40, "num_p2": 8, "num_p3": 6,
        "answers": None,
        "answers_source": "",
        "results": [],
        "graded": False,
        "template_loaded": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ╔═══════════════════════════════════════════════════════════╗
# ║                 HELPER: LOAD TEMPLATE                      ║
# ╚═══════════════════════════════════════════════════════════╝

def ensure_template():
    if not st.session_state.template_loaded:
        tpl_path = TEMPLATES_DIR / "template_default.json"
        if tpl_path.exists():
            grader.load_template(str(tpl_path))
        st.session_state.template_loaded = True


# ╔═══════════════════════════════════════════════════════════╗
# ║           HELPER: PARSE ANSWER KEY FROM EXCEL              ║
# ╚═══════════════════════════════════════════════════════════╝

def parse_answers_excel(file_bytes, num_p1, num_p2, num_p3):
    """
    Parse đáp án từ file Excel.

    Hỗ trợ 2 format:

    Format 1 (nhiều sheet):
      Sheet "Phan1" hoặc "Part1": cột Câu + Đáp án (A/B/C/D)
      Sheet "Phan2" hoặc "Part2": cột Câu + a + b + c + d (Đúng/Sai hoặc Dung/Sai)
      Sheet "Phan3" hoặc "Part3": cột Câu + Đáp án (số)

    Format 2 (1 sheet):
      Tất cả trên 1 sheet, các phần cách nhau bằng dòng trống.
      Hoặc cột A = "P1", "P2", "P3" để phân biệt.
    """
    xls = pd.ExcelFile(io.BytesIO(file_bytes))
    answers = {"part1": {}, "part2": {}, "part3": {}}

    sheet_names_lower = {s.lower(): s for s in xls.sheet_names}

    # ── Part 1 ──
    p1_sheet = None
    for key in ["phan1", "part1", "phần 1", "phan 1", "p1", "phần i", "phan i"]:
        if key in sheet_names_lower:
            p1_sheet = sheet_names_lower[key]
            break

    if p1_sheet is None and len(xls.sheet_names) >= 1:
        p1_sheet = xls.sheet_names[0]

    if p1_sheet:
        df = pd.read_excel(xls, sheet_name=p1_sheet, header=0)
        df.columns = [str(c).strip().lower() for c in df.columns]
        # Tìm cột câu hỏi và đáp án
        q_col = next((c for c in df.columns if c in ["câu", "cau", "q", "stt", "question"]), df.columns[0])
        a_col = next((c for c in df.columns if c in ["đáp án", "dap an", "answer", "da", "đa"]), df.columns[-1])
        for _, row in df.iterrows():
            q = row[q_col]
            a = str(row[a_col]).strip().upper()
            if pd.notna(q) and a in ["A", "B", "C", "D"]:
                answers["part1"][int(q)] = a

    # ── Part 2 ──
    p2_sheet = None
    for key in ["phan2", "part2", "phần 2", "phan 2", "p2", "phần ii", "phan ii"]:
        if key in sheet_names_lower:
            p2_sheet = sheet_names_lower[key]
            break

    if p2_sheet is None and len(xls.sheet_names) >= 2:
        p2_sheet = xls.sheet_names[1]

    if p2_sheet and num_p2 > 0:
        df = pd.read_excel(xls, sheet_name=p2_sheet, header=0)
        df.columns = [str(c).strip().lower() for c in df.columns]
        q_col = next((c for c in df.columns if c in ["câu", "cau", "q", "stt"]), df.columns[0])
        for _, row in df.iterrows():
            q = row[q_col]
            if pd.notna(q):
                qi = int(q)
                q_ans = {}
                for label in ["a", "b", "c", "d"]:
                    val = str(row.get(label, "")).strip()
                    if val.lower() in ["đúng", "dung", "đ", "d", "true", "t", "1"]:
                        q_ans[label] = "Dung"
                    else:
                        q_ans[label] = "Sai"
                answers["part2"][qi] = q_ans

    # ── Part 3 ──
    p3_sheet = None
    for key in ["phan3", "part3", "phần 3", "phan 3", "p3", "phần iii", "phan iii"]:
        if key in sheet_names_lower:
            p3_sheet = sheet_names_lower[key]
            break

    if p3_sheet is None and len(xls.sheet_names) >= 3:
        p3_sheet = xls.sheet_names[2]

    if p3_sheet and num_p3 > 0:
        df = pd.read_excel(xls, sheet_name=p3_sheet, header=0)
        df.columns = [str(c).strip().lower() for c in df.columns]
        q_col = next((c for c in df.columns if c in ["câu", "cau", "q", "stt"]), df.columns[0])
        a_col = next((c for c in df.columns if c in ["đáp án", "dap an", "answer", "da", "đa", "số", "so"]), df.columns[-1])
        for _, row in df.iterrows():
            q = row[q_col]
            a = str(row[a_col]).strip()
            if pd.notna(q) and a and a != "nan":
                answers["part3"][int(q)] = a

    return answers


def parse_answers_json(file_bytes):
    """Parse đáp án từ file JSON (format de_mau.json)."""
    data = json.loads(file_bytes)
    answers = {"part1": {}, "part2": {}, "part3": {}}

    if "part1" in data:
        for k, v in data["part1"].items():
            answers["part1"][int(k)] = v
    if "part2" in data:
        for k, v in data["part2"].items():
            answers["part2"][int(k)] = v
    if "part3" in data:
        for k, v in data["part3"].items():
            answers["part3"][int(k)] = v

    return answers


def answers_to_json_dict(answers, exam_name=""):
    """Convert answers dict → JSON-compatible dict."""
    return {
        "exam_name": exam_name,
        "date": datetime.now().strftime("%Y-%m-%d"),
        "part1": {str(k): v for k, v in sorted(answers.get("part1", {}).items())},
        "part2": {str(k): v for k, v in sorted(answers.get("part2", {}).items())},
        "part3": {str(k): v for k, v in sorted(answers.get("part3", {}).items())},
    }


# ╔═══════════════════════════════════════════════════════════╗
# ║                      SIDEBAR                               ║
# ╚═══════════════════════════════════════════════════════════╝

with st.sidebar:
    st.title("Cau hinh de thi")
    st.markdown("---")

    st.session_state.num_p1 = st.slider(
        "Phan I — Trac nghiem (ABCD)", 0, 40,
        st.session_state.num_p1, help="So cau trac nghiem nhieu lua chon"
    )
    st.session_state.num_p2 = st.slider(
        "Phan II — Dung/Sai", 0, 8,
        st.session_state.num_p2, help="So cau dung/sai (moi cau 4 y a,b,c,d)"
    )
    st.session_state.num_p3 = st.slider(
        "Phan III — Dien so", 0, 6,
        st.session_state.num_p3, help="So cau dien so (moi cau 4 chu so)"
    )

    total_q = st.session_state.num_p1 + st.session_state.num_p2 + st.session_state.num_p3
    st.metric("Tong so cau", f"{total_q}")

    st.markdown("---")
    st.caption("Phien ban 1.0 — OMR Grader")


# ╔═══════════════════════════════════════════════════════════╗
# ║                      MAIN TABS                             ║
# ╚═══════════════════════════════════════════════════════════╝

tab1, tab2, tab3 = st.tabs(["1. Dap an", "2. Cham bai", "3. Ket qua"])


# ────────────────────────────────────────────────────────────
# TAB 1: NHAP DAP AN
# ────────────────────────────────────────────────────────────
with tab1:
    st.header("Nhap dap an")

    method = st.radio(
        "Chon cach nhap:",
        ["Upload file (Excel/JSON)", "Nhap thu cong"],
        horizontal=True,
    )

    if method == "Upload file (Excel/JSON)":
        uploaded = st.file_uploader(
            "Chon file dap an",
            type=["xlsx", "xls", "json"],
            help="Excel: 3 sheet (Phan1, Phan2, Phan3) hoac JSON format de_mau.json",
        )

        if uploaded:
            try:
                raw = uploaded.read()
                if uploaded.name.endswith(".json"):
                    answers = parse_answers_json(raw)
                    st.session_state.answers_source = f"JSON: {uploaded.name}"
                else:
                    answers = parse_answers_excel(
                        raw,
                        st.session_state.num_p1,
                        st.session_state.num_p2,
                        st.session_state.num_p3,
                    )
                    st.session_state.answers_source = f"Excel: {uploaded.name}"

                st.session_state.answers = answers
                st.success(f"Da doc dap an: P1={len(answers['part1'])} cau, "
                          f"P2={len(answers['part2'])} cau, P3={len(answers['part3'])} cau")
            except Exception as e:
                st.error(f"Loi doc file: {e}")

    else:  # Nhap thu cong
        st.subheader("Phan I — Trac nghiem")
        if st.session_state.num_p1 > 0:
            cols_per_row = 5
            p1_answers = {}
            rows_needed = (st.session_state.num_p1 + cols_per_row - 1) // cols_per_row

            for row_idx in range(rows_needed):
                cols = st.columns(cols_per_row)
                for col_idx, col in enumerate(cols):
                    q = row_idx * cols_per_row + col_idx + 1
                    if q <= st.session_state.num_p1:
                        with col:
                            val = st.selectbox(
                                f"Cau {q}",
                                ["", "A", "B", "C", "D"],
                                key=f"p1_q{q}",
                            )
                            if val:
                                p1_answers[q] = val
        else:
            p1_answers = {}

        st.subheader("Phan II — Dung/Sai")
        p2_answers = {}
        if st.session_state.num_p2 > 0:
            for q in range(1, st.session_state.num_p2 + 1):
                st.markdown(f"**Cau {q}:**")
                c1, c2, c3, c4 = st.columns(4)
                q_ans = {}
                for col, label in zip([c1, c2, c3, c4], ["a", "b", "c", "d"]):
                    with col:
                        val = st.selectbox(
                            f"Y {label})",
                            ["Dung", "Sai"],
                            key=f"p2_q{q}_{label}",
                        )
                        q_ans[label] = val
                p2_answers[q] = q_ans

        st.subheader("Phan III — Dien so")
        p3_answers = {}
        if st.session_state.num_p3 > 0:
            cols = st.columns(min(st.session_state.num_p3, 3))
            for i, q in enumerate(range(1, st.session_state.num_p3 + 1)):
                with cols[i % len(cols)]:
                    val = st.text_input(
                        f"Cau {q} (VD: -5.67)",
                        key=f"p3_q{q}",
                    )
                    if val.strip():
                        p3_answers[q] = val.strip()

        if st.button("Luu dap an", type="primary"):
            answers = {"part1": p1_answers, "part2": p2_answers, "part3": p3_answers}
            st.session_state.answers = answers
            st.session_state.answers_source = "Nhap thu cong"
            st.success("Da luu dap an!")

    # ── Hien thi dap an hien tai ──
    if st.session_state.answers:
        with st.expander("Xem dap an da nhap", expanded=False):
            ans = st.session_state.answers
            st.caption(f"Nguon: {st.session_state.answers_source}")

            if ans.get("part1"):
                st.markdown("**Phan I:**")
                p1_text = "  ".join(f"Q{q}:{a}" for q, a in sorted(ans["part1"].items()))
                st.code(p1_text, language=None)

            if ans.get("part2"):
                st.markdown("**Phan II:**")
                for q, qa in sorted(ans["part2"].items()):
                    items = ", ".join(f"{k}={v}" for k, v in qa.items())
                    st.text(f"  Q{q}: {items}")

            if ans.get("part3"):
                st.markdown("**Phan III:**")
                p3_text = "  ".join(f"Q{q}: {a}" for q, a in sorted(ans["part3"].items()))
                st.code(p3_text, language=None)

            # Download JSON
            json_data = answers_to_json_dict(ans, "Dap an")
            st.download_button(
                "Tai dap an (JSON)",
                data=json.dumps(json_data, ensure_ascii=False, indent=4),
                file_name="dap_an.json",
                mime="application/json",
            )


# ────────────────────────────────────────────────────────────
# TAB 2: CHAM BAI
# ────────────────────────────────────────────────────────────
with tab2:
    st.header("Cham bai")

    if not st.session_state.answers:
        st.warning("Vui long nhap dap an truoc (Tab 1).")
    else:
        st.info(f"Dap an: {st.session_state.answers_source} — "
               f"P1={len(st.session_state.answers.get('part1', {}))} | "
               f"P2={len(st.session_state.answers.get('part2', {}))} | "
               f"P3={len(st.session_state.answers.get('part3', {}))}")

        uploaded_images = st.file_uploader(
            "Upload anh phieu thi",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
            accept_multiple_files=True,
            help="Chon 1 hoac nhieu anh. Ho tro: JPG, PNG, BMP, TIFF.",
        )

        if uploaded_images and st.button("Bat dau cham", type="primary"):
            ensure_template()

            # Chuyen answers sang format grader can
            correct = {
                "part1": {int(k): v for k, v in st.session_state.answers.get("part1", {}).items()},
                "part2": {int(k): v for k, v in st.session_state.answers.get("part2", {}).items()},
                "part3": {int(k): v for k, v in st.session_state.answers.get("part3", {}).items()},
            }

            results = []
            progress = st.progress(0, text="Dang cham...")

            for i, img_file in enumerate(uploaded_images):
                progress.progress(
                    (i) / len(uploaded_images),
                    text=f"Dang cham {i+1}/{len(uploaded_images)}: {img_file.name}",
                )

                # Luu tam anh
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    tmp.write(img_file.read())
                    tmp_path = tmp.name

                try:
                    result = grader.process_sheet(
                        tmp_path,
                        correct_answers=correct,
                        debug=True,
                    )
                    if result:
                        result["filename"] = img_file.name
                        # Doc anh ket qua
                        base = os.path.splitext(tmp_path)[0]
                        result_img = f"{base}_result.jpg"
                        if os.path.exists(result_img):
                            result["result_image_path"] = result_img
                        results.append(result)
                    else:
                        st.warning(f"Khong cham duoc: {img_file.name}")
                except Exception as e:
                    st.error(f"Loi khi cham {img_file.name}: {e}")
                finally:
                    # Xoa file tam (giu result image)
                    try:
                        os.unlink(tmp_path)
                    except:
                        pass

            progress.progress(1.0, text="Hoan thanh!")
            st.session_state.results = results
            st.session_state.graded = True
            st.success(f"Da cham xong {len(results)}/{len(uploaded_images)} bai!")
            st.rerun()


# ────────────────────────────────────────────────────────────
# TAB 3: KET QUA
# ────────────────────────────────────────────────────────────
with tab3:
    st.header("Ket qua cham bai")

    results = st.session_state.results

    if not results:
        st.info("Chua co ket qua. Vui long cham bai truoc (Tab 2).")
    else:
        # ── Thong ke tong quan ──
        total_students = len(results)
        scores = [r.get("score", 0) or 0 for r in results]
        max_score = results[0].get("max_score", 54) if results else 54

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("So bai", total_students)
        with col2:
            avg = sum(scores) / len(scores) if scores else 0
            st.metric("Diem TB", f"{avg:.1f}/{max_score}")
        with col3:
            passed = sum(1 for s in scores if s >= max_score / 2)
            st.metric("Dat (>=50%)", f"{passed}/{total_students}")
        with col4:
            st.metric("Cao nhat", f"{max(scores)}/{max_score}" if scores else "—")

        st.markdown("---")

        # ── Bang diem ──
        st.subheader("Bang diem")
        table_data = []
        for i, r in enumerate(sorted(results, key=lambda x: x.get("sbd", "")), 1):
            s = r.get("scores", {})
            total = r.get("score", 0) or 0
            d10 = round(total / max_score * 10, 2) if max_score > 0 else 0
            table_data.append({
                "STT": i,
                "SBD": r.get("sbd", "?"),
                "Ma de": r.get("made", "?"),
                "P1": s.get("part1", 0) or 0,
                "P2": s.get("part2", 0) or 0,
                "P3": s.get("part3", 0) or 0,
                "Tong": total,
                "Diem 10": d10,
                "File": r.get("filename", ""),
            })

        df = pd.DataFrame(table_data)
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Diem 10": st.column_config.NumberColumn(format="%.2f"),
            },
        )

        # ── Xuat Excel ──
        st.subheader("Xuat ket qua")
        col_dl1, col_dl2 = st.columns(2)

        with col_dl1:
            # Excel bang diem
            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                excel_path = tmp.name
            grader.export_excel(results, excel_path)
            with open(excel_path, "rb") as f:
                st.download_button(
                    "Tai bang diem Excel",
                    data=f.read(),
                    file_name=f"bang_diem_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                )
            try:
                os.unlink(excel_path)
            except:
                pass

        # ── Anh ket qua ──
        st.subheader("Anh ket qua chi tiet")
        for r in results:
            img_path = r.get("result_image_path")
            if img_path and os.path.exists(img_path):
                with st.expander(
                    f"SBD: {r.get('sbd', '?')} — MD: {r.get('made', '?')} — "
                    f"Diem: {r.get('score', 0)}/{max_score}",
                    expanded=False,
                ):
                    st.image(img_path, use_container_width=True)
                    with open(img_path, "rb") as f:
                        st.download_button(
                            "Tai anh",
                            data=f.read(),
                            file_name=f"SBD_{r.get('sbd', '?')}_MD_{r.get('made', '?')}.jpg",
                            mime="image/jpeg",
                            key=f"dl_img_{r.get('sbd', '')}_{r.get('made', '')}",
                        )
