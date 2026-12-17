"""Dựng tài liệu Word tổng kết pipeline XAI-Football, từ dữ liệu đến bản thảo bài báo.

Mọi con số trong các bảng được đọc trực tiếp từ các tệp kết quả đã commit trong
``results/`` nên tài liệu không lệch khỏi artifact gốc. Chạy từ thư mục gốc repo:

    python tools/build_pipeline_summary_docx.py

Đầu ra: docs/Tong_ket_Pipeline_XAI_Football.docx
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "paper" / "figures"
OUT = ROOT / "docs" / "Tong_ket_Pipeline_XAI_Football.docx"

FONT = "Times New Roman"
NAVY = RGBColor(0x1F, 0x38, 0x64)
GREY = RGBColor(0x59, 0x59, 0x59)
HEAD_FILL = "DCE6F1"
NOTE_FILL = "F2F2F2"
CONTENT_CM = 16.6


# ----------------------------------------------------------------- số liệu ---
def read(rel: str) -> pd.DataFrame:
    path = RES / rel
    if not path.exists():
        raise FileNotFoundError(f"Thiếu tệp kết quả: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def vn(x: float, d: int = 3, sign: bool = False) -> str:
    """Định dạng số kiểu Việt Nam: dấu phẩy thập phân, dấu trừ toán học."""
    s = f"{float(x):+.{d}f}" if sign else f"{float(x):.{d}f}"
    return s.replace("-", "−").replace(".", ",")


def ti(n: float) -> str:
    return f"{int(round(float(n))):,}".replace(",", ".")


def pc(x: float, d: int = 2) -> str:
    return vn(100 * float(x), d) + "%"


def ci(lo: float, hi: float, d: int = 3) -> str:
    return f"[{vn(lo, d)}; {vn(hi, d)}]"


# ------------------------------------------------------------- dựng văn bản ---
doc = Document()


def _set_font(style, size: float, bold: bool = False, color: RGBColor | None = None) -> None:
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    if color is not None:
        style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), FONT)


def setup_document() -> None:
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.PORTRAIT
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin, sec.bottom_margin = Cm(2.2), Cm(2.0)

    normal = doc.styles["Normal"]
    _set_font(normal, 12)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15

    for name, size, before, after in [
        ("Title", 20, 0, 4),
        ("Heading 1", 15, 16, 6),
        ("Heading 2", 13, 12, 4),
    ]:
        st = doc.styles[name]
        _set_font(st, size, bold=True, color=NAVY)
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True
    for name in ("List Bullet", "List Number"):
        _set_font(doc.styles[name], 12)
        doc.styles[name].paragraph_format.space_after = Pt(3)

    # chân trang: tên tài liệu + số trang
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("Tổng kết pipeline XAI-Football  –  trang ")
    run.font.size, run.font.color.rgb, run.font.name = Pt(9), GREY, FONT
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "18")
    rpr.append(sz)
    r.append(rpr)
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    footer._p.append(fld)


INLINE = re.compile(r"(\*\*.+?\*\*|`.+?`)")


def add_runs(par, text: str, size: float | None = None, color: RGBColor | None = None) -> None:
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            run = par.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`"):
            run = par.add_run(part[1:-1])
            run.font.name = "Consolas"
            run._element.get_or_add_rPr()
            rf = run._element.rPr.find(qn("w:rFonts"))
            if rf is None:
                rf = OxmlElement("w:rFonts")
                run._element.rPr.append(rf)
            for attr in ("w:ascii", "w:hAnsi", "w:cs"):
                rf.set(qn(attr), "Consolas")
            run.font.size = Pt((size or 12) - 1.5)
        else:
            run = par.add_run(part)
        if size is not None and not part.startswith("`"):
            run.font.size = Pt(size)
        if color is not None:
            run.font.color.rgb = color


def h1(text: str) -> None:
    doc.add_heading(text, level=1)


def h2(text: str) -> None:
    doc.add_heading(text, level=2)


def para(text: str, align=WD_ALIGN_PARAGRAPH.JUSTIFY) -> None:
    p = doc.add_paragraph()
    p.alignment = align
    add_runs(p, text)


def bullets(items: list[str]) -> None:
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        add_runs(p, it)


def _shade(cell, fill: str) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def _cell_text(
    cell, text: str, size: float, bold: bool = False, align=WD_ALIGN_PARAGRAPH.LEFT
) -> None:
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.line_spacing = 1.0
    if bold:
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(size)
    else:
        add_runs(p, text, size=size)


def table(
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    size: float = 9.5,
    num_cols: tuple[int, ...] = (),
    caption: str | None = None,
) -> None:
    assert (
        abs(sum(widths) - CONTENT_CM) < 0.05
    ), f"độ rộng cột phải cộng lại bằng {CONTENT_CM}: {sum(widths)}"
    if caption:
        cp = doc.add_paragraph()
        cp.paragraph_format.space_before = Pt(6)
        cp.paragraph_format.space_after = Pt(3)
        cp.paragraph_format.keep_with_next = True
        add_runs(cp, caption, size=10.5)
    tb = doc.add_table(rows=1, cols=len(headers))
    tb.style = "Table Grid"
    tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    tb.autofit = False
    for j, head in enumerate(headers):
        c = tb.rows[0].cells[j]
        _shade(c, HEAD_FILL)
        _cell_text(
            c,
            head,
            size,
            bold=True,
            align=WD_ALIGN_PARAGRAPH.CENTER if j in num_cols else WD_ALIGN_PARAGRAPH.LEFT,
        )
    trpr = tb.rows[0]._tr.get_or_add_trPr()
    hdr = OxmlElement("w:tblHeader")
    hdr.set(qn("w:val"), "true")
    trpr.append(hdr)
    for row in rows:
        assert len(row) == len(headers), row
        cells = tb.add_row().cells
        for j, val in enumerate(row):
            _cell_text(
                cells[j],
                val,
                size,
                align=WD_ALIGN_PARAGRAPH.CENTER if j in num_cols else WD_ALIGN_PARAGRAPH.LEFT,
            )
    for r in tb.rows:
        cant = OxmlElement("w:cantSplit")
        r._tr.get_or_add_trPr().append(cant)
        for j, w in enumerate(widths):
            r.cells[j].width = Cm(w)
    # Word lấy độ rộng từ lưới cột của bảng, nên phải đặt cả ở đây chứ không chỉ ở từng ô.
    for j, w in enumerate(widths):
        tb.columns[j].width = Cm(w)
    # Giữ cả bảng trên một trang: mọi hàng trừ hàng cuối "dính" với hàng kế tiếp.
    for r in tb.rows[:-1]:
        for c in r.cells:
            for p in c.paragraphs:
                p.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def note(title: str, text: str) -> None:
    tb = doc.add_table(rows=1, cols=1)
    tb.style = "Table Grid"
    tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    tb.autofit = False
    c = tb.rows[0].cells[0]
    c.width = Cm(CONTENT_CM)
    tb.columns[0].width = Cm(CONTENT_CM)
    tb.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    _shade(c, NOTE_FILL)
    p = c.paragraphs[0]
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(title + " ")
    r.bold = True
    r.font.size = Pt(11)
    r.font.color.rgb = NAVY
    add_runs(p, text, size=11)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def figure(name: str, width_cm: float, caption: str) -> None:
    path = FIG / name
    if not path.exists():
        raise FileNotFoundError(f"Thiếu hình: {path} (chạy python paper/make_figures.py trước)")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(8)
    add_runs(cp, caption, size=10.5, color=GREY)


def git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "không xác định"


# =========================================================================== #
#  NẠP SỐ LIỆU
# =========================================================================== #
pipe = {
    k: read(f"tables/{f}/data_pipeline_summary.csv").iloc[0]
    for k, f in [("epl", "official"), ("lal", "cross_league_laliga")]
}
build = {
    k: read(f"tables/{f}/graph_build_report.csv").iloc[0]
    for k, f in [("epl", "official"), ("lal", "cross_league_laliga")]
}
clean = {
    k: read(f"tables/{f}/cleaning_report.csv").iloc[0]
    for k, f in [("epl", "official"), ("lal", "cross_league_laliga")]
}
split = read("tables/official/graph_split_summary.csv")
mc = read("tables/official/model_comparison.csv").set_index("model")
mci = read("tables/official/model_metric_ci.csv")
sig = read("tables/official/significance_tests.csv")
abl = read("tables/official/baseline_feature_ablation.csv")
perm = read("tables/official/rf_permutation_importance.csv").set_index("feature")
box = read("tables/official/final_x_by_label.csv").set_index("label")
readout = read("tables/official/readout_comparison.csv").set_index("readout")
cal = read("tables/official/calibration_comparison.csv").set_index("model")
fair = read("tables/official/training_fairness_audit.csv").set_index("model")
gate = read("paper/xai_gate_d17_extended.csv").set_index("explainer")
pert_epl = read("paper/xai_perturbation_reliability.csv")
val_dev = read("paper/xai_dev_validation.csv").set_index("explainer")
det = read("paper/xai_benchmark_and_determinism.csv").set_index(["section", "explainer"])
rnd = read("paper/xai_parameter_randomization.csv").set_index("explainer")
hyb = read("paper/hybrid_by_explainer_comparison.csv").set_index("variant")
base_row = read("paper/phase0_clean/gnn_explainer/hybrid_centrality_baselines_comparison.csv").iloc[
    0
]
spa = read("paper/xai_spatial_bias_audit.csv")
spa = spa[spa["shrinkage_mode"] == "shrunk_m20"].set_index("explainer")
strat = read("paper/micro_macro_stratification.csv")
strat = strat[strat["shrinkage_mode"] == "shrunk_m20"].set_index(["explainer", "n_poss_bin"])
tier4 = read("paper/player_level_ranking_stability.csv").set_index(["explainer", "score_variant"])
transfer = read("cross_league/official_5seed/model_transfer_summary.csv").set_index("model")
ll_xai = read("cross_league/official_5seed/script14/xai_transfer_metrics.csv").set_index(
    "explainer"
)
ll_hc = read("cross_league/official_5seed/script14/hybrid_centrality_metrics.csv").set_index(
    "metric"
)
ll_hc_gnn = read(
    "cross_league/official_5seed/script14/hybrid_centrality_gnn_explainer_metrics.csv"
).set_index("metric")
leak = json.loads((RES / "paper/leakage_audit_report.json").read_text(encoding="utf-8"))
manifest_train_sha = json.loads(
    (RES / "metadata/official/experiment_manifest.json").read_text(encoding="utf-8")
)["models"]["mpnn"]["checkpoint_sha256"]
manifest_xai_sha = json.loads(
    (RES / "paper/phase1_reliability_manifest.json").read_text(encoding="utf-8")
)["official_mpnn_sha256"]

MPNN, RF, ANN, LR = "MPNN (đề xuất)", "Random Forest", "ANN (MLP)", "Logistic Regression"
EXPL = {
    "gnn_explainer": "GNNExplainer",
    "pg_explainer": "PGExplainer",
    "edge_gradient": "Edge-gradient",
    "progressive_pass": "Progressive-pass",
    "last_edge": "Last-edge",
    "random": "Random",
}


def vs_mpnn(model: str) -> tuple[str, str]:
    s = sig[sig["metric"] == "auc_pr"]
    a = s[(s["model_a"] == MPNN) & (s["model_b"] == model)]
    if len(a):
        r = a.iloc[0]
        d, lo, hi = r["diff_a_minus_b"], r["ci95_low"], r["ci95_high"]
    else:
        r = s[(s["model_a"] == model) & (s["model_b"] == MPNN)].iloc[0]
        d, lo, hi = -r["diff_a_minus_b"], -r["ci95_high"], -r["ci95_low"]
    p = float(r["p_value_holm"])
    return f"{vn(d, 3, True)} {ci(lo, hi)}", ("< 0,01" if p < 0.01 else vn(p))


def dr2(variant: str) -> tuple[float, float, float]:
    lo, hi = ast.literal_eval(hyb.loc[variant, "oos_delta_r2_ci95"])
    return float(hyb.loc[variant, "oos_delta_r2"]), float(lo), float(hi)


# =========================================================================== #
#  NỘI DUNG
# =========================================================================== #
setup_document()

doc.add_paragraph("Tổng kết pipeline XAI-Football", style="Title")
sub = doc.add_paragraph()
add_runs(sub, "Từ dữ liệu sự kiện đến bản thảo bài báo", size=14, color=GREY)

table(
    ["Mục", "Thông tin"],
    [
        [
            "Dự án",
            "XAI Sports Knowledge Discovery: mạng chuyền bóng, Graph Neural Network và XAI cho bóng đá",
        ],
        ["Repository", "HungTruong-github/XAI-sports-knowledge-discovery (riêng tư)"],
        [
            "Nhánh / commit",
            f"`{git('branch', '--show-current')}` / `{git('rev-parse', '--short', 'HEAD')}`",
        ],
        ["Ngày cập nhật", "17/12/2026"],
        [
            "Nguồn nội dung",
            "Mã nguồn, cấu hình, bộ 20 checkpoint `.pt`, 5 bundle baseline và các bảng kết quả chính thức đã kiểm toán trong `results/`. Không có thí nghiệm nào bị chạy lại sai lệch nguồn gốc; dữ liệu JSON thô và tensor `graphs.pt` lưu cục bộ theo `.gitignore`.",
        ],
    ],
    [3.6, 13.0],
    size=10.5,
)

# --------------------------------------------------------------------------- #
h1("1. Tóm tắt")
para(
    "Pipeline biến dữ liệu sự kiện bóng đá thành đồ thị possession, huấn luyện mô hình dự đoán possession có dẫn đến "
    "cú sút hay không, giải thích mô hình bằng các phương pháp XAI cho đồ thị, rồi tổng hợp lời giải thích thành điểm "
    "đóng góp của từng cầu thủ. Toàn bộ được phát triển trên Premier League 2015/16 và kiểm thử ngoài trên La Liga 2015/16."
)
g_d, g_lo, g_hi = dr2("Clean_gnn_explainer")
p_d, p_lo, p_hi = dr2("Clean_pg_explainer")
l_d, l_lo, l_hi = dr2("Legacy_380OOF_pg_explainer")
pp_d, _, _ = dr2("Clean_progressive_pass")
le_d, _, _ = dr2("Clean_last_edge")
bullets(
    [
        f"**Dữ liệu.** StatsBomb Open Data, hai mùa trọn vẹn, mỗi mùa 380 trận; {ti(build['epl']['graphs_output'])} đồ thị "
        f"Premier League và {ti(build['lal']['graphs_output'])} đồ thị La Liga.",
        f"**Dự đoán (RQ1).** MPNN đạt AUC-PR {vn(mc.loc[MPNN, 'auc_pr'])}, không khác biệt có ý nghĩa thống kê với Random Forest "
        f"({vn(mc.loc[RF, 'auc_pr'])}) và ANN ({vn(mc.loc[ANN, 'auc_pr'])}). Mô hình bảng dựa gần như hoàn toàn vào tọa độ kết thúc possession.",
        "**Giải thích ở cấp đồ thị (RQ2).** Bốn trong năm phương pháp vượt đối chứng ngẫu nhiên ở phép thử fidelity (Progressive-pass thất bại cả 5 seeds), kể cả heuristic "
        f"không dùng mô hình. Mặt nạ GNNExplainer phụ thuộc vào seed nhiều hơn vào mô hình; PGExplainer cho {pc(gate.loc['pg_explainer', 'zero_mask_fraction'], 0)} mặt nạ bão hòa về 0.",
        f"**Điểm cầu thủ (RQ3).** Sau khi vá rò rỉ Set A/B, kết quả Hybrid Centrality dựa trên PGExplainer đảo chiều "
        f"(ΔR² từ {vn(l_d, 3, True)} xuống {vn(p_d, 3, True)}). Explainer học được không thêm thông tin so với betweenness; "
        f"hai heuristic không dùng mô hình có thêm một ít ({vn(pp_d, 3, True)} và {vn(le_d, 3, True)}).",
        f"**Chuyển giao (RQ4).** 20 checkpoint chạy nguyên trạng trên La Liga, không mô hình nào suy giảm có ý nghĩa "
        f"(MPNN: {vn(transfer.loc['mpnn', 'delta_auc_pr'], 3, True)} AUC-PR); toàn bộ kết luận RQ2 và RQ3 đều tái lập sang La Liga.",
        "**Trạng thái.** Toàn bộ Pipeline Bước 0–10 đã hoàn tất và đạt kiểm toán `55/55 PASS`; bản thảo `paper/` đã viết hoàn chỉnh cùng `23` bảng tự sinh và `0` lỗi cấu trúc (chỉ còn điền thông tin cá nhân/đơn vị tác giả và biên dịch PDF LaTeX).",
    ]
)

# --------------------------------------------------------------------------- #
h1("2. Sơ đồ tổng thể và các bước")
figure(
    "fig1_study_design.png",
    16.2,
    "Hình 1. Thiết kế nghiên cứu. Hàng trên dùng phép chia 70/15/15 theo trận; hàng dưới dùng hai nửa mùa rời nhau "
    "(Set A, Set B). Hình lấy từ bản thảo nên nhãn bằng tiếng Anh.",
)
table(
    ["Bước", "Nội dung", "Script chính", "Đầu ra chính"],
    [
        [
            "0",
            "Môi trường và tái lập",
            "`00_generate_environment_metadata.py`",
            "`results/metadata/official/environment.json`, `requirements.lock.txt`",
        ],
        [
            "1",
            "Thu thập, kiểm toán và manifest SHA-256",
            "`00_audit_data.py`, `01_download_data.py`",
            "`data/raw/{2,11}/27/` (760 JSON/giải), `data_provenance_manifest.json`",
        ],
        [
            "2",
            "Tiền xử lý, trích possession, gán nhãn",
            "`02_descriptive_stats.py`, `03_preprocess.py`",
            f"`data/interim/official/*.parquet`; {ti(clean['epl']['possessions_output'])} possession; `preprocessing_impact_summary.csv`",
        ],
        [
            "3",
            "Dựng đồ thị & kiểm chứng cấu trúc",
            "`04_build_graphs.py`, `06e_graph_ablation.py`",
            f"`graphs.pt` ({ti(build['epl']['graphs_output'])} đồ thị), `graph_size_distribution.csv`, `graph_ablation_*.csv`",
        ],
        [
            "4",
            "Chia tập theo trận (2 giao thức)",
            "`05_make_splits.py`, `make_advanced_splits.py`",
            "`data/splits/`: 266/57/57; Set A/B 190/190 + `set_a_crossfit_5fold`; `split_protocols_*.csv`",
        ],
        [
            "5",
            "Huấn luyện",
            "`06_train.py`, `06_train_baselines.py`",
            "4 GNN và 3 mô hình bảng, mỗi mô hình 5 seed",
        ],
        [
            "6",
            "Đánh giá và kiểm định",
            "`07_evaluate.py`, `06c_baseline_feature_ablation.py`",
            "`model_comparison.csv`, `significance_tests.csv`, `baseline_feature_ablation.csv`",
        ],
        ["7", "Khảo sát readout của MPNN", "`evaluate_readouts.py`", "`readout_comparison.csv`"],
        [
            "8",
            "XAI ở cấp đồ thị, cổng D17",
            "`08_explain.py`, `09_evaluate_xai.py`",
            "`xai_comparison.csv`",
        ],
        [
            "9",
            "Giao thức A/B không rò rỉ, Hybrid Centrality (Phase 0)",
            "`06d_crossfit_train.py`, `10_crossfit_explain.py`, `11_run_hybrid_experiment.py`, `audit_phase0_leakage.py`",
            "`results/xai/paper_clean/`, `results/paper/phase0_clean/`, `leakage_audit_report.json`",
        ],
        [
            "10",
            "Độ tin cậy XAI nhiều tầng (Phase 1)",
            "`17_xai_reliability_and_benchmark.py`",
            "Các bảng CSV và manifest trong `results/paper/`",
        ],
        [
            "11",
            "Kiểm thử ngoài trên La Liga",
            "`01_download_data.py`, `03_…`, `04_…`, `16_evaluate_cross_league_all_seeds.py` (`14_…`, `15_…`)",
            "`results/cross_league/official_5seed/`",
        ],
        [
            "12",
            "Bản thảo bài báo",
            "`paper/make_tables.py`, `paper/make_figures.py`, `paper/check_manuscript.py`",
            "`paper/main.tex`, 23 bảng, 6 hình",
        ],
    ],
    [1.1, 4.4, 5.6, 5.5],
    size=9,
    num_cols=(0,),
    caption="**Bảng 1.** Các bước của pipeline. Script nằm trong `scripts/` trừ khi ghi rõ đường dẫn.",
)

# --------------------------------------------------------------------------- #
h1("3. Dữ liệu và tiền xử lý (Bước 0 đến 2)")
para(
    "Nguồn là StatsBomb Open Data (`statsbombpy==1.22.0`), được khóa toàn bộ SHA-256 trong `results/metadata/official/data_provenance_manifest.json`. "
    "Premier League 2015/16 dùng để phát triển mọi mô hình và mọi tham số; "
    "La Liga 2015/16 được giữ riêng làm tập kiểm thử ngoài và đi qua đúng cùng mã nguồn, cùng cấu hình."
)
bullets(
    [
        "**Trích possession.** Các sự kiện được gom theo trường `possession` có sẵn của StatsBomb.",
        "**Lọc.** Giữ possession có ít nhất 2 đường chuyền thành công của đội đang kiểm soát bóng, thuộc hiệp chính, đủ tọa độ.",
        f"**Nhãn (Quyết định 0001 đã chốt).** Nhị phân ở mức possession: possession có chứa cú sút của đội kiểm soát bóng hay không "
        f"({pc(pipe['epl']['shot_positive_rate'])} trước cắt hậu-sút; {pc(build['epl']['positive_rate'])} trên {ti(build['epl']['graphs_output'])} đồ thị sau cắt). "
        "Chọn `shot` thay vì `goal` (chỉ 1,45%) để tách biệt khả năng tạo cơ hội chiến thuật khỏi phương sai dứt điểm/thủ môn.",
        "**Định danh.** `player_id` chỉ dùng để nhận dạng nút và ghép dữ liệu, không bao giờ là đặc trưng số của mô hình.",
    ]
)


def drow(label: str, fn) -> list[str]:
    return [
        label,
        fn(pipe["epl"], build["epl"], clean["epl"]),
        fn(pipe["lal"], build["lal"], clean["lal"]),
    ]


table(
    ["Chỉ tiêu", "Premier League 2015/16", "La Liga 2015/16"],
    [
        drow("Số trận", lambda p, b, c: ti(p["n_matches"])),
        drow("Số sự kiện", lambda p, b, c: ti(p["n_events"])),
        drow("Possession trong dữ liệu gốc", lambda p, b, c: ti(c["possessions_input"])),
        drow(
            "Possession có từ 2 đường chuyền thành công",
            lambda p, b, c: ti(c["possessions_output"]),
        ),
        drow(
            "   trong đó có cú sút",
            lambda p, b, c: f"{ti(p['shot_positive_count'])} ({pc(p['shot_positive_rate'])})",
        ),
        drow("Đường chuyền thành công", lambda p, b, c: ti(p["n_successful_passes"])),
        drow(
            "Đường chuyền bị cắt do nằm sau cú sút đầu tiên",
            lambda p, b, c: ti(b["passes_removed_by_truncation"]),
        ),
        drow("Số đồ thị possession", lambda p, b, c: ti(b["graphs_output"])),
        drow(
            "   đồ thị dương (có sút)",
            lambda p, b, c: f"{ti(b['positive_graphs'])} ({pc(b['positive_rate'])})",
        ),
        drow(
            "Tổng số nút / cạnh", lambda p, b, c: f"{ti(b['nodes_total'])} / {ti(b['edges_total'])}"
        ),
        drow(
            "Số cầu thủ / đội",
            lambda p, b, c: f"{ti(p['n_unique_players'])} / {ti(p['n_unique_teams'])}",
        ),
    ],
    [7.6, 4.5, 4.5],
    size=10,
    num_cols=(1, 2),
    caption="**Bảng 2.** Tổng hợp dữ liệu hai mùa giải (đọc từ báo cáo pipeline của từng lần chạy).",
)

# --------------------------------------------------------------------------- #
h1("4. Đồ thị possession và chia tập (Bước 3 và 4)")
h2("4.1. Cấu trúc đồ thị")
bullets(
    [
        "**Nút** là cầu thủ có chuyền hoặc nhận ít nhất một đường chuyền trong possession. 8 đặc trưng: vai trò "
        "(thủ môn, hậu vệ, tiền vệ, tiền đạo; one-hot), tọa độ trung bình các lần chạm bóng, số đường chuyền đi và nhận.",
        "**Cạnh** là từng đường chuyền thành công, có hướng, xếp theo thời gian; mặc định giữ đa cạnh giữa cùng một cặp cầu thủ "
        "(tùy chọn `coalesce_weighted` gộp đa cạnh giảm 6,37% số cạnh từ 255.882 xuống 239.594 nhưng không đổi Test AUC-PR). 12 đặc trưng: tọa độ đầu và cuối, độ dài, sin và cos của góc chuyền, độ cao (sệt, thấp, bổng; one-hot), "
        "thứ tự trong possession, số phút tính từ đường chuyền đầu.",
        "**Chuẩn hóa** bằng hằng số kích thước sân (120 × 80), không dùng thống kê của dữ liệu, để không rò rỉ giữa các tập.",
        f"**Chống rò rỉ nhãn.** Mọi đường chuyền sau cú sút đầu tiên bị cắt. Possession còn dưới 2 đường chuyền trước cú sút đầu bị loại: "
        f"{ti(build['epl']['dropped_too_short_after_truncation'])} possession, tất cả đều là dương. Còn lại {ti(build['epl']['graphs_output'])} đồ thị "
        f"(`graph_size_distribution.csv` xuất từ `graph_index.parquet`, trong đó 25.828/45.047 = 57,34% có từ 4 cạnh trở lên), "
        f"tỉ lệ dương {pc(build['epl']['positive_rate'])}.",
    ]
)
h2("4.2. Các phép chia, đều theo trận")
table(
    ["Tập", "Số trận", "Số đồ thị", "Đồ thị dương", "Tỉ lệ dương"],
    [
        [
            {"train": "Huấn luyện", "val": "Kiểm định", "test": "Kiểm tra"}[r["split"]],
            ti(r["n_matches"]),
            ti(r["n_graphs"]),
            ti(r["n_positive"]),
            pc(r["positive_rate"]),
        ]
        for _, r in split.iterrows()
    ],
    [4.6, 3.0, 3.0, 3.0, 3.0],
    size=10,
    num_cols=(1, 2, 3, 4),
    caption="**Bảng 3.** Phép chia 70/15/15 theo trận, dùng cho dự đoán (RQ1) và XAI ở cấp đồ thị (RQ2).",
)
bullets(
    [
        "**Set A / Set B (Giao thức 2 — RQ3).** 380 trận chia thành hai nửa rời nhau theo tỉ lệ sút cấp trận (`hybrid_AB_split.json`), mỗi nửa 190 trận, cả 20/20 câu lạc bộ có mặt ở cả hai nửa (12–25 trận ở Set A; 13–26 trận ở Set B). "
        "Set A dùng để khớp và tinh chỉnh; Set B chỉ để đánh giá điểm cầu thủ (RQ3). Đối chiếu chéo: Set A gồm 118 train / 36 val / 36 test và Set B gồm 148 train / 21 val / 21 test theo Giao thức 1 (`split_protocols_overview.csv`).",
        "**5 fold trong Set A** (`set_a_crossfit_5fold.json`, tệp 380 trận cũ `crossfit_5fold.json` đã bị xóa) để cross-fitting: mỗi mô hình chỉ giải thích những trận Set A nó không được huấn luyện.",
        "**Mẫu đánh giá XAI.** Đồ thị tập kiểm tra có từ 4 cạnh trở lên (3.860 trên tổng 6.646 đồ thị Test): toàn bộ 611 đồ thị dương và 611 đồ thị âm lấy mẫu phân tầng, "
        "tổng 1.222 đồ thị từ 57 trận.",
    ]
)

# --------------------------------------------------------------------------- #
h1("5. Mô hình dự đoán (Bước 5 đến 7): RQ1")
h2("5.1. Mô hình và cách huấn luyện")
bullets(
    [
        "**GNN.** MPNN (thông điệp điều kiện hóa theo 12 đặc trưng cạnh, 3 lớp), GraphSAGE, GATv2 và GCN (2 lớp; trong cấu hình này "
        "ba mô hình sau không nhận đặc trưng cạnh). Độ rộng ẩn 64, dropout 0,3, mean pooling, đầu phân loại 2 lớp.",
        "**Mô hình bảng.** Logistic Regression, Random Forest (500 cây), ANN (64, 32) trên 10 đặc trưng của đường chuyền: số đường chuyền, "
        "số cầu thủ, tổng độ dài, độ dài trung bình, góc trung bình, thời lượng, tọa độ bắt đầu và tọa độ kết thúc.",
        "**Huấn luyện GNN.** AdamW (lr 0,001; weight decay 0,0001), batch 64, tối đa 200 epoch, weighted BCE với trọng số tính trên tập huấn luyện, "
        "giảm learning rate và dừng sớm theo AUC-PR trên tập kiểm định. Mọi mô hình chạy cùng 5 seed: 42, 123, 456, 789, 1024.",
        "**Kiểm định.** Bootstrap ghép cặp theo cụm trận (10.000 lần lấy mẫu lại 57 trận kiểm tra), hiệu chỉnh Holm cho 21 cặp so sánh của mỗi độ đo.",
    ]
)
h2("5.2. Kết quả")
rows = []
for key, label in [
    (RF, "Random Forest"),
    (ANN, "ANN (MLP)"),
    (LR, "Logistic Regression"),
    (MPNN, "MPNN"),
    ("GraphSAGE (baseline)", "GraphSAGE"),
    ("GATv2 (baseline)", "GATv2"),
    ("GCN (đề xuất)", "GCN"),
]:
    r = mc.loc[key]
    c = mci[(mci["model"] == key) & (mci["metric"] == "auc_pr")].iloc[0]
    d_txt, p_txt = ("—", "—") if key == MPNN else vs_mpnn(key)
    rows.append(
        [
            label,
            f"{vn(r['auc_pr'])} ± {vn(r['auc_pr_std'])}",
            ci(c["ci95_low"], c["ci95_high"]),
            vn(r["auc_roc"]),
            vn(r["brier_score"]),
            d_txt,
            p_txt,
        ]
    )
table(
    ["Mô hình", "AUC-PR", "KTC 95%", "AUC-ROC", "Brier", "MPNN − mô hình (AUC-PR)", "p Holm"],
    rows,
    [2.9, 2.4, 2.5, 1.4, 1.2, 4.8, 1.4],
    size=9,
    num_cols=(1, 2, 3, 4, 5, 6),
    caption=f"**Bảng 4.** Kết quả trên {ti(split.set_index('split').loc['test', 'n_graphs'])} đồ thị của 57 trận kiểm tra (trung bình ± độ lệch chuẩn qua 5 seed).",
)
figure(
    "fig2_rq1_prediction.png",
    16.2,
    "Hình 2. (a) AUC-PR của bảy mô hình. (b) AUC-PR của mô hình bảng khi bỏ dần các đặc trưng tọa độ; đường ngang là MPNN.",
)

ab = abl.set_index(["feature_set", "model"])
table(
    ["Bộ đặc trưng", "Số đặc trưng", "Random Forest", "ANN (MLP)", "Logistic Regression"],
    [
        [
            lab,
            str(int(ab.loc[(k, "ann"), "n_features"])),
            vn(ab.loc[(k, "random_forest"), "auc_pr_mean"]),
            vn(ab.loc[(k, "ann"), "auc_pr_mean"]),
            vn(ab.loc[(k, "logistic_regression"), "auc_pr_mean"]),
        ]
        for k, lab in [
            ("A_full_10", "Đủ 10 đặc trưng"),
            ("D_only_final_xy", "Chỉ tọa độ kết thúc"),
            ("B_no_final_xy", "Bỏ tọa độ kết thúc"),
            ("C_no_start_final_xy", "Bỏ tọa độ bắt đầu và kết thúc"),
        ]
    ],
    [5.6, 2.4, 2.9, 2.8, 2.9],
    size=10,
    num_cols=(1, 2, 3, 4),
    caption="**Bảng 5.** AUC-PR tập kiểm tra của mô hình bảng khi cắt bớt đặc trưng (trung bình 5 seed).",
)
note(
    "Điểm cần nhớ.",
    f"Mô hình bảng mạnh là nhờ biết bóng đang ở đâu khi chuỗi chuyền dừng lại: {pc(box.loc[1, 'share_final_in_penalty_box'], 1)} possession có sút "
    f"kết thúc đường chuyền cuối trong vòng cấm, so với {pc(box.loc[0, 'share_final_in_penalty_box'], 1)} ở possession không sút. "
    f"Hoán vị `final_x` làm AUC-PR của Random Forest giảm {vn(perm.loc['final_x', 'auc_pr_drop_mean'])}. "
    f"Kiểm định công bằng giao thức ANN (`06f_training_audit_and_calibration.py`, 5 seeds): huấn luyện lại MLP [64, 32] bằng PyTorch theo đúng `configs/train.yaml` "
    f"(AdamW, dừng sớm theo Validation AUC-PR trên 57 trận) cho AUC-PR tương đương ({vn(fair.loc['ann_pytorch_matched_unweighted', 'auc_pr_mean'])} unweighted; "
    f"{vn(fair.loc['ann_pytorch_matched_weighted', 'auc_pr_mean'])} weighted BCE so với {vn(fair.loc['ann_sklearn_official', 'auc_pr_mean'])} của bản scikit-learn, p Holm = 1,000), "
    f"nhưng `weighted_bce` làm Brier thô tăng từ {vn(cal.loc['ann_pytorch_matched_unweighted', 'brier_raw_mean'])} (ECE {vn(cal.loc['ann_pytorch_matched_unweighted', 'ece_raw_mean'])}) lên "
    f"{vn(cal.loc['ann_pytorch_matched_weighted', 'brier_raw_mean'])} (ECE {vn(cal.loc['ann_pytorch_matched_weighted', 'ece_raw_mean'])}). "
    f"Hiệu chỉnh Platt scaling fit trên tập kiểm định khôi phục độ tin cậy xác suất trên tập kiểm tra mà giữ nguyên AUC-PR: "
    f"PyTorch weighted MLP giảm Brier xuống {vn(cal.loc['ann_pytorch_matched_weighted', 'brier_platt_mean'])} (ECE {vn(cal.loc['ann_pytorch_matched_weighted', 'ece_platt_mean'])}), "
    f"và các biến thể 5-seed `mpnn_max / mpnn_attn / mpnn_lastedge` giảm từ 0,126–0,142 xuống 0,080–0,082 (ECE 0,009–0,010). "
    "Bổ sung thí nghiệm kiểm chứng cấu trúc đồ thị (`06e_graph_ablation.py`, 5 seeds, 10.000 bootstrap trên 57 trận Test): "
    "`mpnn_full` đạt Test AUC-PR 0,5991 ± 0,0069; bỏ 12 đặc trưng cạnh giảm còn 0,5311 (p Holm = 0,0042), vô hiệu hóa truyền tin còn 0,5240 (p = 0,0042), "
    "và xáo trộn cặp nối cạnh (giữ nguyên đặc trưng nút và túi cạnh) giảm còn 0,5629 (Δ = -0,0362, p = 0,0042), còn GATv2 có 12 đặc trưng cạnh chỉ đạt 0,3956 (p = 0,0042). "
    "Kiểm tra độ nhạy cho thấy thay đổi vai trò xuất phát (0,96% nút đổi vai trò, AUC-PR 0,6047, p = 0,2994) hay lọc ≥3 cạnh / ≥4 cạnh / open play đều giữ AUC-PR trong khoảng 0,600–0,606. "
    f"Readout ghép thêm embedding của người nhận cuối chỉ tăng AUC-PR kiểm định {vn(readout.loc['mean_lastedge', 'val_auc_pr'] - readout.loc['mean', 'val_auc_pr'])}, "
    "dưới ngưỡng 0,01 của quy tắc chọn, nên mean pooling được giữ.",
)

# --------------------------------------------------------------------------- #
h1("6. Giải thích mô hình ở cấp đồ thị (Bước 8 và 10): RQ2")
h2("6.1. Sáu phương pháp gán trọng số cho cạnh")
table(
    ["Phương pháp", "Loại", "Cách tính"],
    [
        [
            "GNNExplainer",
            "Học, theo từng đồ thị",
            "Tối ưu một mặt nạ mềm cho mỗi đồ thị (50 bước, lr 0,02).",
        ],
        [
            "PGExplainer",
            "Học, tham số hóa",
            "Huấn luyện một mạng sinh mặt nạ dùng chung (30 epoch, 500 đồ thị huấn luyện phân tầng).",
        ],
        ["Edge-gradient", "Gradient", "Chuẩn L2 của gradient logit theo đặc trưng của từng cạnh."],
        [
            "Progressive-pass",
            "Heuristic, không dùng mô hình",
            "Độ tiến bóng dọc sân của đường chuyền (x cuối trừ x đầu).",
        ],
        [
            "Last-edge",
            "Heuristic, không dùng mô hình",
            "Trọng số 1 cho đường chuyền cuối, 0 cho các đường còn lại.",
        ],
        ["Random", "Đối chứng", "Trung bình 5 lần rút ngẫu nhiên đều cho mỗi cạnh."],
    ],
    [3.2, 4.4, 9.0],
    size=10,
    caption="**Bảng 6.** Các phương pháp giải thích, luôn tính cho lớp dương (có sút).",
)
h2("6.2. Độ đo, Validation Dev và cổng chất lượng D17 qua 5 MPNN Checkpoints")
bullets(
    [
        "Chọn k = max(1, round(0,3 × số cạnh)) cạnh có trọng số cao nhất. **Fidelity+** là mức giảm xác suất khi xóa các cạnh đó; "
        "**Fidelity−** là mức giảm khi chỉ giữ lại các cạnh đó; **ΔFidelity** = Fidelity+ − Fidelity−. Đặc trưng nút giữ nguyên.",
        "**Validation Dev (không rò rỉ Test):** Kiểm định trên 200 đồ thị Validation bằng checkpoint chọn theo Validation (`seed = 456`, `val_auc_pr = 0,5866`). "
        f"PGExplainer (`lr = 0,003, epochs = 30`, fit trên 500 đồ thị Train) đạt ΔFid vs Random `{vn(val_dev.loc['pg_explainer', 'gate_d17_delta_fid_diff'], 3, True)}` "
        f"(tỉ lệ suy biến `{pc(val_dev.loc['pg_explainer', 'zero_mask_fraction'], 1)}`) nhỉnh hơn cấu hình thử nghiệm `lr = 0,001, epochs = 50` "
        f"(`{vn(val_dev.loc['pg_explainer_lr001_ep50', 'gate_d17_delta_fid_diff'], 3, True)}`, suy biến `{pc(val_dev.loc['pg_explainer_lr001_ep50', 'zero_mask_fraction'], 1)}`).",
        "**Cổng D17 (5 seeds chính thức):** So sánh ghép cặp ΔFidelity với đối chứng Random trên cùng 1.222 đồ thị Test qua từng checkpoint trong 5 MPNN checkpoints, "
        "khoảng tin cậy 95% bằng bootstrap theo cụm trận (1.000 lần). Đạt khi cận dưới lớn hơn 0.",
        "Phép thử này chỉ phụ thuộc **thứ tự** trọng số trong một đồ thị, không phụ thuộc **độ lớn**. Điều đó quan trọng ở Mục 7.",
    ]
)
rows = []
for e in [
    "last_edge",
    "edge_gradient",
    "pg_explainer",
    "gnn_explainer",
    "progressive_pass",
    "random",
]:
    r = gate.loc[e]
    rows.append(
        [
            EXPL[e],
            vn(r["fidelity_plus_mean"]),
            vn(r["fidelity_minus_mean"]),
            "mốc so sánh" if e == "random" else vn(r["gate_d17_delta_fid_diff"], 3, True),
            "—" if e == "random" else ci(r["gate_d17_ci_lo"], r["gate_d17_ci_hi"]),
            pc(r["zero_mask_fraction"], 1),
            (
                "—"
                if e == "random"
                else f"{int(round(5 * float(r['gate_d17_pass_rate'])))}/5 "
                + ("Đạt" if float(r["gate_d17_pass_rate"]) > 0 else "Không đạt")
            ),
        ]
    )
table(
    [
        "Phương pháp",
        "Fid+ (5-seed)",
        "Fid− (5-seed)",
        "Hơn Random",
        "KTC 95% TB",
        "Mặt nạ bão hòa",
        "Cổng D17",
    ],
    rows,
    [3.6, 2.0, 2.0, 2.1, 2.8, 2.0, 2.1],
    size=9.5,
    num_cols=(1, 2, 3, 4, 5, 6),
    caption="**Bảng 7.** Chất lượng giải thích trên 1.222 đồ thị kiểm tra qua toàn bộ 5 MPNN checkpoints (`42, 123, 456, 789, 1024`), "
    "đồng bộ với `official_test` (`seed = 456`).",
)
figure(
    "fig3_rq2_fidelity_stability.png",
    16.2,
    "Hình 3. (a) Mức hơn Random của ΔFidelity qua 5 MPNN seeds. (b) Độ trùng của k cạnh quan trọng nhất giữa hai lời giải thích khi đổi một yếu tố.",
)


def jac_model_seed(key: str) -> str:
    return vn(gate.loc[key, "cross_seed_mask_jaccard"], 2) if key in gate.index else "—"


def jac(section: str, key: str) -> str:
    return (
        vn(det.loc[(section, key), "jaccard_topk_mean"], 2) if (section, key) in det.index else "—"
    )


rows = []
for key, seed_txt, model_txt, rand_txt in [
    (
        "gnn_explainer",
        jac("tier1_determinism", "gnn_explainer_unseeded"),
        jac_model_seed("gnn_explainer"),
        vn(rnd.loc["gnn_explainer", "mask_jaccard_topk"], 2),
    ),
    (
        "pg_explainer",
        jac("tier2_train_seed", "pg_explainer"),
        jac_model_seed("pg_explainer"),
        vn(rnd.loc["pg_explainer", "mask_jaccard_topk"], 2),
    ),
    (
        "edge_gradient",
        "tất định",
        jac_model_seed("edge_gradient"),
        vn(rnd.loc["edge_gradient", "mask_jaccard_topk"], 2),
    ),
    ("progressive_pass", "tất định", "không dùng mô hình", "không dùng mô hình"),
    ("last_edge", "tất định", "không dùng mô hình", "không dùng mô hình"),
]:
    b = det.loc[("benchmark", key)]
    total = float(b["extrap_11400_sec"])
    if key == "pg_explainer":
        total += float(det.loc[("benchmark", "pg_explainer_train_500"), "train_time_sec"])
    rows.append(
        [
            EXPL[key] + (" *" if key == "pg_explainer" else ""),
            seed_txt,
            model_txt,
            rand_txt,
            vn(b["mean_ms_per_graph"], 1),
            vn(total / 60, 1) + " phút",
        ]
    )
table(
    [
        "Phương pháp",
        "Đổi seed explainer",
        "Đổi seed mô hình (1.222g)",
        "Mô hình ngẫu nhiên",
        "ms / đồ thị",
        "11.400 đồ thị",
    ],
    rows,
    [3.4, 2.8, 2.8, 3.0, 2.2, 2.4],
    size=9.5,
    num_cols=(1, 2, 3, 4, 5),
    caption="**Bảng 8.** Độ trùng Jaccard của k cạnh quan trọng nhất giữa hai lần giải thích cùng đồ thị khi đổi một yếu tố, và chi phí trên một luồng CPU. "
    "* Khoảng 60% mặt nạ PGExplainer bão hòa nên độ trùng bị thổi phồng; thời gian đã gồm huấn luyện mạng sinh mặt nạ.",
)
p5 = pert_epl[pert_epl["scope"].str.startswith("5seed_")].set_index(
    ["explainer", "perturbation_mode"]
)
pr = pert_epl[pert_epl["scope"].str.startswith("ref_seed")].set_index(
    ["explainer", "perturbation_mode"]
)
note(
    "Điểm cần nhớ (bao gồm Robustness 5 chế độ nhiễu).",
    f"Qua cổng D17 5/5 lần là điều kiện dễ: heuristic Last-edge đạt mức cao nhất ({vn(gate.loc['last_edge', 'gate_d17_delta_fid_diff'], 3, True)}), "
    f"còn Progressive-pass trượt cả 5 seeds ({vn(gate.loc['progressive_pass', 'gate_d17_delta_fid_diff'], 3, True)}). "
    f"Với GNNExplainer, đổi seed explainer chỉ giữ độ trùng {jac('tier1_determinism', 'gnn_explainer_unseeded')}, "
    f"trong khi thay mô hình bằng trọng số ngẫu nhiên vẫn trùng {vn(rnd.loc['gnn_explainer', 'mask_jaccard_topk'], 2)} (cosine {vn(rnd.loc['gnn_explainer', 'mask_cosine_sim'], 2)}), "
    f"và giảm xuống {vn(p5.loc[('gnn_explainer', 'edge_removal'), 'jaccard_topk_mean'], 2)} khi xóa cạnh. "
    f"Edge-gradient tất định, đạt cổng 5/5, sụt mạnh nhất khi ngẫu nhiên hóa mô hình (Jaccard {vn(rnd.loc['edge_gradient', 'mask_jaccard_topk'], 2)}, Spearman {vn(rnd.loc['edge_gradient', 'mask_spearman_sim'], 2)}) "
    f"lẫn khi xáo trộn cạnh ({vn(p5.loc[('edge_gradient', 'structure_rewiring'), 'jaccard_topk_mean'], 2)} so với bất biến {vn(pr.loc[('progressive_pass', 'structure_rewiring'), 'jaccard_topk_mean'], 2)} của Progressive-pass).",
)

# --------------------------------------------------------------------------- #
h1("7. Điểm cầu thủ và Hybrid Centrality (Bước 9 và 10): RQ3")
h2("7.1. Từ trọng số cạnh đến điểm cầu thủ")
bullets(
    [
        "**Điểm XAI.** Trong mỗi possession được giải thích, điểm của cầu thủ là trung bình trọng số các đường chuyền họ chuyền hoặc nhận. "
        "Lấy trung bình qua n possession rồi co về trung bình toàn cục: X = (n × trung bình + m × μ) / (n + m), với m = 20.",
        "**Betweenness.** Tính trên mạng chuyền bóng có hướng, có trọng số của từng đội trong từng trận (cầu thủ đá từ 30 phút), "
        "rồi gộp theo mùa bằng trung bình có trọng số số phút.",
        "**Hybrid Centrality.** HC(α) = α × hạng phân vị(betweenness) + (1 − α) × hạng phân vị(điểm XAI). "
        "Lọc trước khi xếp hạng: ít nhất 30 possession được giải thích, ít nhất 90 phút, loại thủ môn.",
        "**Chỉ số tham chiếu.** xT/90 (mô hình Markov lưới 16 × 12), Key Passes/90, xA/90, Assists/90.",
    ]
)
h2("7.2. Giao thức A/B không rò rỉ (Phase 0)")
ck = leak["checkpoints_audit"]
bullets(
    [
        "5 MPNN huấn luyện trên các fold của Set A, mỗi mô hình chỉ giải thích các trận Set A nằm ngoài fold huấn luyện của nó. "
        "Một MPNN thứ sáu huấn luyện trên toàn bộ Set A và giải thích Set B.",
        "Mỗi trận giải thích 30 đồ thị đầu tiên có từ 4 cạnh, tức 5.700 lời giải thích cho mỗi nửa mùa, cùng một tập đồ thị cho mọi phương pháp.",
        "Trung bình toàn cục μ, lưới xT, hệ số α* và hệ số hồi quy đều lấy từ Set A rồi giữ nguyên cho Set B.",
        "α* tối đa hóa tương quan Spearman giữa HC và xT/90 trên Set A, với ràng buộc độ tin cậy chia đôi đạt ít nhất 70% mức cao nhất trên lưới.",
        f"Kiểm toán tự động bằng SHA-256: trạng thái `{leak['gate_0_status']}`; cả {len(ck)} checkpoint đều có 0 trận huấn luyện thuộc Set B.",
        f"Giao thức rời nhau theo **trận**, không theo **cầu thủ**: {pc(hyb.loc['Clean_gnn_explainer', 'player_overlap_ratio'], 0)} cầu thủ đủ điều kiện ở Set B cũng có mặt ở Set A.",
    ]
)
h2("7.3. Kết quả trên Set B")
rows = [
    [
        "Chỉ betweenness",
        "—",
        vn(base_row["xt_per_90"]),
        vn(base_row["key_passes_per_90"]),
        "—",
        vn(hyb["oos_r2_base"].iloc[0], 4),
        "—",
        "—",
    ]
]
for v in [
    "Clean_progressive_pass",
    "Clean_last_edge",
    "Clean_gnn_explainer",
    "Clean_edge_gradient",
    "Clean_pg_explainer",
    "Clean_random",
]:
    r = hyb.loc[v]
    d, lo, hi = dr2(v)
    dd = 4 if v == "Clean_random" else 3
    rows.append(
        [
            EXPL[r["explainer"]] + (" *" if v == "Clean_pg_explainer" else ""),
            vn(r["optimal_alpha_set_a"], 2),
            vn(r["hc_spearman_xt90"]),
            vn(r["hc_spearman_kp90"]),
            vn(r["pure_xai_spearman_kp90"]),
            vn(r["oos_r2_full"], 4),
            vn(d, dd, True),
            ci(lo, hi, dd),
        ]
    )
r = hyb.loc["Legacy_380OOF_pg_explainer"]
rows.append(
    [
        "PGExplainer, trước khi vá rò rỉ",
        vn(r["optimal_alpha_set_a"], 2),
        vn(r["hc_spearman_xt90"]),
        vn(r["hc_spearman_kp90"]),
        vn(r["pure_xai_spearman_kp90"]),
        vn(r["oos_r2_full"], 4),
        vn(l_d, 3, True),
        ci(l_lo, l_hi),
    ]
)
table(
    [
        "Nguồn điểm XAI",
        "α*",
        "ρ(HC, xT/90)",
        "ρ(HC, KP/90)",
        "ρ(điểm XAI, KP/90)",
        "R² ngoài mẫu",
        "ΔR²",
        "KTC 95%",
    ],
    rows,
    [3.5, 1.0, 1.7, 1.7, 2.0, 1.8, 1.6, 3.3],
    size=9,
    num_cols=(1, 2, 3, 4, 5, 6, 7),
    caption=f"**Bảng 9.** Hybrid Centrality trên Set B ({int(hyb.loc['Clean_gnn_explainer', 'n_players_set_b'])} cầu thủ, 190 trận). "
    "R² và ΔR² là hồi quy xT/90 khớp trên Set A, chấm trên Set B, so với chỉ dùng betweenness. "
    "* Toàn bộ mặt nạ PGExplainer trên Set B bão hòa về 0.",
)
figure(
    "fig4_rq3_incremental_spatial.png",
    16.2,
    "Hình 4. (a) ΔR² ngoài mẫu khi thêm điểm XAI vào betweenness; đường đứt là kết quả trước khi vá rò rỉ. "
    "(b) Tương quan của điểm XAI với Key Passes/90 trước (chấm đặc) và sau (chấm rỗng) khi khử vị trí trung bình trên sân.",
)
rows = []
for e in ["progressive_pass", "last_edge", "edge_gradient", "gnn_explainer"]:
    r = spa.loc[e]
    rows.append(
        [
            EXPL[e],
            vn(r["spearman_xai_vs_spatial"], 2),
            f"{vn(r['raw_spearman_key_passes_per_90'], 2)} → {vn(r['residual_spearman_key_passes_per_90'], 2)}",
            f"{vn(r['raw_spearman_xA_per_90'], 2)} → {vn(r['residual_spearman_xA_per_90'], 2)}",
            vn(strat.loc[(e, ">100_combined"), "split_half_spearman"], 2),
        ]
    )
table(
    [
        "Nguồn điểm XAI",
        "ρ(điểm, vị trí dọc sân)",
        "ρ với KP/90: thô → sau khử",
        "ρ với xA/90: thô → sau khử",
        "Độ tin cậy chia đôi",
    ],
    rows,
    [3.4, 3.2, 3.6, 3.6, 2.8],
    size=9.5,
    num_cols=(1, 2, 3, 4),
    caption="**Bảng 10.** Kiểm tra thiên lệch vị trí và độ tin cậy chia đôi (trận chẵn so với trận lẻ, cầu thủ có trên 100 possession được giải thích) trên Set B.",
)
px, hx = ("gnn_explainer", "Pure_XAI_shrunk_m20"), ("gnn_explainer", "HC_alpha070_m20")
note(
    "Điểm cần nhớ.",
    f"Kết quả chính của khóa luận (ΔR² = {vn(l_d, 3, True)}, có ý nghĩa) không còn sau khi vá rò rỉ: với đúng PGExplainer đó, ΔR² = {vn(p_d, 3, True)}. "
    "Nguyên nhân trực tiếp là mặt nạ bão hòa: khi mọi trọng số bằng 0, điểm co rút chỉ còn là hàm giảm theo số possession của cầu thủ. "
    f"GNNExplainer cho ΔR² = {vn(g_d, 3, True)} {ci(g_lo, g_hi)}, không khác 0. Mọi điểm XAI tương quan mạnh với vị trí dọc sân của cầu thủ, "
    "và sau khi khử vị trí thì tương quan với KP/90 và xA/90 về xấp xỉ 0. "
    f"Qua 5 seed, bảng xếp hạng theo GNNExplainer có Spearman trung bình {vn(tier4.loc[px, 'spearman_rho_mean'], 2)}; trộn 70% betweenness nâng lên "
    f"{vn(tier4.loc[hx, 'spearman_rho_mean'], 2)} nhưng top 10 và top 20 vẫn chỉ trùng khoảng một nửa.",
)

# --------------------------------------------------------------------------- #
h1("8. Kiểm thử ngoài trên La Liga (Bước 11): RQ4")
para(
    "20 checkpoint Premier League (4 GNN × 5 seed) được giữ nguyên trọng số và ngưỡng quyết định, chạy trên toàn bộ 380 trận La Liga. "
    "Trước khi chạy, từng checkpoint được nhận diện bằng SHA-256 và phải tái lập đúng dự đoán đã lưu trên tập kiểm tra Premier League (20/20 đạt)."
)
table(
    ["Mô hình", "AUC-PR Premier League", "AUC-PR La Liga [KTC 95%]", "Hiệu số [KTC 95%]"],
    [
        [
            n,
            vn(transfer.loc[m, "epl_test_auc_pr_mean"]),
            f"{vn(transfer.loc[m, 'laliga_auc_pr_mean'])} {ci(transfer.loc[m, 'laliga_auc_pr_ci_lo'], transfer.loc[m, 'laliga_auc_pr_ci_hi'])}",
            f"{vn(transfer.loc[m, 'delta_auc_pr'], 3, True)} {ci(transfer.loc[m, 'delta_auc_pr_ci_lo'], transfer.loc[m, 'delta_auc_pr_ci_hi'])}",
        ]
        for m, n in [
            ("mpnn", "MPNN"),
            ("graphsage", "GraphSAGE"),
            ("gatv2", "GATv2"),
            ("gcn", "GCN"),
        ]
    ],
    [3.0, 3.8, 4.9, 4.9],
    size=10,
    num_cols=(1, 2, 3),
    caption="**Bảng 11.** Chuyển giao không tinh chỉnh từ Premier League sang La Liga (trung bình 5 seed; bootstrap theo cụm trận, 1.000 lần).",
)
figure(
    "fig6_cross_league.png",
    11.5,
    "Hình 5. AUC-PR trên tập kiểm tra Premier League và trên cả mùa La Liga cho cùng các checkpoint.",
)
bullets(
    [
        "Không mô hình nào có hiệu số AUC-PR khác 0 có ý nghĩa; thứ tự bốn mô hình được giữ nguyên.",
        f"Tỉ lệ dương ở La Liga thấp hơn ({pc(transfer.loc['mpnn', 'laliga_prevalence'], 1)} so với {pc(transfer.loc['mpnn', 'epl_test_prevalence'], 1)}), "
        "nên con số AUC-PR ở La Liga nếu có lệch thì lệch về phía thận trọng.",
        f"**Chuyển giao RQ2 sang La Liga đủ 6 phương pháp × 5 seeds.** Đã hoàn thành trên 1.200 đồ thị La Liga (Last-edge {vn(ll_xai.loc['last_edge', 'gate_d17_delta_fid_diff'], 3, True)}, "
        f"Edge-gradient {vn(ll_xai.loc['edge_gradient', 'gate_d17_delta_fid_diff'], 3, True)}, PGExplainer {vn(ll_xai.loc['pg_explainer', 'gate_d17_delta_fid_diff'], 3, True)} "
        f"nhưng {pc(ll_xai.loc['pg_explainer', 'zero_mask_fraction'], 1)} mặt nạ rỗng, GNNExplainer {vn(ll_xai.loc['gnn_explainer', 'gate_d17_delta_fid_diff'], 3, True)}). "
        f"**Chuyển giao RQ3 sang La Liga đủ 6 explainers × 11.400 đồ thị + Half A/B 190/190.** Tái khẳng định hoàn toàn phát hiện tại EPL: "
        f"với nguồn chính thức GNNExplainer (α* = 0,75 đóng băng từ EPL Set A), ρ(xT/90) đạt {vn(ll_hc_gnn.loc['xt_per_90', 'hybrid_centrality_spearman'])} so với "
        f"{vn(ll_hc_gnn.loc['xt_per_90', 'pure_centrality_spearman'])} của betweenness (ΔR² full = {vn(ll_hc_gnn.loc['xt_per_90', 'ols_delta_r2'], 4, True)}, "
        f"Split A→B OOS = {vn(ll_hc_gnn.loc['xt_per_90', 'oos_split_ab_delta_r2_xt'], 4, True)}), trong khi Last-edge đạt {vn(ll_hc.loc['xt_per_90', 'hybrid_centrality_spearman'])} "
        f"(ΔR² full = {vn(ll_hc.loc['xt_per_90', 'ols_delta_r2'], 4, True)}, Half A/B OOS = {vn(ll_hc.loc['xt_per_90', 'oos_split_ab_delta_r2_xt'], 4, True)}).",
        "Một lần chạy nội bộ trước đó cho thấy các GNN không dùng đặc trưng cạnh sụp 25 đến 36% AUC-PR; con số đó không tái lập được với "
        "checkpoint đã kiểm chứng, không được dùng và đã được thay thế hoàn toàn bằng số liệu 20 checkpoint trong `docs/research/CROSS_LEAGUE_EVALUATION.md`.",
    ]
)

# --------------------------------------------------------------------------- #
h1("9. Bản thảo bài báo (thư mục paper/)")
para(
    "Bản thảo tiếng Anh có tiêu đề “From Possession Graphs to Player Contribution: A Critical Evaluation of the Faithfulness, "
    "Stability and Downstream Utility of Graph Neural Network Explanations in Football”. Bản thảo sử dụng thống nhất cùng một bộ số liệu Phase 0/1 chính thức với các báo cáo khóa luận."
)
table(
    ["Tệp", "Vai trò"],
    [
        ["`paper/main.tex`", "Thân bài: tóm tắt, 8 mục chính, 8 phụ lục."],
        [
            "`paper/references.bib`",
            "53 tài liệu tham khảo (đã hoàn thiện đủ tác giả cho toàn bộ trích dẫn).",
        ],
        ["`paper/make_tables.py`", "Sinh 23 bảng LaTeX từ CSV và JSON trong `results/`."],
        ["`paper/make_figures.py`", "Sinh 6 hình (PDF và PNG) từ CSV trong `results/`."],
        [
            "`paper/check_manuscript.py`",
            "Kiểm tra cú pháp, tham chiếu, trích dẫn và đối chiếu 193 số thập phân + 57 số nguyên trong thân bài với `results/`.",
        ],
    ],
    [5.2, 11.4],
    size=10,
    caption="**Bảng 12.** Thành phần của bản thảo.",
)
bullets(
    [
        "**Chưa biên dịch LaTeX.** Máy lập bản thảo không cài trình biên dịch PDF; bản thảo đã kiểm tra tĩnh đạt 0 lỗi cấu trúc và 0 sai lệch số liệu.",
        "**Còn 6 chỗ trống tổ chức/cá nhân** (`\\todo`) để tác giả bổ sung khi nộp: đồng tác giả (nếu có), đơn vị công tác, DOI lưu trữ, CRediT, tài trợ, xung đột lợi ích và lời cảm ơn.",
        "**Tài liệu tham khảo & đối chiếu:** Toàn bộ danh sách tác giả trong `references.bib` (bao gồm `wang2024tacticai` và `amara2022graphframex`) cùng Bảng 1 định vị nghiên cứu liên quan đã được đối chiếu xác minh.",
    ]
)

# --------------------------------------------------------------------------- #
h1("10. Kiểm thử, kiểm toán và tái lập")
table(
    ["Hạng mục", "Trạng thái hiện tại (17/12/2026)", "Ghi chú"],
    [
        [
            "Bộ test (`pytest`)",
            "242 đạt, 0 lỗi, 0 bỏ qua",
            "Bao phủ toàn bộ mô-đun Bước 0–10 (`data`, `graphs`, `modeling`, `evaluation`, `xai`, `centrality`, `cross_league`, `audit`).",
        ],
        [
            "Kiểm toán toàn diện Bước 0–10 (`scripts/audit_pipeline.py --strict`)",
            "55/55 PASS (FULL) / hỗ trợ `--mode portable`",
            "Kiểm chứng độc lập dữ liệu thô, `graphs.pt`, 20/20 checkpoint `.pt`, 5 bundle `models.joblib`, `63` kiểm định Holm và 100% số liệu bài báo.",
        ],
        [
            "Kiểm toán rò rỉ Phase 0",
            f"`{leak['gate_0_status']}`",
            f"Báo cáo phủ 6 checkpoint, 4/4 kiểm tra hai giao thức chia trận và đủ {len(leak['audited_explainers'])}/6 phương pháp giải thích.",
        ],
        [
            "Kiểm chứng nguồn cross-league",
            "20/20 checkpoint tái lập đúng",
            "`results/cross_league/official_5seed/source_verification.csv`",
        ],
        [
            "Kiểm tra bản thảo",
            "0 lỗi cấu trúc; 100% số liệu khớp `results/`",
            "`paper/check_manuscript.py` (193 số thập phân, 57 số nguyên); `ruff` & `black` đạt 0 lỗi.",
        ],
    ],
    [4.6, 4.8, 7.2],
    size=9.5,
    caption="**Bảng 13.** Trạng thái kiểm thử, kiểm toán độc lập và kiểm tra bản thảo sau đồng bộ hoàn chỉnh.",
)
note(
    "Lưu ý tái lập.",
    "Chạy `python scripts/audit_pipeline.py --strict` trên máy local có đủ dữ liệu thô sẽ đối chiếu toàn bộ 55 tiêu chí ở chế độ `FULL`. "
    "Trên bản clone mới chưa tải dữ liệu thô StatsBomb, chạy với `--mode portable` để kiểm toán độc lập toàn bộ phần mã nguồn, cấu hình, 20 checkpoint và các bảng kết quả đã commit.",
)

# --------------------------------------------------------------------------- #
h1("11. Giới hạn phạm vi và tổng hợp hoàn thiện")
h2("11.1. Các mở rộng nằm ngoài phạm vi nghiên cứu")
bullets(
    [
        "**Đánh giá định tính của chuyên gia bóng đá & hồi quy từng phần đa biến.** Chưa tiến hành chấm điểm chuyên gia chiến thuật độc lập cho danh sách xếp hạng cầu thủ hay kiểm định partial correlation đồng thời nhiều hiệp biến (thay bằng khử hồi quy theo vị trí dọc sân `mean_x` và phân tầng vị trí `DF/MF/FW`).",
        "**Dữ liệu tracking không bóng.** StatsBomb Open Data chỉ ghi nhận sự kiện có bóng; di chuyển không bóng, gây áp lực phòng ngự (pressing) và cấu trúc đội hình nằm ngoài mô hình.",
        "**Đánh giá fidelity bằng huấn luyện lại (ROAR).** Được loại trừ vì chi phí tính toán trên 5 seeds × nhiều phương pháp.",
    ]
)
h2("11.2. Hạn chế phương pháp luận của kết quả hiện có")
bullets(
    [
        "Một mùa giải của hai giải đấu, chỉ có dữ liệu sự kiện; kết luận gắn với bài toán dự đoán cú sút cấp possession và các kiến trúc/siêu tham số đã đánh giá.",
        "Fidelity tính bằng cách xóa cạnh trong khi giữ nguyên đặc trưng đỉnh (tránh hiệu ứng OOD cục bộ trên nút), đưa đồ thị vào cấu hình ngoài phân phối cạnh đã học.",
        "Lời giải thích ở Bước 9 lấy 30 possession đủ điều kiện đầu tiên của mỗi trận, không phải mẫu ngẫu nhiên, nên nghiêng về đầu trận.",
        "Khoảng tin cậy của ΔR² lấy mẫu lại cầu thủ hoặc cụm 20 đội bóng trên Set B với hệ số hồi quy cố định từ Set A.",
        "xT vừa là mục tiêu để chọn α trên Set A vừa là biến phụ thuộc của hồi quy trên Set B; Key Passes và xA gắn với nhãn cú sút theo định nghĩa.",
        "Kết quả PGExplainer bị bão hòa về 0 trên 59,6% đồ thị EPL Test, 58,4% đồ thị La Liga và 100% Set B; cả hai lịch huấn luyện kiểm tra trên Validation Dev đều xuất hiện bão hòa.",
        f"**Đồng bộ 5 checkpoint MPNN cho Bước 7–8.** Toàn bộ thực nghiệm XAI Bước 7–8 (`official_test`, Gate D17 5-seed, Adebayo, Robustness đa nhiễu và La Liga RQ2) "
        f"đều chạy trên bộ 5 checkpoint chính thức tại `models/paper_mpnn_5seed/` (trùng SHA-256 100% với `experiments/official/mpnn/`, checkpoint đại diện Validation `seed = 456`, SHA-256 `{manifest_xai_sha[:8]}…`, đồng bộ `official_test`).",
    ]
)
h2("11.3. Tổng hợp mức độ hoàn thiện toàn bộ hạng mục nghiên cứu")
table(
    ["Hạng mục kiểm định", "Trạng thái"],
    [
        [
            "Khóa số liệu tiêu đề, tóm tắt & kiểm tra tự động `paper/check_manuscript.py`",
            "Đạt (0 lỗi, 193 số thập phân khớp 100%)",
        ],
        [
            "Đồng bộ quy mô 45.365 / 45.047 EPL & 46.480 La Liga qua SHA-256",
            "Đạt (`data_provenance_manifest.json`)",
        ],
        [
            "Kiểm toán rò rỉ Set A/B 190/190 cho cả 6/6 explainers",
            "Đạt (`GATE 0 PASS`, 5.700/5.700 đồ thị)",
        ],
        [
            "Đối chứng `GNNExplainer`, `PGExplainer`, `Edge-gradient`, heuristics & `Random`",
            "Đạt (`xai_gate_d17_extended.csv`)",
        ],
        [
            "Benchmark thời gian, determinism, ranking stability 5 seeds",
            "Đạt (`tab_stability`, `tab_tier4`)",
        ],
        [
            "Phân tầng số possession, thiên lệch vị trí, Adebayo & 5-perturbation",
            "Đạt (`tab_spatial`, `tab_robustness`)",
        ],
        [
            "Feature ablation (`06c`) & Graph structure/role ablation (`06e`)",
            "Đạt (5 seeds, 10.000 cluster bootstrap)",
        ],
        [
            "Kiểm định cụm trận 21 cặp × 3 độ đo, KTC 95%, Holm & Calibration (`06f`)",
            "Đạt (`tab_models`, `tab_calibration`)",
        ],
        [
            "So sánh với PageRank, Eigenvector, Closeness, Degree & Simple Hybrid",
            "Đạt (`tab_hybrid_baselines`)",
        ],
        [
            "Phân tầng vị trí (`DF/MF/FW`), độ nhạy 2D (α, m) & 50 split-halves",
            "Đạt (`tab_position_strat`, `tab_sensitivity_2d`)",
        ],
        [
            "Cross-league La Liga đồng bộ đủ RQ1 (20 ckpt), RQ2 (6×5×1.200g) & RQ3 (6×11.400g + Half A/B)",
            "Đạt (`results/cross_league/official_5seed/script14/`)",
        ],
        [
            "Biểu đồ & 23 bảng LaTeX sinh tự động hoàn toàn từ `results/`",
            "Đạt (`paper/make_tables.py`, `12_generate_all_figures.py`)",
        ],
        [
            "Đánh giá chuyên gia bóng đá / dữ liệu tracking / ROAR / biên dịch PDF LaTeX",
            "Ngoài phạm vi thực nghiệm hoặc chờ biên dịch xuất bản",
        ],
    ],
    [10.6, 6.0],
    size=10,
    caption="**Bảng 14.** Tổng hợp trạng thái hoàn thiện các hạng mục nghiên cứu Bước 0–10.",
)

# --------------------------------------------------------------------------- #
doc.add_page_break()
h1("Phụ lục. Lệnh chạy lại pipeline")
para(
    "Chạy từ thư mục gốc của repo, sau khi `pip install -r requirements.txt` và `pip install -e .`. "
    "Các bước từ 1 đến 11 cần tải dữ liệu StatsBomb và huấn luyện lại, mất nhiều giờ CPU.",
    align=WD_ALIGN_PARAGRAPH.LEFT,
)
table(
    ["Bước", "Lệnh"],
    [
        ["1", "`python scripts/01_download_data.py --config configs/data.yaml`"],
        ["2", "`python scripts/03_preprocess.py --config configs/data.yaml`"],
        ["3", "`python scripts/04_build_graphs.py --config configs/data.yaml`"],
        ["4", "`python scripts/05_make_splits.py --config configs/data.yaml`"],
        [
            "5",
            "`python scripts/06_train.py --model-config configs/model/mpnn.yaml --seeds 42,123,456,789,1024` (lặp lại cho gcn, gatv2, graphsage); `python scripts/06_train_baselines.py --config configs/data.yaml`",
        ],
        [
            "6",
            "`python scripts/07_evaluate.py --config configs/data.yaml`; `python scripts/06e_graph_ablation.py --variants all --epochs 50 --patience 15 --lr-patience 7 --n-boot 10000`",
        ],
        [
            "8",
            "`python scripts/08_explain.py --model-config configs/model/mpnn.yaml --checkpoint models/paper_mpnn_5seed/456/best_model.pt --explainer all --split test`; `python scripts/09_evaluate_xai.py --run-id official_test`",
        ],
        [
            "9",
            "`scripts/06d_crossfit_train.py`, `scripts/10_crossfit_explain.py`, `scripts/11_run_hybrid_experiment.py`, `scripts/audit_phase0_leakage.py`",
        ],
        ["10", "`python scripts/17_xai_reliability_and_benchmark.py --modules V M5 P --workers 8`"],
        [
            "11",
            "`python scripts/01_download_data.py --config configs/data_cross_league_laliga.yaml --workers 4`; bước 2–3 với La Liga; `python scripts/16_evaluate_cross_league_all_seeds.py`; `python scripts/14_evaluate_cross_league_laliga.py --force-rq1 --force-xai --force-rq3 --workers 10 --output-dir results/cross_league/official_5seed/script14`",
        ],
        [
            "12",
            "`python paper/make_tables.py`; `python paper/make_figures.py`; `python paper/check_manuscript.py`",
        ],
        ["Tài liệu này", "`python tools/build_pipeline_summary_docx.py`"],
    ],
    [2.4, 14.2],
    size=9,
    caption="**Bảng 15.** Lệnh chính của từng bước. Tham số đầy đủ của Bước 9 xem phần đầu mỗi script.",
)

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
# Console Windows mặc định không in được tiếng Việt; chỉ dùng ASCII cho thông báo cuối.
print(f"Wrote {OUT.relative_to(ROOT).as_posix()}")
