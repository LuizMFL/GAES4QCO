from __future__ import annotations

import ast
import re
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import generate_paper_figures as gpf

EXPECTED_FIGURES: tuple[str, ...] = (
    "fig1_architecture_pipeline.pdf",
    "fig2_ablation_stages1to6.pdf",
    "fig3_convergence_bloat_multiscale.pdf",
    "fig4_topology_tvd_comparison.pdf",
    "fig5_failure_modes_diagnostics.pdf",
)

LEGACY_FORBIDDEN_LABELS: tuple[str, ...] = (
    "MP-AdaptGA",
    "MP-StaticGA",
    "SP-CoupledGA",
)


@dataclass(frozen=True)
class WordBBox:
    text: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min


def _pdf_page_size(pdf_path: Path) -> tuple[float, float]:
    info = subprocess.check_output(
        ["pdfinfo", str(pdf_path)],
        text=True,
        timeout=15,
    )
    match = re.search(r"Page size:\s+([0-9.]+)\s+x\s+([0-9.]+)\s+pts", info)
    assert match is not None, f"Could not parse Page size from pdfinfo:\n{info}"
    return (float(match.group(1)), float(match.group(2)))


def _extract_bbox_words(pdf_path: Path) -> tuple[tuple[float, float], list[WordBBox]]:
    xml_out = subprocess.check_output(
        ["pdftotext", "-bbox", str(pdf_path), "-"],
        text=True,
        timeout=15,
    )
    root = ET.fromstring(xml_out)
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    page_el = root.find(".//x:page", ns)
    assert page_el is not None, f"Missing <page> in pdftotext -bbox for {pdf_path.name}"
    page_dims = (float(page_el.attrib["width"]), float(page_el.attrib["height"]))

    words: list[WordBBox] = []
    for word_el in root.findall(".//x:word", ns):
        txt = (word_el.text or "").strip()
        if not txt:
            continue
        words.append(
            WordBBox(
                text=txt,
                x_min=float(word_el.attrib["xMin"]),
                y_min=float(word_el.attrib["yMin"]),
                x_max=float(word_el.attrib["xMax"]),
                y_max=float(word_el.attrib["yMax"]),
            )
        )
    return page_dims, words


def _extract_plain_text(pdf_path: Path) -> str:
    return subprocess.check_output(
        ["pdftotext", str(pdf_path), "-"],
        text=True,
        timeout=15,
    )


def test_all_five_vector_pdfs_have_native_sn_jnl_372pt_width_and_page_fit() -> None:
    for fname in EXPECTED_FIGURES:
        pdf_path = gpf.PAPER_OUT_DIR / fname
        assert pdf_path.is_file(), f"Missing generated vector PDF: {pdf_path}"
        width_pt, height_pt = _pdf_page_size(pdf_path)
        assert abs(width_pt - 372.0) <= 1.0, (
            f"{fname} width {width_pt:.3f} pt deviates from native sn-jnl "
            "372.0 pt (+/- 1.0 pt)"
        )
        # sn-jnl \textheight is 552.69 pt; keeping figure height <= 435 pt reserves >= 117 pt for captions
        assert 175.0 <= height_pt <= 435.0, (
            f"{fname} height {height_pt:.3f} pt outside safe sn-jnl float window [175, 435] pt"
        )


def test_pdffonts_zero_type3_and_all_embedded() -> None:
    for fname in EXPECTED_FIGURES:
        pdf_path = gpf.PAPER_OUT_DIR / fname
        out = subprocess.check_output(
            ["pdffonts", str(pdf_path)],
            text=True,
            timeout=15,
        )
        font_rows = [line for line in out.splitlines()[2:] if line.strip()]
        assert font_rows, f"No fonts embedded/reported in {fname}:\n{out}"
        for row in font_rows:
            assert "Type 3" not in row, f"Type 3 bitmap font detected in {fname}: {row}"
            tokens = row.split()
            assert "yes" in tokens, f"Unembedded font row in {fname}: {row}"


def test_pdftotext_bbox_font_height_unclipped_bounds_and_zero_ascii_arrows() -> None:
    for fname in EXPECTED_FIGURES:
        pdf_path = gpf.PAPER_OUT_DIR / fname
        (page_w, page_h), words = _extract_bbox_words(pdf_path)
        plain_text = _extract_plain_text(pdf_path)

        assert "->" not in plain_text, (
            f"Forbidden ASCII arrow '->' found in {fname}; use Unicode '→'"
        )
        assert words, f"No text tokens extracted from {fname}"

        for wb in words:
            assert "->" not in wb.text, f"ASCII '->' token {wb.text!r} in {fname}"
            # Verify text is never clipped outside PDF page boundaries
            assert wb.x_min >= -0.5 and wb.y_min >= -0.5, (
                f"Text token {wb.text!r} clipped at min edge in {fname}: {wb}"
            )
            assert wb.x_max <= page_w + 0.5 and wb.y_max <= page_h + 0.5, (
                f"Text token {wb.text!r} clipped at max edge in {fname}: "
                f"{wb} vs page=({page_w}, {page_h})"
            )

            alpha_count = sum(1 for ch in wb.text if ch.isalpha())
            if alpha_count >= 2:
                assert wb.height >= 7.2, (
                    f"Sub-legible multi-alpha token {wb.text!r} in {fname}: "
                    f"bbox height={wb.height:.3f} pt < 7.2 pt"
                )
                # For 90-degree vertical axis labels, width is the font height
                if wb.height > 2.4 * wb.width and alpha_count >= 4:
                    assert wb.width >= 7.2, (
                        f"Sub-legible rotated vertical token {wb.text!r} in {fname}: "
                        f"bbox width={wb.width:.3f} pt < 7.2 pt"
                    )


def test_fig1_architecture_alignment_and_zero_forbidden_artifacts() -> None:
    txt = _extract_plain_text(gpf.PAPER_OUT_DIR / "fig1_architecture_pipeline.pdf")
    required_tokens = (
        "ExperimentConfig",
        "AppContainer",
        "IOptimizer",
        "CountingFitnessEvaluator",
        "IQuantumCircuitAdapter",
        "monotone",
        "f_mono",
        "F_noisy",
        "TOST",
    )
    for tok in required_tokens:
        assert tok in txt, f"Fig. 1 missing required Sec. 3.2 token {tok!r}"

    forbidden_tokens = (
        "Composite Penalty",
        "runs/*",
        "stage7",
        "GAES4QCO Modular Architecture",
    )
    for bad in forbidden_tokens:
        assert bad not in txt, f"Fig. 1 contains forbidden token {bad!r}"
    for legacy in LEGACY_FORBIDDEN_LABELS:
        assert legacy not in txt, f"Fig. 1 contains legacy method label {legacy!r}"


def test_fig2_through_fig5_panel_labels_and_canonical_nomenclature() -> None:
    txt2 = _extract_plain_text(gpf.PAPER_OUT_DIR / "fig2_ablation_stages1to6.pdf")
    for tok in ("(a)", "(b)", "2 targets → 3 targets", "S1 → S6"):
        assert tok in txt2, f"Fig. 2 missing required token {tok!r}"

    panel_labels_12 = tuple(f"({ch})" for ch in "abcdefghijkl")
    canonical_5 = ("Adapt-GA", "Static-GA", "Coupl-GA", "(1+1)-ES", "Rand-Search")

    txt3 = _extract_plain_text(
        gpf.PAPER_OUT_DIR / "fig3_convergence_bloat_multiscale.pdf"
    )
    for lbl in panel_labels_12:
        assert lbl in txt3, f"Fig. 3 missing subpanel label {lbl!r}"
    for m_lbl in canonical_5:
        assert m_lbl in txt3, f"Fig. 3 missing canonical legend label {m_lbl!r}"
    for tok in ("d_max = 10n", "F = 0.50", "Phase 0→1"):
        assert tok in txt3, f"Fig. 3 missing required annotation/legend {tok!r}"
    for legacy in LEGACY_FORBIDDEN_LABELS:
        assert legacy not in txt3, f"Fig. 3 contains legacy label {legacy!r}"

    txt4 = _extract_plain_text(
        gpf.PAPER_OUT_DIR / "fig4_topology_tvd_comparison.pdf"
    )
    for lbl in panel_labels_12:
        assert lbl in txt4, f"Fig. 4 missing subpanel label {lbl!r}"
    for m_lbl in (*canonical_5, "Qiskit-L3"):
        assert m_lbl in txt4, f"Fig. 4 missing canonical legend label {m_lbl!r}"
    for short_tick in ("Adapt", "Static", "Coupl", "1+1-ES", "Rand"):
        assert short_tick in txt4, f"Fig. 4 missing canonical short x-tick {short_tick!r}"
    for bad_tick in ("MP-A", "MP-S", "SP-C", *LEGACY_FORBIDDEN_LABELS):
        assert bad_tick not in txt4, f"Fig. 4 contains deprecated label {bad_tick!r}"

    txt5 = _extract_plain_text(
        gpf.PAPER_OUT_DIR / "fig5_failure_modes_diagnostics.pdf"
    )
    for tok in ("(a1)", "(a2)", "(b)", "(c)", "Qiskit-L3", "Plesch LB (6, 13, 29)"):
        assert tok in txt5, f"Fig. 5 missing required label/reference {tok!r}"
    for m_lbl in canonical_5:
        assert m_lbl in txt5, f"Fig. 5 missing canonical legend label {m_lbl!r}"
    assert "○: Solved" not in txt5, "Fig. 5 still contains '[○] ○: Solved' legend collision"
    for legacy in LEGACY_FORBIDDEN_LABELS:
        assert legacy not in txt5, f"Fig. 5 contains legacy label {legacy!r}"


def test_generate_paper_figures_ast_fontsize_floor_and_native_width_constant() -> None:
    assert abs(float(getattr(gpf, "SN_TEXTWIDTH_PT", 0.0)) - 372.0) < 1e-9
    assert abs(float(gpf.FIG_WIDTH_IN) - (372.0 / 72.0)) < 1e-9

    src_path = Path(gpf.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "fontsize":
            assert isinstance(node.value, ast.Constant) and isinstance(
                node.value.value, (int, float)
            ), f"Non-literal fontsize argument at line {node.lineno}"
            val = float(node.value.value)
            assert val >= 7.6, (
                f"Sub-floor fontsize={val} at line {node.lineno} in {src_path.name}"
            )
