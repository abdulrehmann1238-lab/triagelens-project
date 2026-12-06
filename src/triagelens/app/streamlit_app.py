"""TriageLens Streamlit Web Dashboard (4 pages: Analyze, Batch, Model Performance, About).

Safety Guarantee (FR-S4, FR-S5):
    Uploaded files are written only to isolated temporary ``.bin`` files with random
    names via ``managed_temp_sample`` and deleted immediately after analysis. Files are
    never executed or loaded as code. All charts and reports run fully offline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from triagelens import __version__
from triagelens.config import AppConfig, load_config
from triagelens.models.predict import ModelPredictor
from triagelens.report.builder import render_html_report, render_json_report
from triagelens.rules.yara_engine import YaraEngine
from triagelens.safety import SAFETY_DISCLAIMER, managed_temp_sample, sanitize_filename
from triagelens.triage.scorer import TriageResult, analyze_pe_file

VERDICT_COLORS: dict[str, tuple[str, str]] = {
    "Malicious": ("#dc2626", "rgba(220, 38, 38, 0.12)"),
    "Suspicious": ("#d97706", "rgba(217, 119, 6, 0.14)"),
    "Likely Benign": ("#16a34a", "rgba(22, 163, 74, 0.12)"),
    "Inconclusive": ("#64748b", "rgba(100, 116, 139, 0.14)"),
}

VERDICT_RISK_RANK: dict[str, int] = {
    "Malicious": 3,
    "Suspicious": 2,
    "Inconclusive": 1,
    "Likely Benign": 0,
}


@st.cache_resource
def _get_config() -> AppConfig:
    return load_config()


@st.cache_resource
def _get_predictor(model_path_str: str, schema_path_str: str) -> ModelPredictor | None:
    model_path = Path(model_path_str)
    schema_path = Path(schema_path_str)
    if not model_path.exists() or not schema_path.exists():
        return None
    return ModelPredictor(model_path=model_path, schema_path=schema_path)


@st.cache_resource
def _get_yara_engine(rules_dir_str: str) -> YaraEngine:
    return YaraEngine(Path(rules_dir_str))


def _render_verdict_card(result: TriageResult) -> None:
    accent, bg = VERDICT_COLORS.get(result.verdict, ("#64748b", "rgba(100,116,139,0.12)"))
    st.markdown(
        f"""
        <div style="
            border-left: 6px solid {accent};
            background: {bg};
            padding: 16px 20px;
            border-radius: 10px;
            margin-bottom: 14px;
        ">
            <div style="font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; opacity: 0.8;">
                Final Static Triage Verdict
            </div>
            <div style="font-size: 1.9rem; font-weight: 800; color: {accent}; margin: 2px 0 6px 0;">
                {result.verdict}
            </div>
            <div style="font-size: 0.95rem;">
                {result.verdict_rationale}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _build_probability_gauge(prob: float | None, thresholds: dict[str, float]) -> go.Figure:
    val = (prob * 100.0) if prob is not None else 0.0
    t_mid = thresholds.get("t_mid", 0.40) * 100.0
    t_high = thresholds.get("t_high", 0.70) * 100.0
    bar_color = "#dc2626" if val >= t_high else ("#d97706" if val >= t_mid else "#16a34a")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=val,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Calibrated ML Malice Probability", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, t_mid], "color": "rgba(22, 163, 74, 0.22)"},
                    {"range": [t_mid, t_high], "color": "rgba(217, 119, 6, 0.25)"},
                    {"range": [t_high, 100], "color": "rgba(220, 38, 38, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": "#0f172a", "width": 3},
                    "thickness": 0.75,
                    "value": t_high,
                },
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=42, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def _build_shap_bar_chart(result: TriageResult) -> go.Figure:
    feats = list(reversed(result.top_features))
    names = [f.feature for f in feats]
    vals = [f.shap_value for f in feats]
    colors = ["#dc2626" if v >= 0 else "#16a34a" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.4f}" for v in vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Top Feature Contributions (SHAP — Model Reasoning)",
        xaxis_title="SHAP Value (+ toward malicious, - toward benign)",
        yaxis_title="",
        height=340,
        margin=dict(l=10, r=40, t=42, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="gray")
    return fig


def _build_section_entropy_chart(sections: list[dict[str, Any]]) -> go.Figure:
    names = [s["name"] for s in sections]
    entropies = [float(s["entropy"]) for s in sections]
    colors = ["#dc2626" if e >= 7.0 else ("#d97706" if e >= 6.6 else "#2563eb") for e in entropies]

    fig = go.Figure(
        go.Bar(
            x=names,
            y=entropies,
            marker_color=colors,
            text=[f"{e:.2f}" for e in entropies],
            textposition="outside",
        )
    )
    fig.add_hline(y=7.0, line_dash="dot", line_color="#dc2626", annotation_text="High Entropy (7.0)")
    fig.update_layout(
        title="PE Section Shannon Entropy (0–8 bits/byte)",
        yaxis=dict(range=[0, 8.5], title="Entropy"),
        xaxis_title="Section",
        height=290,
        margin=dict(l=10, r=10, t=42, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _render_result_details(result: TriageResult) -> None:
    _render_verdict_card(result)

    c1, c2, c3, c4 = st.columns(4)
    prob_disp = f"{result.ml_probability:.2%}" if result.ml_probability is not None else "N/A"
    c1.metric("Calibrated ML Probability", prob_disp)
    c2.metric("Confidence", f"{result.confidence:.1%}")
    c3.metric("Packer Suspicion Score", f"{result.packer_score:.2f} / 1.00")
    c4.metric("YARA Matches", str(len(result.yara_matches)))

    g_col, exp_col = st.columns([1, 1.5])
    with g_col:
        st.plotly_chart(
            _build_probability_gauge(result.ml_probability, result.thresholds_used),
            use_container_width=True,
        )
        st.caption(
            f"Thresholds ({result.operating_mode}): review >= {result.thresholds_used.get('t_mid', 0.4):.0%}, "
            f"high-risk >= {result.thresholds_used.get('t_high', 0.7):.0%} | "
            f"Time: {result.timings.get('total_ms', 0):.0f} ms"
        )
    with exp_col:
        if result.top_features:
            st.plotly_chart(_build_shap_bar_chart(result), use_container_width=True)
        else:
            st.info("No feature attributions available for this input.")

    # Plain-English Explanations
    if result.top_features:
        st.subheader("Plain-English Model Explanations")
        st.info(result.explanation_note)
        exp_df = pd.DataFrame(
            [
                {
                    "Feature": f.feature,
                    "Value": f"{f.value:.4g}",
                    "SHAP": f"{f.shap_value:+.4f}",
                    "Direction": "Toward Malicious" if f.direction == "toward_malicious" else "Toward Benign",
                    "Explanation": f.plain_english,
                }
                for f in result.top_features
            ]
        )
        st.dataframe(exp_df, use_container_width=True, hide_index=True)

    # PE Sections & Packer / YARA
    tab_sec, tab_imp, tab_yara, tab_meta = st.tabs(
        ["PE Sections & Entropy", "Imports, Strings & Resources", "YARA & Packer Heuristics", "File Metadata & Warnings"]
    )

    with tab_sec:
        sections = result.facts.get("sections", [])
        if sections:
            st.plotly_chart(_build_section_entropy_chart(sections), use_container_width=True)
            sec_df = pd.DataFrame(
                [
                    {
                        "Name": s["name"],
                        "Virtual Addr": s["virtual_address"],
                        "Virtual Size": s["virtual_size"],
                        "Raw Size": s["raw_size"],
                        "Permissions": s["permissions"],
                        "Entropy": s["entropy"],
                    }
                    for s in sections
                ]
            )
            st.dataframe(
                sec_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Entropy": st.column_config.ProgressColumn(
                        "Entropy (0–8)", min_value=0.0, max_value=8.0, format="%.2f"
                    )
                },
            )
        else:
            st.caption("No PE sections were parsed.")

    with tab_imp:
        imp = result.facts.get("imports_summary", {})
        strs = result.facts.get("strings_summary", {})
        res_sum = result.facts.get("resources_summary", {})
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Imports Summary (Live Inspection)")
            st.write(
                f"- **Imported DLLs:** {imp.get('dll_count', 0)}\n"
                f"- **Imported Functions:** {imp.get('function_count', 0)}\n"
                f"- **Exports:** {imp.get('export_count', 0)}"
            )
            api_ind = imp.get("api_indicators", {})
            if api_ind:
                st.markdown("**Curated API Capability Indicators** *(indicators only, not proof)*:")
                for grp, funcs in api_ind.items():
                    st.write(f"- **{grp.capitalize()}**: `{', '.join(funcs)}`")
            else:
                st.caption("No curated high-interest API indicators matched in static imports.")
        with col_b:
            st.markdown("#### Printable Strings & Resources")
            st.write(
                f"- **ASCII Strings:** {strs.get('ascii_count', 0)}\n"
                f"- **URL-like Strings:** {strs.get('url_count', 0)}\n"
                f"- **IP-like Strings:** {strs.get('ip_count', 0)}\n"
                f"- **Registry Path Strings:** {strs.get('registry_count', 0)}\n"
                f"- **Resources:** {res_sum.get('count', 0)} (mean entropy: {res_sum.get('mean_entropy', 0.0):.2f}, "
                f"embedded PE: {'Yes' if res_sum.get('has_embedded_pe') else 'No'})"
            )

    with tab_yara:
        col_y, col_p = st.columns(2)
        with col_y:
            st.markdown("#### YARA Rule Engine")
            st.write(f"**Status:** {result.yara_status}")
            if result.yara_matches:
                y_df = pd.DataFrame(
                    [
                        {"Rule": m.rule, "Severity": m.severity.upper(), "Description": m.description}
                        for m in result.yara_matches
                    ]
                )
                st.dataframe(y_df, use_container_width=True, hide_index=True)
            else:
                st.caption("No YARA rules matched.")
        with col_p:
            st.markdown("#### Packer Suspicion Breakdown")
            st.progress(min(1.0, max(0.0, result.packer_score)), text=f"Score: {result.packer_score:.2f} / 1.00")
            for reason in result.packer_reasons:
                st.write(f"- {reason}")

    with tab_meta:
        st.write(
            f"- **Filename (sanitized):** `{result.facts.get('filename', 'N/A')}`\n"
            f"- **SHA-256:** `{result.facts.get('sha256', 'N/A')}`\n"
            f"- **MD5:** `{result.facts.get('md5', 'N/A')}`\n"
            f"- **Size:** {result.facts.get('file_size_bytes', 0):,} bytes\n"
            f"- **Architecture:** {result.facts.get('architecture', 'N/A')}\n"
            f"- **Subsystem:** {result.facts.get('subsystem', 'N/A')}\n"
            f"- **Compile Timestamp:** {result.facts.get('compile_timestamp', 'N/A')}\n"
            f"- **Overall Entropy:** {result.facts.get('overall_entropy', 0.0):.4f}"
        )
        if result.warnings:
            st.warning("Parse / Analysis Warnings:\n" + "\n".join(f"- {w}" for w in result.warnings))
        else:
            st.success("No structural parse warnings recorded.")

    # Report downloads
    st.divider()
    st.subheader("Download Offline Reports")
    stem = sanitize_filename(str(result.facts.get("filename", "sample")))
    html_bytes = render_html_report(result).encode("utf-8")
    json_bytes = render_json_report(result).encode("utf-8")
    dl1, dl2 = st.columns(2)
    dl1.download_button(
        label="Download HTML Report (Offline)",
        data=html_bytes,
        file_name=f"{stem}_report.html",
        mime="text/html",
        use_container_width=True,
    )
    dl2.download_button(
        label="Download JSON Report",
        data=json_bytes,
        file_name=f"{stem}_report.json",
        mime="application/json",
        use_container_width=True,
    )


def _page_analyze(cfg: AppConfig, predictor: ModelPredictor | None, yara_engine: YaraEngine, mode: str) -> None:
    st.title("Analyze a Windows PE File")
    st.warning(f"**Safety Notice:** {SAFETY_DISCLAIMER}")

    if predictor is None:
        st.error("Trained model artifacts not found. Run `triagelens train` from the terminal first.")
        return

    uploaded = st.file_uploader(
        f"Drop a Windows PE file (.exe, .dll, .sys, etc. — max {cfg.safety.max_file_size_mb:.0f} MB)",
        type=None,
        help="Uploaded bytes are saved to a random temporary .bin file and deleted immediately after static inspection.",
    )

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        if len(raw_bytes) > cfg.safety.max_file_size_bytes:
            st.error(
                f"File exceeds safety size limit ({len(raw_bytes) / (1024 * 1024):.2f} MB > "
                f"{cfg.safety.max_file_size_mb:.0f} MB). Upload rejected."
            )
            return

        if st.button("Analyze File Statically", type="primary"):
            with st.spinner("Extracting static PE features, running calibrated ML + SHAP, and scanning YARA..."):
                try:
                    with managed_temp_sample(
                        raw_bytes, max_size_bytes=cfg.safety.max_file_size_bytes
                    ) as temp_bin:
                        result = analyze_pe_file(
                            temp_bin,
                            cfg=cfg,
                            predictor=predictor,
                            yara_engine=yara_engine,
                            operating_mode=mode,
                            display_name=uploaded.name,
                        )
                    st.session_state["last_result"] = result
                except ValueError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Unexpected static analysis error: {exc}")

    if "last_result" in st.session_state:
        _render_result_details(st.session_state["last_result"])


def _page_batch(cfg: AppConfig, predictor: ModelPredictor | None, yara_engine: YaraEngine, mode: str) -> None:
    st.title("Batch Static PE Triage")
    st.warning(f"**Safety Notice:** {SAFETY_DISCLAIMER}")

    if predictor is None:
        st.error("Trained model artifacts not found. Run `triagelens train` first.")
        return

    source = st.radio("Batch Input Source", ["Upload Multiple Files", "Scan Local Folder Path"], horizontal=True)
    results_rows: list[dict[str, Any]] = []

    if source == "Upload Multiple Files":
        uploads = st.file_uploader("Select one or more PE files", accept_multiple_files=True)
        if uploads and st.button("Run Batch Analysis", type="primary"):
            progress = st.progress(0.0, text="Starting batch analysis...")
            for idx, up in enumerate(uploads):
                raw = up.getvalue()
                if len(raw) == 0 or len(raw) > cfg.safety.max_file_size_bytes:
                    results_rows.append(
                        {
                            "Filename": sanitize_filename(up.name),
                            "Verdict": "Inconclusive",
                            "RiskRank": 1,
                            "ML Probability": None,
                            "Confidence": 0.0,
                            "Packer Score": 0.0,
                            "YARA Hits": 0,
                            "SHA-256": "N/A",
                            "Notes": "Empty or exceeds safety file-size limit.",
                        }
                    )
                else:
                    with managed_temp_sample(raw, max_size_bytes=cfg.safety.max_file_size_bytes) as tmp_bin:
                        res = analyze_pe_file(
                            tmp_bin,
                            cfg=cfg,
                            predictor=predictor,
                            yara_engine=yara_engine,
                            operating_mode=mode,
                            display_name=up.name,
                        )
                    results_rows.append(
                        {
                            "Filename": res.facts.get("filename", up.name),
                            "Verdict": res.verdict,
                            "RiskRank": VERDICT_RISK_RANK.get(res.verdict, 0),
                            "ML Probability": res.ml_probability,
                            "Confidence": res.confidence,
                            "Packer Score": res.packer_score,
                            "YARA Hits": len(res.yara_matches),
                            "SHA-256": res.facts.get("sha256", "N/A"),
                            "Notes": res.verdict_rationale,
                        }
                    )
                progress.progress((idx + 1) / len(uploads), text=f"Analyzed {idx + 1}/{len(uploads)} files")
            st.session_state["batch_df"] = pd.DataFrame(results_rows)
    else:
        folder_str = st.text_input("Local folder path", placeholder=r"C:\Windows\System32")
        recursive = st.checkbox("Include subdirectories (--recursive)", value=False)
        max_files = st.slider("Max PE files to scan in one run", min_value=5, max_value=100, value=25)
        if folder_str and st.button("Scan Folder Statically", type="primary"):
            folder = Path(folder_str)
            if not folder.exists() or not folder.is_dir():
                st.error(f"Folder not found: {folder}")
            else:
                iterator = folder.rglob("*") if recursive else folder.glob("*")
                candidates: list[Path] = []
                for p in sorted(iterator):
                    if not p.is_file():
                        continue
                    try:
                        with p.open("rb") as h:
                            if h.read(2) == b"MZ":
                                candidates.append(p)
                    except OSError:
                        continue
                    if len(candidates) >= max_files:
                        break

                if not candidates:
                    st.info("No PE files (starting with 'MZ') found in that folder.")
                else:
                    progress = st.progress(0.0, text="Scanning folder...")
                    for idx, cand in enumerate(candidates):
                        res = analyze_pe_file(
                            cand,
                            cfg=cfg,
                            predictor=predictor,
                            yara_engine=yara_engine,
                            operating_mode=mode,
                        )
                        results_rows.append(
                            {
                                "Filename": res.facts.get("filename", cand.name),
                                "Verdict": res.verdict,
                                "RiskRank": VERDICT_RISK_RANK.get(res.verdict, 0),
                                "ML Probability": res.ml_probability,
                                "Confidence": res.confidence,
                                "Packer Score": res.packer_score,
                                "YARA Hits": len(res.yara_matches),
                                "SHA-256": res.facts.get("sha256", "N/A"),
                                "Notes": res.verdict_rationale,
                            }
                        )
                        progress.progress((idx + 1) / len(candidates), text=f"Analyzed {idx + 1}/{len(candidates)}")
                    st.session_state["batch_df"] = pd.DataFrame(results_rows)

    if "batch_df" in st.session_state and not st.session_state["batch_df"].empty:
        df = st.session_state["batch_df"].copy()
        df["_sort_p"] = df["ML Probability"].fillna(-1.0)
        df = df.sort_values(by=["RiskRank", "_sort_p", "Packer Score"], ascending=[False, False, False])
        display_df = df.drop(columns=["RiskRank", "_sort_p"]).reset_index(drop=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Analyzed", len(display_df))
        m2.metric("Malicious", int((display_df["Verdict"] == "Malicious").sum()))
        m3.metric("Suspicious", int((display_df["Verdict"] == "Suspicious").sum()))
        m4.metric("Likely Benign", int((display_df["Verdict"] == "Likely Benign").sum()))

        def _color_verdict(val: str) -> str:
            accent, bg = VERDICT_COLORS.get(val, ("#64748b", "transparent"))
            return f"color: {accent}; background-color: {bg}; font-weight: 700;"

        styled = display_df.style.map(_color_verdict, subset=["Verdict"])
        st.dataframe(styled, use_container_width=True, hide_index=True)

        csv_bytes = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Batch Results CSV",
            data=csv_bytes,
            file_name="triagelens_batch_results.csv",
            mime="text/csv",
        )


def _page_model_performance(cfg: AppConfig) -> None:
    st.title("Model Performance & Honest Evaluation")
    metrics_path = cfg.paths.models_dir / "metrics.json"
    card_path = cfg.paths.models_dir / "model_card.md"
    figs_dir = cfg.paths.figures_dir

    if not metrics_path.exists():
        st.error("Evaluation metrics not found. Run `triagelens train` first.")
        return

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    best_m = metrics["best_calibrated_test_metrics"]

    st.caption(
        f"Best Calibrated Model: **{metrics['best_model']}** (`{metrics['calibration_method']}` calibration) | "
        f"Splits: Train={metrics['split_sizes']['train']}, Val={metrics['split_sizes']['val']}, "
        f"Held-Out Test={metrics['split_sizes']['test']}"
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Test Accuracy", f"{best_m['accuracy']:.4f}")
    k2.metric("Test F1", f"{best_m['f1']:.4f}")
    k3.metric("Test ROC-AUC", f"{best_m['roc_auc']:.4f}")
    k4.metric("Test PR-AUC", f"{best_m['pr_auc']:.4f}")
    k5.metric("Test FPR", f"{best_m['fpr']:.4f}")
    k6.metric("Brier Score", f"{best_m['brier_score']:.5f}")

    if metrics.get("high_metric_warning"):
        st.warning(f"**Leakage & Dataset Bias Disclosure:** {metrics['high_metric_warning']}")

    st.subheader("Model Comparison (Held-Out Test Set)")
    comp_df = pd.DataFrame(
        [
            {
                "Model": row["model"],
                "Accuracy": row["test_metrics"]["accuracy"],
                "Precision": row["test_metrics"]["precision"],
                "Recall": row["test_metrics"]["recall"],
                "F1": row["test_metrics"]["f1"],
                "ROC-AUC": row["test_metrics"]["roc_auc"],
                "PR-AUC": row["test_metrics"]["pr_auc"],
                "FPR": row["test_metrics"]["fpr"],
                "FNR": row["test_metrics"]["fnr"],
                "Train (s)": row["train_time_sec"],
                "Infer (ms/file)": row["inference_ms_per_file"],
            }
            for row in metrics["model_comparison"]
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("Feature-Group Ablation Study")
    ab_df = pd.DataFrame(metrics["ablation"])
    st.dataframe(ab_df, use_container_width=True, hide_index=True)
    unavail = metrics.get("unavailable_ablation_groups", {})
    if unavail:
        st.info(
            "**Groups not evaluated in ablation (absent from dataset):** "
            + "; ".join(f"`{k}` ({v})" for k, v in unavail.items())
        )

    st.subheader("Evaluation Figures")
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Confusion Matrix & Comparison", "ROC & PR Curves", "Calibration & Ablation", "Global SHAP"]
    )

    def _show_fig(col: Any, filename: str, caption: str) -> None:
        fp = figs_dir / filename
        if fp.exists():
            col.image(str(fp), caption=caption, use_container_width=True)
        else:
            col.caption(f"Missing figure: {filename}")

    with tab1:
        c1, c2 = st.columns(2)
        _show_fig(c1, "confusion_matrix.png", "Held-Out Test Confusion Matrix")
        _show_fig(c2, "model_comparison.png", "Model Comparison Bar Chart")
    with tab2:
        c1, c2 = st.columns(2)
        _show_fig(c1, "roc_curves.png", "ROC Curves across Models")
        _show_fig(c2, "pr_curves.png", "Precision-Recall Curves across Models")
    with tab3:
        c1, c2 = st.columns(2)
        _show_fig(c1, "calibration_curve.png", "Reliability / Calibration Curve")
        _show_fig(c2, "ablation_study.png", "Feature-Group Ablation")
    with tab4:
        c1, c2 = st.columns(2)
        _show_fig(c1, "shap_summary.png", "Global SHAP Summary (Top 15 Features)")
        _show_fig(c2, "shap_bar.png", "Global Mean |SHAP| Impact")

    st.subheader("Model Card & Limitations")
    if card_path.exists():
        st.markdown(card_path.read_text(encoding="utf-8"))


def _page_about(cfg: AppConfig, yara_engine: YaraEngine) -> None:
    st.title("About TriageLens & Responsible Use")
    st.warning(f"**Safety Notice:** {SAFETY_DISCLAIMER}")

    st.markdown(
        f"""
        **TriageLens v{__version__}** is a lightweight, open-source, explainable static malware triage
        pipeline for Windows PE executables (`.exe`, `.dll`, `.sys`). It unifies static PE inspection,
        calibrated machine-learning classification, SHAP feature attributions, heuristic packer scoring,
        and optional YARA rules into one transparent workflow.

        ### Pipeline Data Flow
        ```
        [PE Binary (read-only bytes)]
               │
               ▼
        1. Safety Guardrails (<= {cfg.safety.max_file_size_mb:.0f} MB, MZ/PE magic, temp .bin cleanup, never execute)
               │
               ├──► 2a. Static PE Feature Extraction (pefile: headers, sections, entropy, imports, strings)
               │           │
               │           ├──► 3. Schema Alignment (59 ClaMP-aligned features) ──► Calibrated ML + SHAP
               │           └──► 4. Heuristic Packer Score (0–1) + Analyst Facts
               │
               └──► 2b. Optional YARA Rule Engine ({'Enabled' if yara_engine.scan_bytes(b'').available else 'Disabled — graceful fallback'})
               │
               ▼
        5. Transparent Triage Scorer ──► Verdict + Offline HTML / JSON Report
        ```

        ### Dataset Source & Honest Scope
        - Trained on the public **ClaMP Integrated (`ClaMP_Integrated-5184.csv`)** PE-header dataset
          (5,207 deduplicated samples: 2,488 benign, 2,719 malicious) so no live malware needs to be stored.
        - External PEiD signature columns (`packer`, `packer_type`) and zero-variance columns are dropped
          so the ML model uses **only features identically reproducible by `pefile`**.
        - Even though ClaMP has no import/string columns, TriageLens still extracts imports, curated API
          indicators, resources, and printable strings live for analyst display and packer scoring.

        ### Responsible Use & Ethics
        - **Defensive & Static Only:** TriageLens never executes, loads, or imports analyzed files and
          contains zero malware, exploit, or evasion code.
        - **Not Production Antivirus:** TriageLens is a teaching and research prototype. Always verify
          verdicts with secondary tools and sandbox analysis inside an isolated VM before taking action.
        - **Handling Real Samples:** If you test TriageLens on real malware outside this repository,
          obtain samples legally from a reputable research archive and analyze them strictly inside an
          isolated, snapshotted virtual machine with networking disabled.
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="TriageLens — Static Malware Triage",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    cfg = _get_config()
    predictor = _get_predictor(
        str(cfg.paths.models_dir / "model.joblib"),
        str(cfg.paths.models_dir / "feature_schema.json"),
    )
    yara_engine = _get_yara_engine(str(cfg.paths.rules_dir))

    with st.sidebar:
        st.markdown(f"## 🔍 TriageLens `v{__version__}`")
        st.caption("Explainable Static PE Triage")
        page = st.radio(
            "Navigation",
            ["Analyze", "Batch", "Model Performance", "About / Responsible Use"],
        )
        st.divider()
        operating_mode = st.selectbox(
            "Operating Threshold Mode",
            options=["default", "high_recall", "low_false_positives"],
            format_func=lambda m: {
                "default": "Default (Balanced)",
                "high_recall": "High Recall (Catch More Risk)",
                "low_false_positives": "Low False Positives (Conservative)",
            }[m],
            help="Switches the high-risk threshold using validation-selected operating points.",
        )
        st.divider()
        yara_ok = yara_engine.scan_bytes(b"").available
        st.caption(f"**YARA:** {'Enabled' if yara_ok else 'Disabled (not installed)'}")
        st.caption(f"**Model:** {predictor.model_name if predictor else 'Not trained'}")
        st.caption(f"**Max Upload:** {cfg.safety.max_file_size_mb:.0f} MB")

    if page == "Analyze":
        _page_analyze(cfg, predictor, yara_engine, operating_mode)
    elif page == "Batch":
        _page_batch(cfg, predictor, yara_engine, operating_mode)
    elif page == "Model Performance":
        _page_model_performance(cfg)
    else:
        _page_about(cfg, yara_engine)


if __name__ == "__main__":
    main()
