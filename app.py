import os
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Nano-CIM | Analog Crossbar Simulator Dashboard",
    page_icon="⚡",
    layout="wide",
)


def resolve_path(*candidates: str) -> str | None:
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


@st.cache_data
def load_results():
    pim_path = resolve_path("results/pim_sweep.csv", "pim_sweep.csv")
    cls_path = resolve_path("results/class_vulnerability.csv", "class_vulnerability.csv")
    df_pim = pd.read_csv(pim_path) if pim_path else pd.DataFrame()
    df_cls = pd.read_csv(cls_path) if cls_path else pd.DataFrame()
    return df_pim, df_cls


CLASS_NAMES = {
    0: "Center",
    1: "Donut",
    2: "Edge-Loc",
    3: "Edge-Ring",
    4: "Loc",
    5: "Near-full",
    6: "Random",
    7: "Scratch",
    8: "none",
}

st.title("⚡ Nano-CIM: Physics-Informed Analog Crossbar Simulator")
st.caption(
    "Zero-dependency C++17 PIM crossbar study (13,417 parameters, 45 WM-811K 64×64 wafers across 9 defect classes) "
    "with differential conductance drift, thermal noise, SAF, ADC quantization, and pre-ReLU calibration."
)

# Top summary KPIs from verified runs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model Parameters", "13,417", "8 layers (Edge-WaferNet family)")
c2.metric("Evaluation Set", "45 Wafers", "9 classes × 5 wafers (64×64)")
c3.metric("Peak ADC Efficiency", "40.68 TOPS/W", "2-bit ADC (3.83 TOPS/W @ 8-bit)")
c4.metric("Digital FP32 Mean", "75.56%", "15.56% uncal / 13.33% cal @ stress")

df_pim, df_cls = load_results()

tab1, tab2, tab3 = st.tabs(["📊 Sweeps & Efficiency", "🧩 Per-Class Stress Analysis", "🔬 Crossbar Physics & Repro"])

with tab1:
    if df_pim.empty:
        st.warning("`results/pim_sweep.csv` not found. Run `./nano_cim` first to generate CSV outputs.")
    else:
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("ADC Precision Sweep (350 K, 3,600 s, 1% SAF)")
            adc_df = df_pim[df_pim["experiment"] == "adc_sweep"].copy()
            st.dataframe(adc_df, use_container_width=True, hide_index=True)

        with col_right:
            st.subheader("6-Bit Drift & Temperature Sweep (1% SAF)")
            temp_filter = st.multiselect(
                "Filter Temperature (K)",
                options=sorted(df_pim[df_pim["experiment"] == "drift_temp_sweep"]["temp_k"].unique()),
                default=sorted(df_pim[df_pim["experiment"] == "drift_temp_sweep"]["temp_k"].unique()),
            )
            drift_df = df_pim[
                (df_pim["experiment"] == "drift_temp_sweep") & (df_pim["temp_k"].isin(temp_filter))
            ].copy()
            st.dataframe(drift_df, use_container_width=True, hide_index=True)

        fig1_path = resolve_path("figures/fig1_pim_drift_adc.png", "fig1_pim_drift_adc.png")
        if fig1_path:
            st.image(fig1_path, caption="Figure 1: Conductance Drift Across Time/Temperature & ADC Trade-Off", use_container_width=True)

with tab2:
    if df_cls.empty:
        st.warning("`results/class_vulnerability.csv` not found. Run `./nano_cim` first.")
    else:
        st.subheader("Per-Class Accuracy Under Severe Stress (4-bit ADC, 360 K, 86,400 s, 2% SAF)")
        view_df = df_cls.copy()
        view_df["class_name"] = view_df["class_id"].map(CLASS_NAMES).fillna(view_df["class_id"].astype(str))
        view_df["cal_delta"] = view_df["cal_acc"] - view_df["uncal_acc"]
        st.dataframe(
            view_df[["class_id", "class_name", "fp32_acc", "uncal_acc", "cal_acc", "cal_delta"]],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("**Interactive Per-Class Comparison**")
        chart_df = view_df.set_index("class_name")[["fp32_acc", "uncal_acc", "cal_acc"]]
        st.bar_chart(chart_df, height=320)

        fig2_path = resolve_path("figures/fig2_class_vulnerability.png", "fig2_class_vulnerability.png")
        if fig2_path:
            st.image(fig2_path, caption="Figure 2: Per-Class Vulnerability Across 9 Defect Classes", use_container_width=True)

with tab3:
    st.subheader("Crossbar Physics & Pre-ReLU Calibration Summary")
    st.markdown(
        """
        - **Differential Conductance Mapping:** Weights normalized to $[-1, 1]$ map onto $(G^+, G^-)$ in $[1\,\mu\text{S}, 100\,\mu\text{S}]$.
        - **Conductance Drift & Thermal Noise:** $G(t) = G_0 \max(1, t)^{-\nu}$ ($\nu = 0.045$) plus $\mathcal{N}(0, \sigma_{\\text{th}}^2(T))$ with $\sigma_{\\text{th}}(T) = 0.25\,\mu\text{S}\sqrt{T/300\,\text{K}}$.
        - **Stuck-At Faults & ADC Quantization:** Positive-branch SAF clamping at rate $p_{\\text{SAF}}$ and symmetric $b$-bit ADC quantization ($2\text{--}8$ bits).
        - **Pre-ReLU Per-Channel Calibration:** Closed-form least-squares affine $(\\alpha_c, \\beta_c)$ fitted prior to ReLU over $N_{\\text{cal}} = 18$ calibration wafers.
        """
    )
    st.code("g++ -O3 -std=c++17 nano_cim.cpp -o nano_cim && ./nano_cim\nstreamlit run app.py", language="bash")
