import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from database import get_user_dashboard_stats


def _display_label(cls_name: str) -> str:
    mapping = {
        "glioma": "Glioma",
        "meningioma": "Meningioma",
        "notumor": "No Tumor",
        "pituitary": "Pituitary Tumor",
    }
    return mapping.get(str(cls_name).lower(), str(cls_name))


def render_dashboard(user: dict):
    """Render the personalized professional dashboard with live MongoDB stats."""
    user_id = user["user_id"]
    full_name = user.get("full_name", "User")

    st.markdown(
        f"""
        <div style="background: linear-gradient(135deg, #0A2540 0%, #0B5ED7 100%);
                    color: #FFFFFF; padding: 24px 28px; border-radius: 16px;
                    margin-bottom: 22px; box-shadow: 0 10px 25px rgba(10, 37, 64, 0.14);">
            <div style="font-size: 13px; color: #BAE6FD; font-weight: 600; letter-spacing: 0.5px;">
                CLINICAL SCREENING DASHBOARD
            </div>
            <div style="font-size: 28px; font-weight: 800; margin-top: 4px;">
                Welcome back, {full_name}
            </div>
            <div style="font-size: 14px; color: #E2E8F0; margin-top: 4px;">
                Real-time overview of your brain MRI scans, AI predictions, and patient activity.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stats = get_user_dashboard_stats(user_id)

    # Summary Cards (6 required metrics)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    cards = [
        (c1, "Total MRI Scans", stats["total_scans"], "#0B5ED7"),
        (c2, "Total Predictions", stats["total_predictions"], "#0A2540"),
        (c3, "Glioma Cases", stats["glioma"], "#DC2626"),
        (c4, "Meningioma Cases", stats["meningioma"], "#D97706"),
        (c5, "Pituitary Cases", stats["pituitary"], "#7C3AED"),
        (c6, "No Tumor Cases", stats["notumor"], "#059669"),
    ]
    for col, label, value, accent in cards:
        with col:
            st.markdown(
                f"""
                <div style="background: #FFFFFF; border: 1px solid #DBEAFE;
                            border-top: 4px solid {accent}; border-radius: 12px;
                            padding: 16px 14px; text-align: center;
                            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);">
                    <div style="font-size: 12px; color: #64748B; font-weight: 600;">{label}</div>
                    <div style="font-size: 28px; color: #0A2540; font-weight: 800; margin-top: 6px;">
                        {value}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Quick Action Buttons
    qa1, qa2, qa3 = st.columns(3)
    with qa1:
        if st.button("➕ New MRI Analysis", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "New MRI Analysis"
            st.rerun()
    with qa2:
        if st.button("👥 Manage Patient Records", use_container_width=True):
            st.session_state["nav_page"] = "Patient Records"
            st.rerun()
    with qa3:
        if st.button("📜 View Prediction History", use_container_width=True):
            st.session_state["nav_page"] = "Prediction History"
            st.rerun()

    st.markdown("---")

    # Charts & Recent Activity
    chart_col1, chart_col2 = st.columns([1.15, 1.0], gap="large")

    with chart_col1:
        st.subheader("📊 Prediction Distribution")
        if stats["total_predictions"] == 0:
            st.info(
                "No MRI predictions recorded yet. Start a New MRI Analysis to see live statistics."
            )
        else:
            categories = ["Glioma", "Meningioma", "Pituitary Tumor", "No Tumor"]
            counts = [
                stats["glioma"],
                stats["meningioma"],
                stats["pituitary"],
                stats["notumor"],
            ]
            palette = ["#DC2626", "#D97706", "#7C3AED", "#059669"]

            fig, ax = plt.subplots(figsize=(6, 3.6))
            bars = ax.bar(categories, counts, color=palette, width=0.55)
            ax.set_ylabel("Number of Scans", fontsize=10, color="#0A2540")
            ax.set_title("Predictions by Tumor Category", fontsize=11, fontweight="bold", color="#0A2540")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.yaxis.get_major_locator().set_params(integer=True)

            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.05,
                    f"{int(h)}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    color="#0A2540",
                )
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with chart_col2:
        st.subheader("🕒 Recent Scan Activity")
        recent = stats.get("recent_predictions", [])
        if not recent:
            st.info("Your recent MRI scan activity will appear here.")
        else:
            rows = []
            for item in recent:
                rows.append(
                    {
                        "Patient ID": item.get("patient_id", ""),
                        "Patient Name": item.get("patient_name", ""),
                        "Scan Date": item.get("scan_date", ""),
                        "Prediction": _display_label(item.get("predicted_class", "")),
                        "Confidence": f"{float(item.get('confidence', 0)):.2f}%",
                    }
                )
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)
