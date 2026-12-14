import streamlit as st


def render_welcome_page():
    """Render the modern medical AI landing page before authentication."""
    st.markdown(
        """
        <style>
        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(14px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes pulseGlow {
            0%, 100% { box-shadow: 0 0 0 0 rgba(11, 94, 215, 0.25); }
            50% { box-shadow: 0 0 28px 4px rgba(11, 94, 215, 0.22); }
        }
        .ns-navbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 14px 24px;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            margin-bottom: 24px;
            box-shadow: 0 4px 16px rgba(10, 37, 64, 0.04);
        }
        .ns-logo {
            font-size: 22px;
            font-weight: 800;
            color: #0A2540;
            letter-spacing: 0.6px;
        }
        .ns-badge {
            background: #EFF6FF;
            color: #0B5ED7;
            font-size: 12px;
            font-weight: 700;
            padding: 6px 14px;
            border-radius: 999px;
            border: 1px solid #BFDBFE;
        }
        .ns-hero {
            background: linear-gradient(135deg, #0A2540 0%, #103A66 55%, #0B5ED7 100%);
            border-radius: 20px;
            padding: 44px 40px;
            color: #FFFFFF;
            animation: fadeUp 0.6s ease-out;
            box-shadow: 0 18px 40px rgba(10, 37, 64, 0.16);
            margin-bottom: 28px;
        }
        .ns-hero-tag {
            display: inline-block;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.28);
            color: #E0F2FE;
            padding: 5px 14px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.6px;
            margin-bottom: 14px;
        }
        .ns-hero-title {
            font-size: 46px;
            font-weight: 800;
            line-height: 1.12;
            margin: 0 0 10px 0;
            letter-spacing: 0.8px;
        }
        .ns-hero-subtitle {
            font-size: 20px;
            font-weight: 600;
            color: #BAE6FD;
            margin-bottom: 14px;
        }
        .ns-hero-desc {
            font-size: 16px;
            color: #E2E8F0;
            line-height: 1.6;
            max-width: 620px;
        }
        .ns-mri-card {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.22);
            border-radius: 18px;
            padding: 22px;
            text-align: center;
            animation: pulseGlow 3.2s infinite;
        }
        .ns-feature-card {
            background: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-radius: 16px;
            padding: 24px 22px;
            height: 100%;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .ns-feature-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 12px 28px rgba(11, 94, 215, 0.12);
        }
        .ns-feature-icon {
            width: 44px;
            height: 44px;
            border-radius: 12px;
            background: #EFF6FF;
            color: #0B5ED7;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 22px;
            margin-bottom: 14px;
        }
        .ns-feature-title {
            font-size: 17px;
            font-weight: 700;
            color: #0A2540;
            margin-bottom: 8px;
        }
        .ns-feature-text {
            font-size: 14px;
            color: #475569;
            line-height: 1.55;
        }
        .ns-footer {
            text-align: center;
            color: #64748B;
            font-size: 13px;
            margin-top: 32px;
            padding: 16px 0;
            border-top: 1px solid #E2E8F0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Top Navigation Bar
    st.markdown(
        """
        <div class="ns-navbar">
            <div class="ns-logo">🧠 NEUROSCAN AI</div>
            <div class="ns-badge">MobileNetV2 • Grad-CAM • Clinical Screening Platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Hero Section
    hero_left, hero_right = st.columns([1.65, 1.0], gap="large")

    with hero_left:
        st.markdown(
            """
            <div class="ns-hero">
                <div class="ns-hero-tag">DEEP LEARNING MEDICAL IMAGING</div>
                <div class="ns-hero-title">NEUROSCAN AI</div>
                <div class="ns-hero-subtitle">AI-Powered Brain Tumor Detection and MRI Analysis</div>
                <div class="ns-hero-desc">
                    Empowering early brain tumor screening through artificial intelligence and deep learning.
                    Analyze brain MRI scans with automated image quality checks, multi-class tumor classification,
                    Grad-CAM explainability heatmaps, and downloadable clinical PDF reports.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        btn_col1, btn_col2, _ = st.columns([1, 1.1, 1.3])
        with btn_col1:
            if st.button("LOGIN", type="primary", use_container_width=True):
                st.session_state["auth_page"] = "login"
                st.rerun()
        with btn_col2:
            if st.button("CREATE ACCOUNT", use_container_width=True):
                st.session_state["auth_page"] = "register"
                st.rerun()

    with hero_right:
        st.markdown(
            """
            <div style="background: linear-gradient(160deg, #F0F6FF 0%, #FFFFFF 100%);
                        border: 1px solid #BFDBFE; border-radius: 20px; padding: 26px;
                        text-align: center; box-shadow: 0 12px 30px rgba(11, 94, 215, 0.08);">
                <svg viewBox="0 0 220 220" width="185" height="185" xmlns="http://www.w3.org/2000/svg">
                    <defs>
                        <radialGradient id="mriBg" cx="50%" cy="50%" r="50%">
                            <stop offset="0%" stop-color="#1E3A8A"/>
                            <stop offset="70%" stop-color="#0A2540"/>
                            <stop offset="100%" stop-color="#061529"/>
                        </radialGradient>
                    </defs>
                    <circle cx="110" cy="110" r="102" fill="url(#mriBg)" stroke="#60A5FA" stroke-width="3"/>
                    <ellipse cx="110" cy="110" rx="72" ry="84" fill="none" stroke="#93C5FD" stroke-width="2.5" stroke-dasharray="6 4"/>
                    <path d="M110,36 C74,36 48,66 48,108 C48,150 74,182 106,182 L106,36 Z" fill="#1D4ED8" opacity="0.45" stroke="#BAE6FD" stroke-width="2"/>
                    <path d="M110,36 C146,36 172,66 172,108 C172,150 146,182 114,182 L114,36 Z" fill="#1D4ED8" opacity="0.45" stroke="#BAE6FD" stroke-width="2"/>
                    <circle cx="138" cy="86" r="16" fill="#F59E0B" opacity="0.72"/>
                    <circle cx="138" cy="86" r="24" fill="none" stroke="#FBBF24" stroke-width="1.8" stroke-dasharray="3 3"/>
                    <line x1="25" y1="110" x2="195" y2="110" stroke="#38BDF8" stroke-width="1.2" opacity="0.6"/>
                    <line x1="110" y1="25" x2="110" y2="195" stroke="#38BDF8" stroke-width="1.2" opacity="0.6"/>
                </svg>
                <div style="font-weight: 700; color: #0A2540; font-size: 16px; margin-top: 10px;">
                    4-Class MRI Screening
                </div>
                <div style="color: #475569; font-size: 13px; margin-top: 4px;">
                    Glioma • Meningioma • Pituitary • No Tumor
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Platform Capabilities")

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (
            "🩻",
            "MRI Quality Check",
            "Automated pre-screening of resolution, brightness, contrast, sharpness, and blank-scan detection.",
        ),
        (
            "🧠",
            "MobileNetV2 Deep Learning",
            "Fast and accurate 4-class brain tumor classification with confidence scoring and class probabilities.",
        ),
        (
            "🔥",
            "Grad-CAM Explainability",
            "Visual attention heatmaps highlighting MRI regions that contributed most to the AI prediction.",
        ),
        (
            "📄",
            "Patient Records & PDF Reports",
            "Secure MongoDB storage per clinician with searchable history and downloadable medical-style PDF reports.",
        ),
    ]
    for col, (icon, title, desc) in zip([c1, c2, c3, c4], cards):
        with col:
            st.markdown(
                f"""
                <div class="ns-feature-card">
                    <div class="ns-feature-icon">{icon}</div>
                    <div class="ns-feature-title">{title}</div>
                    <div class="ns-feature-text">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="ns-footer">
            <strong>NeuroScan AI</strong> — Academic Brain MRI Screening Prototype.
            Sign in or create an account to begin analyzing scans.
        </div>
        """,
        unsafe_allow_html=True,
    )
