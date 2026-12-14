import re
import bcrypt
import streamlit as st

from database import (
    create_user,
    get_user_by_email,
    get_user_by_id,
    update_user_password,
)


EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
PHONE_REGEX = re.compile(r"^[0-9+\-\s()]{7,20}$")


def hash_password(password: str) -> str:
    """Hash a plain-text password using bcrypt."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plain-text password against a stored bcrypt hash."""
    if not password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(
            password.encode("utf-8"),
            password_hash.encode("utf-8"),
        )
    except Exception:
        return False


def validate_email(email: str) -> bool:
    """Return True if email matches a standard email format."""
    return bool(email and EMAIL_REGEX.match(email.strip()))


def register_user(
    full_name: str,
    email: str,
    phone: str,
    password: str,
    confirm_password: str,
):
    """Validate inputs, hash password, and store a new user in MongoDB."""
    if not full_name or not full_name.strip():
        return False, "Full Name is required."
    if not email or not email.strip():
        return False, "Email is required."
    if not validate_email(email):
        return False, "Please enter a valid email address."
    if not phone or not phone.strip():
        return False, "Phone Number is required."
    if not PHONE_REGEX.match(phone.strip()):
        return False, "Please enter a valid phone number (7-20 digits)."
    if not password:
        return False, "Password is required."
    if len(password) < 6:
        return False, "Password must be at least 6 characters long."
    if password != confirm_password:
        return False, "Passwords do not match."

    existing = get_user_by_email(email)
    if existing is not None:
        return False, "An account with this email address already exists."

    pw_hash = hash_password(password)
    return create_user(full_name, email, phone, pw_hash)


def login_user(email: str, password: str):
    """Verify user credentials and return (success, user_dict_or_error)."""
    if not email or not email.strip():
        return False, "Please enter your email address."
    if not password:
        return False, "Please enter your password."

    user = get_user_by_email(email)
    if user is None:
        return False, "Invalid email or password."

    if not verify_password(password, user.get("password_hash", "")):
        return False, "Invalid email or password."

    safe_user = {k: v for k, v in user.items() if k != "password_hash"}
    return True, safe_user


def change_user_password(
    user_id: str,
    old_password: str,
    new_password: str,
    confirm_new_password: str,
):
    """Verify old password before updating to a new hashed password."""
    if not old_password:
        return False, "Current password is required."
    if not new_password:
        return False, "New password is required."
    if len(new_password) < 6:
        return False, "New password must be at least 6 characters long."
    if new_password != confirm_new_password:
        return False, "New passwords do not match."
    if old_password == new_password:
        return False, "New password must be different from the current password."

    user = get_user_by_id(user_id, include_password_hash=True)
    if user is None:
        return False, "User account not found."

    if not verify_password(old_password, user.get("password_hash", "")):
        return False, "Current password is incorrect."

    new_hash = hash_password(new_password)
    return update_user_password(user_id, new_hash)


# ============================================================
# SESSION MANAGEMENT
# ============================================================

def init_session_state():
    """Initialize required authentication and navigation session keys."""
    defaults = {
        "authenticated": False,
        "user": None,
        "auth_page": "welcome",
        "nav_page": "Dashboard",
        "active_patient": None,
        "last_prediction": None,
        "selected_history_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def is_authenticated() -> bool:
    """Return True if a valid user session is active."""
    return bool(
        st.session_state.get("authenticated")
        and st.session_state.get("user")
        and st.session_state["user"].get("user_id")
    )


def require_auth() -> bool:
    """Guard protected pages; redirects to welcome/login if unauthenticated."""
    if not is_authenticated():
        st.warning("Please log in to access this page.")
        st.session_state["auth_page"] = "login"
        st.rerun()
        return False
    return True


def logout_user():
    """Clear user session and return to welcome page."""
    st.session_state["authenticated"] = False
    st.session_state["user"] = None
    st.session_state["auth_page"] = "welcome"
    st.session_state["nav_page"] = "Dashboard"
    st.session_state["active_patient"] = None
    st.session_state["last_prediction"] = None
    st.session_state["selected_history_id"] = None


# ============================================================
# AUTH UI PAGES
# ============================================================

def _inject_auth_styles():
    st.markdown(
        """
        <style>
        .auth-card {
            background: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-radius: 16px;
            padding: 32px 30px;
            box-shadow: 0 10px 30px rgba(10, 37, 64, 0.08);
            margin-top: 12px;
        }
        .auth-brand {
            color: #0A2540;
            font-size: 28px;
            font-weight: 800;
            letter-spacing: 0.5px;
            margin-bottom: 4px;
            text-align: center;
        }
        .auth-subtitle {
            color: #475569;
            font-size: 14px;
            text-align: center;
            margin-bottom: 22px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_login_page():
    """Render the User Login page."""
    _inject_auth_styles()

    top_col1, _ = st.columns([1, 5])
    with top_col1:
        if st.button("← Back to Home", use_container_width=True):
            st.session_state["auth_page"] = "welcome"
            st.rerun()

    _, center_col, _ = st.columns([1.1, 1.5, 1.1])
    with center_col:
        st.markdown(
            """
            <div class="auth-card">
                <div class="auth-brand">🧠 NEUROSCAN AI</div>
                <div class="auth-subtitle">Sign in to access your Brain MRI Analysis Workspace</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("login_form", clear_on_submit=False):
            email = st.text_input("Email Address", placeholder="doctor@hospital.org")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            submitted = st.form_submit_button("LOGIN", type="primary", use_container_width=True)

            if submitted:
                ok, result = login_user(email, password)
                if ok:
                    st.session_state["authenticated"] = True
                    st.session_state["user"] = result
                    st.session_state["nav_page"] = "Dashboard"
                    st.success(f"Welcome back, {result['full_name']}!")
                    st.rerun()
                else:
                    st.error(result)

        st.markdown("---")
        col_a, col_b = st.columns([1.4, 1])
        with col_a:
            st.markdown("Don't have an account yet?")
        with col_b:
            if st.button("Create Account", use_container_width=True):
                st.session_state["auth_page"] = "register"
                st.rerun()


def render_register_page():
    """Render the User Registration page."""
    _inject_auth_styles()

    top_col1, _ = st.columns([1, 5])
    with top_col1:
        if st.button("← Back to Home", use_container_width=True):
            st.session_state["auth_page"] = "welcome"
            st.rerun()

    _, center_col, _ = st.columns([1, 1.7, 1])
    with center_col:
        st.markdown(
            """
            <div class="auth-card">
                <div class="auth-brand">🧠 NEUROSCAN AI</div>
                <div class="auth-subtitle">Create your clinician or researcher account</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("register_form", clear_on_submit=False):
            full_name = st.text_input("Full Name *", placeholder="Dr. Jane Doe")
            email = st.text_input("Email Address *", placeholder="jane.doe@clinic.org")
            phone = st.text_input("Phone Number *", placeholder="+1 555 234 5678")
            password = st.text_input(
                "Password *",
                type="password",
                placeholder="Minimum 6 characters",
            )
            confirm_password = st.text_input(
                "Confirm Password *",
                type="password",
                placeholder="Re-enter your password",
            )
            submitted = st.form_submit_button(
                "CREATE ACCOUNT",
                type="primary",
                use_container_width=True,
            )

            if submitted:
                ok, result = register_user(
                    full_name=full_name,
                    email=email,
                    phone=phone,
                    password=password,
                    confirm_password=confirm_password,
                )
                if ok:
                    st.success(
                        "Account created successfully! Please sign in with your credentials."
                    )
                    st.session_state["register_success"] = True
                else:
                    st.error(result)

        st.markdown("---")
        col_a, col_b = st.columns([1.4, 1])
        with col_a:
            st.markdown("Already have an account?")
        with col_b:
            if st.button("Sign In", use_container_width=True):
                st.session_state["auth_page"] = "login"
                st.rerun()
