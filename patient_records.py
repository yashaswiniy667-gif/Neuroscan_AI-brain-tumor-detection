from datetime import date
import streamlit as st

from database import upsert_patient, get_user_patients


def validate_patient_fields(
    patient_id: str,
    patient_name: str,
    age: int,
    gender: str,
    scan_date,
):
    """Validate required patient intake fields."""
    if not patient_id or not patient_id.strip():
        return False, "Patient ID is required."
    if not patient_name or not patient_name.strip():
        return False, "Patient Name is required."
    if age is None or int(age) < 0 or int(age) > 120:
        return False, "Age must be between 0 and 120."
    if not gender:
        return False, "Gender is required."
    if not scan_date:
        return False, "Scan Date is required."
    return True, ""


def render_patient_intake_form(user_id: str):
    """
    Render the Patient Information form before MRI upload/analysis.
    Allows selecting an existing patient or entering a new one.
    Returns active patient dict or None.
    """
    existing_patients = get_user_patients(user_id)
    active = st.session_state.get("active_patient") or {}

    if existing_patients:
        options = ["-- Enter New Patient --"] + [
            f"{p['patient_id']} | {p['patient_name']}" for p in existing_patients
        ]
        selected = st.selectbox(
            "Load Existing Patient (Optional)",
            options=options,
            index=0,
        )
        if selected != "-- Enter New Patient --":
            sel_pid = selected.split(" | ")[0]
            matched = next((p for p in existing_patients if p["patient_id"] == sel_pid), None)
            if matched:
                active = {
                    "patient_id": matched.get("patient_id", ""),
                    "patient_name": matched.get("patient_name", ""),
                    "age": int(matched.get("age", 30)),
                    "gender": matched.get("gender", "Male"),
                    "phone": matched.get("phone", ""),
                    "scan_date": active.get("scan_date", str(date.today())),
                    "clinical_notes": matched.get("clinical_notes", ""),
                }

    with st.form("patient_intake_form"):
        col1, col2 = st.columns(2)
        with col1:
            patient_id = st.text_input(
                "Patient ID *",
                value=active.get("patient_id", ""),
                placeholder="e.g., PAT-1001",
            )
            patient_name = st.text_input(
                "Patient Name *",
                value=active.get("patient_name", ""),
                placeholder="Full name of patient",
            )
            age = st.number_input(
                "Age *",
                min_value=0,
                max_value=120,
                value=int(active.get("age", 35)),
                step=1,
            )
        with col2:
            gender_options = ["Male", "Female", "Other"]
            default_gender = active.get("gender", "Male")
            gender_idx = gender_options.index(default_gender) if default_gender in gender_options else 0
            gender = st.selectbox("Gender *", gender_options, index=gender_idx)
            phone = st.text_input(
                "Phone Number (Optional)",
                value=active.get("phone", ""),
                placeholder="+1 555 000 0000",
            )
            scan_date_val = st.date_input("Scan Date *", value=date.today())

        clinical_notes = st.text_area(
            "Clinical Notes (Optional)",
            value=active.get("clinical_notes", ""),
            placeholder="Symptoms, referral reason, prior imaging notes...",
            height=80,
        )

        submitted = st.form_submit_button(
            "Save & Continue to MRI Upload",
            type="primary",
            use_container_width=True,
        )

        if submitted:
            ok, err = validate_patient_fields(
                patient_id, patient_name, age, gender, scan_date_val
            )
            if not ok:
                st.error(err)
            else:
                saved_ok, msg = upsert_patient(
                    user_id=user_id,
                    patient_id=patient_id,
                    patient_name=patient_name,
                    age=int(age),
                    gender=gender,
                    phone=phone,
                    clinical_notes=clinical_notes,
                )
                if saved_ok:
                    patient_data = {
                        "patient_id": patient_id.strip(),
                        "patient_name": patient_name.strip(),
                        "age": int(age),
                        "gender": gender,
                        "phone": phone.strip(),
                        "scan_date": str(scan_date_val),
                        "clinical_notes": clinical_notes.strip(),
                    }
                    st.session_state["active_patient"] = patient_data
                    st.success("Patient information saved. You can now upload the Brain MRI below.")
                    st.rerun()
                else:
                    st.error(msg)

    return st.session_state.get("active_patient")


def render_patient_records_page(user: dict):
    """Render the dedicated Patient Information Management page."""
    user_id = user["user_id"]
    st.title("👥 Patient Records Management")
    st.caption("Add, update, and search patient profiles associated with your account.")

    tab_list, tab_add = st.tabs(["📋 Saved Patients", "➕ Add / Update Patient"])

    with tab_list:
        search = st.text_input(
            "Search Patients by ID or Name",
            placeholder="Type Patient ID or Name...",
        )
        patients = get_user_patients(user_id, search_query=search)

        if not patients:
            st.info("No patient records found. Use the 'Add / Update Patient' tab to create one.")
        else:
            for p in patients:
                with st.container(border=True):
                    c1, c2, c3, c4 = st.columns([1.4, 1.8, 1.2, 1.2])
                    with c1:
                        st.markdown(f"**ID:** `{p.get('patient_id', '')}`")
                        st.caption(f"Gender: {p.get('gender', 'N/A')}")
                    with c2:
                        st.markdown(f"**{p.get('patient_name', '')}**")
                        st.caption(f"Age: {p.get('age', 'N/A')} yrs | Phone: {p.get('phone') or 'N/A'}")
                    with c3:
                        notes = p.get("clinical_notes") or "No notes"
                        st.caption(f"Notes: {notes[:70]}{'...' if len(notes) > 70 else ''}")
                    with c4:
                        if st.button(
                            "🧠 Analyze MRI",
                            key=f"analyze_{p['patient_id']}",
                            use_container_width=True,
                        ):
                            st.session_state["active_patient"] = {
                                "patient_id": p.get("patient_id", ""),
                                "patient_name": p.get("patient_name", ""),
                                "age": int(p.get("age", 35)),
                                "gender": p.get("gender", "Male"),
                                "phone": p.get("phone", ""),
                                "scan_date": str(date.today()),
                                "clinical_notes": p.get("clinical_notes", ""),
                            }
                            st.session_state["nav_page"] = "New MRI Analysis"
                            st.rerun()

    with tab_add:
        with st.form("add_patient_record_form"):
            col1, col2 = st.columns(2)
            with col1:
                pid = st.text_input("Patient ID *", placeholder="e.g., PAT-1001")
                pname = st.text_input("Patient Name *", placeholder="Full Name")
                age = st.number_input("Age *", min_value=0, max_value=120, value=35)
            with col2:
                gender = st.selectbox("Gender *", ["Male", "Female", "Other"])
                phone = st.text_input("Phone Number (Optional)", placeholder="+1 555 000 0000")
            notes = st.text_area("Clinical Notes (Optional)", height=90)
            submitted = st.form_submit_button("Save Patient Record", type="primary", use_container_width=True)

            if submitted:
                ok, err = validate_patient_fields(pid, pname, age, gender, date.today())
                if not ok:
                    st.error(err)
                else:
                    saved_ok, msg = upsert_patient(
                        user_id=user_id,
                        patient_id=pid,
                        patient_name=pname,
                        age=int(age),
                        gender=gender,
                        phone=phone,
                        clinical_notes=notes,
                    )
                    if saved_ok:
                        st.success(f"Patient '{pname}' ({pid}) saved successfully!")
                    else:
                        st.error(msg)
