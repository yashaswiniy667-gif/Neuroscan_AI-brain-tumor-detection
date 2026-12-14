import uuid
from datetime import datetime, timezone
from pymongo import MongoClient, DESCENDING
from pymongo.errors import DuplicateKeyError, PyMongoError

from config import MONGO_URI, MONGO_DB_NAME


_client = None
_db = None


def get_database():
    """Return the MongoDB database instance, initializing indexes once."""
    global _client, _db
    if _db is not None:
        return _db

    try:
        _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        _client.admin.command("ping")
        _db = _client[MONGO_DB_NAME]

        _db["users"].create_index("email", unique=True)
        _db["users"].create_index("user_id", unique=True)
        _db["prediction_history"].create_index("prediction_id", unique=True)
        _db["prediction_history"].create_index(
            [("user_id", 1), ("created_at", DESCENDING)]
        )
        _db["patients"].create_index(
            [("user_id", 1), ("patient_id", 1)], unique=True
        )
        return _db
    except PyMongoError as exc:
        _client = None
        _db = None
        raise ConnectionError(f"Unable to connect to MongoDB: {exc}") from exc


def test_connection():
    """Check if MongoDB is reachable. Returns (ok: bool, message: str)."""
    try:
        db = get_database()
        db.command("ping")
        return True, "Connected to MongoDB"
    except Exception as exc:
        return False, str(exc)


# ============================================================
# USERS COLLECTION
# ============================================================

def create_user(full_name: str, email: str, phone: str, password_hash: str):
    """Insert a new user record. Returns (success: bool, result: dict | str)."""
    try:
        db = get_database()
        user_doc = {
            "user_id": str(uuid.uuid4()),
            "full_name": full_name.strip(),
            "email": email.strip().lower(),
            "phone": phone.strip(),
            "password_hash": password_hash,
            "created_at": datetime.now(timezone.utc),
        }
        db["users"].insert_one(user_doc)
        user_doc.pop("_id", None)
        user_doc.pop("password_hash", None)
        return True, user_doc
    except DuplicateKeyError:
        return False, "An account with this email address already exists."
    except Exception as exc:
        return False, f"Database error while creating user: {exc}"


def get_user_by_email(email: str):
    """Fetch a user document by email (includes password_hash for verification)."""
    try:
        db = get_database()
        user = db["users"].find_one({"email": email.strip().lower()}, {"_id": 0})
        return user
    except Exception:
        return None


def get_user_by_id(user_id: str, include_password_hash: bool = False):
    """Fetch a user document by user_id."""
    try:
        db = get_database()
        projection = {"_id": 0}
        if not include_password_hash:
            projection["password_hash"] = 0
        return db["users"].find_one({"user_id": user_id}, projection)
    except Exception:
        return None


def update_user_profile(user_id: str, full_name: str, phone: str):
    """Update full_name and phone for a user."""
    try:
        db = get_database()
        result = db["users"].update_one(
            {"user_id": user_id},
            {"$set": {"full_name": full_name.strip(), "phone": phone.strip()}},
        )
        if result.matched_count == 0:
            return False, "User account not found."
        return True, "Profile updated successfully."
    except Exception as exc:
        return False, f"Database error while updating profile: {exc}"


def update_user_password(user_id: str, new_password_hash: str):
    """Update password_hash for a user."""
    try:
        db = get_database()
        result = db["users"].update_one(
            {"user_id": user_id},
            {"$set": {"password_hash": new_password_hash}},
        )
        if result.matched_count == 0:
            return False, "User account not found."
        return True, "Password updated successfully."
    except Exception as exc:
        return False, f"Database error while updating password: {exc}"


# ============================================================
# PATIENTS COLLECTION (Scoped per user_id)
# ============================================================

def upsert_patient(
    user_id: str,
    patient_id: str,
    patient_name: str,
    age: int,
    gender: str,
    phone: str = "",
    clinical_notes: str = "",
):
    """Create or update a patient record scoped to user_id."""
    try:
        db = get_database()
        now = datetime.now(timezone.utc)
        clean_pid = patient_id.strip()
        db["patients"].update_one(
            {"user_id": user_id, "patient_id": clean_pid},
            {
                "$set": {
                    "patient_name": patient_name.strip(),
                    "age": int(age),
                    "gender": gender.strip(),
                    "phone": phone.strip(),
                    "clinical_notes": clinical_notes.strip(),
                    "updated_at": now,
                },
                "$setOnInsert": {
                    "user_id": user_id,
                    "patient_id": clean_pid,
                    "created_at": now,
                },
            },
            upsert=True,
        )
        return True, "Patient record saved."
    except Exception as exc:
        return False, f"Database error while saving patient: {exc}"


def get_user_patients(user_id: str, search_query: str = ""):
    """Return all patients belonging to user_id, optionally filtered by ID or name."""
    try:
        db = get_database()
        query = {"user_id": user_id}
        if search_query.strip():
            regex = {"$regex": search_query.strip(), "$options": "i"}
            query["$or"] = [{"patient_id": regex}, {"patient_name": regex}]
        cursor = db["patients"].find(query, {"_id": 0}).sort("updated_at", DESCENDING)
        return list(cursor)
    except Exception:
        return []


def get_patient_by_id(user_id: str, patient_id: str):
    """Fetch a single patient record strictly scoped to user_id."""
    try:
        db = get_database()
        return db["patients"].find_one(
            {"user_id": user_id, "patient_id": patient_id.strip()},
            {"_id": 0},
        )
    except Exception:
        return None


# ============================================================
# PREDICTION HISTORY COLLECTION (Scoped per user_id)
# ============================================================

def save_prediction(
    user_id: str,
    patient_id: str,
    patient_name: str,
    age: int,
    gender: str,
    phone: str,
    scan_date: str,
    clinical_notes: str,
    predicted_class: str,
    confidence: float,
    class_probabilities: dict,
    mri_quality_score: int,
    mri_quality_label: str,
    image_path: str,
    gradcam_image_path: str,
    report_path: str = "",
    prediction_id: str = None,
):
    """Save a prediction record in MongoDB and return (success, doc_or_error)."""
    try:
        db = get_database()
        pred_id = prediction_id or str(uuid.uuid4())
        doc = {
            "prediction_id": pred_id,
            "user_id": user_id,
            "patient_id": patient_id.strip(),
            "patient_name": patient_name.strip(),
            "age": int(age),
            "gender": gender.strip(),
            "phone": phone.strip(),
            "scan_date": str(scan_date),
            "clinical_notes": clinical_notes.strip(),
            "predicted_class": predicted_class,
            "confidence": round(float(confidence), 2),
            "class_probabilities": {
                k: round(float(v), 6) for k, v in class_probabilities.items()
            },
            "mri_quality_score": int(mri_quality_score),
            "mri_quality_label": mri_quality_label,
            "image_path": image_path,
            "gradcam_image_path": gradcam_image_path,
            "report_path": report_path,
            "created_at": datetime.now(timezone.utc),
        }
        db["prediction_history"].insert_one(doc)
        doc.pop("_id", None)
        return True, doc
    except Exception as exc:
        return False, f"Database error while saving prediction: {exc}"


def update_prediction_report_path(user_id: str, prediction_id: str, report_path: str):
    """Attach generated PDF report path to a user's prediction record."""
    try:
        db = get_database()
        result = db["prediction_history"].update_one(
            {"prediction_id": prediction_id, "user_id": user_id},
            {"$set": {"report_path": report_path}},
        )
        return result.matched_count > 0
    except Exception:
        return False


def get_user_predictions(
    user_id: str,
    search_query: str = "",
    category_filter: str = "All",
):
    """Return prediction history strictly for user_id with optional search/filter."""
    try:
        db = get_database()
        query = {"user_id": user_id}
        if category_filter and category_filter != "All":
            query["predicted_class"] = category_filter
        if search_query.strip():
            regex = {"$regex": search_query.strip(), "$options": "i"}
            query["$or"] = [
                {"patient_id": regex},
                {"patient_name": regex},
                {"prediction_id": regex},
            ]
        cursor = (
            db["prediction_history"]
            .find(query, {"_id": 0})
            .sort("created_at", DESCENDING)
        )
        return list(cursor)
    except Exception:
        return []


def get_prediction_by_id(user_id: str, prediction_id: str):
    """Fetch a single prediction record strictly scoped to user_id."""
    try:
        db = get_database()
        return db["prediction_history"].find_one(
            {"prediction_id": prediction_id, "user_id": user_id},
            {"_id": 0},
        )
    except Exception:
        return None


def get_user_dashboard_stats(user_id: str):
    """Compute real-time dashboard statistics from MongoDB for user_id."""
    default_stats = {
        "total_scans": 0,
        "total_predictions": 0,
        "glioma": 0,
        "meningioma": 0,
        "pituitary": 0,
        "notumor": 0,
        "recent_predictions": [],
        "total_patients": 0,
    }
    try:
        db = get_database()
        col = db["prediction_history"]

        pipeline = [
            {"$match": {"user_id": user_id}},
            {"$group": {"_id": "$predicted_class", "count": {"$sum": 1}}},
        ]
        counts = {row["_id"]: row["count"] for row in col.aggregate(pipeline)}

        total = sum(counts.values())
        recent = list(
            col.find({"user_id": user_id}, {"_id": 0})
            .sort("created_at", DESCENDING)
            .limit(10)
        )
        total_patients = db["patients"].count_documents({"user_id": user_id})

        return {
            "total_scans": total,
            "total_predictions": total,
            "glioma": counts.get("glioma", 0),
            "meningioma": counts.get("meningioma", 0),
            "pituitary": counts.get("pituitary", 0),
            "notumor": counts.get("notumor", 0),
            "recent_predictions": recent,
            "total_patients": total_patients,
        }
    except Exception:
        return default_stats
