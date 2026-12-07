"""A user's own data: export as JSON (right of access) and full deletion (right to erasure).

Kolos stores health data (weight, food, workouts, notes), so both are available from the profile.
"""
from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import or_

from models import (
    AuthAttempt,
    CoachMessage,
    CoachReport,
    FavoriteProduct,
    FoodLog,
    Goal,
    Product,
    Profile,
    Recommendation,
    Report,
    TrainerInvite,
    User,
    WaterLog,
    WeightLog,
    Workout,
    db,
)

EXPORT_FORMAT = 1
# Never exported: secrets and internal bookkeeping.
PRIVATE_COLUMNS = {"password_hash", "session_version"}


def _value(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def _row(obj, skip=("id", "user_id")) -> dict:
    return {
        column.name: _value(getattr(obj, column.key))
        for column in obj.__table__.columns
        if column.name not in skip and column.name not in PRIVATE_COLUMNS
    }


def _rows(model, user_id: int, order_by) -> list[dict]:
    return [_row(r) for r in model.query.filter_by(user_id=user_id).order_by(order_by).all()]


def export_user_data(user: User) -> dict:
    """Everything stored about the user, in plain JSON-friendly values."""
    profile = Profile.query.filter_by(user_id=user.id).first()
    trainer = db.session.get(User, user.trainer_id) if user.trainer_id else None
    data = {
        "format": EXPORT_FORMAT,
        "exported_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "account": _row(user, skip=("id", "trainer_id")) | {"trainer_email": trainer.email if trainer else None},
        "profile": _row(profile, skip=("id", "user_id")) if profile else None,
        "goals": _rows(Goal, user.id, Goal.start_date),
        "food_log": [
            {
                "date": _value(entry.date),
                "food": entry.product.local_name if entry.product else None,
                "grams": _value(entry.portion_grams),
            }
            for entry in FoodLog.query.filter_by(user_id=user.id).order_by(FoodLog.date, FoodLog.id).all()
        ],
        "workouts": _rows(Workout, user.id, Workout.created_at),
        "weight_log": _rows(WeightLog, user.id, WeightLog.date),
        "water_log": _rows(WaterLog, user.id, WaterLog.date),
        "favorite_foods": [
            f.product.local_name for f in FavoriteProduct.query.filter_by(user_id=user.id).all() if f.product
        ],
        "my_foods": [
            _row(p, skip=("id", "created_by_id"))
            for p in Product.query.filter_by(created_by_id=user.id).order_by(Product.id).all()
        ],
        "trainer_advice": [
            {"sent_at": _value(r.sent_at), "text": r.content, "status": r.status}
            for r in Recommendation.query.join(Report).filter(Report.user_id == user.id)
            .order_by(Recommendation.id).all()
            if not r.is_ai_draft
        ],
        "coach_chat": _rows(CoachMessage, user.id, CoachMessage.created_at),
        "coach_reports": _rows(CoachReport, user.id, CoachReport.created_at),
    }
    if user.role == "trainer":
        data["clients"] = [c.email for c in User.query.filter_by(trainer_id=user.id).order_by(User.email).all()]
    return data


def delete_user_data(user: User) -> None:
    """Remove the user and every row that belongs to them. The caller commits.

    Trainer advice lives in the athlete's reports, so deleting a trainer keeps the advice their former
    clients received and only unlinks those clients.
    """
    uid = user.id
    for model in (FoodLog, FavoriteProduct, Workout, WeightLog, WaterLog, Goal, CoachMessage, CoachReport):
        model.query.filter_by(user_id=uid).delete(synchronize_session=False)

    for report in Report.query.filter_by(user_id=uid).all():
        Recommendation.query.filter_by(report_id=report.id).delete(synchronize_session=False)
        db.session.delete(report)

    # Their own foods are private to them; ORM deletes also remove the foods' micronutrient rows.
    for product in Product.query.filter_by(created_by_id=uid).all():
        db.session.delete(product)

    TrainerInvite.query.filter_by(trainer_id=uid).delete(synchronize_session=False)
    TrainerInvite.query.filter_by(used_by_id=uid).update({"used_by_id": None}, synchronize_session=False)
    User.query.filter_by(trainer_id=uid).update({"trainer_id": None}, synchronize_session=False)

    # Rate-limit records keyed by the email address or the user id.
    AuthAttempt.query.filter(
        or_(
            AuthAttempt.key.endswith(f":{user.email}", autoescape=True),
            AuthAttempt.key.contains(f":{user.email}:", autoescape=True),
            AuthAttempt.key.in_([f"{kind}:{uid}" for kind in ("password", "photo", "confirm", "delete")]),
        )
    ).delete(synchronize_session=False)

    Profile.query.filter_by(user_id=uid).delete(synchronize_session=False)
    db.session.flush()
    db.session.delete(user)
