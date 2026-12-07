"""A user's own data: download it as JSON, or delete the account with everything in it."""
import json
from datetime import date

from conftest import create_user, login
from models import (
    AuthAttempt,
    CoachMessage,
    FoodLog,
    Goal,
    Product,
    Profile,
    Recommendation,
    Report,
    TrainerInvite,
    User,
    WeightLog,
    Workout,
    db,
)


def _fill(user_id: int, tag: str) -> None:
    """Give a user one row of most kinds of data, including a private food."""
    own = Product(name=f"{tag} granola", calories_per_100g=450, proteins=10, fats=15, carbs=60,
                  source="user", created_by_id=user_id)
    db.session.add(own)
    db.session.flush()
    db.session.add_all([
        FoodLog(user_id=user_id, product_id=own.id, portion_grams=80, date=date(2026, 12, 1)),
        Workout(user_id=user_id, type=f"{tag} run", duration_minutes=30, calories_burned=300),
        WeightLog(user_id=user_id, date=date(2026, 12, 1), weight_kg=79.5),
        CoachMessage(user_id=user_id, role="user", content=f"{tag} question"),
    ])
    db.session.commit()


def _pair(app):
    with app.app_context():
        trainer = create_user("coach@t.test", role="trainer")
        athlete = create_user("runner@a.test", trainer=trainer)
        other = create_user("other@a.test")
        _fill(athlete.id, "Mine")
        _fill(other.id, "Theirs")
        return trainer.id, athlete.id, other.id


# --- export --------------------------------------------------------------------------------

def test_export_downloads_the_users_own_data(app, client):
    _pair(app)
    login(client, "runner@a.test")
    resp = client.get("/account/export")
    assert resp.status_code == 200
    assert resp.headers["Content-Disposition"].startswith('attachment; filename="kolos-data-')
    assert resp.headers["Cache-Control"] == "no-store"
    data = json.loads(resp.get_data(as_text=True))

    assert data["account"]["email"] == "runner@a.test"
    assert data["account"]["trainer_email"] == "coach@t.test"
    assert data["profile"]["height"] == 180
    assert data["food_log"] == [{"date": "2026-12-01", "food": "Mine granola", "grams": 80.0}]
    assert [w["type"] for w in data["workouts"]] == ["Mine run"]
    assert [p["name"] for p in data["my_foods"]] == ["Mine granola"]
    assert data["coach_chat"][0]["content"] == "Mine question"
    assert "Theirs" not in resp.get_data(as_text=True)


def test_export_never_contains_secrets(app, client):
    _pair(app)
    login(client, "runner@a.test")
    text = client.get("/account/export").get_data(as_text=True)
    assert "password_hash" not in text
    assert "session_version" not in text
    assert "scrypt" not in text and "pbkdf2" not in text


def test_trainer_export_lists_clients(app, client):
    _pair(app)
    login(client, "coach@t.test")
    data = client.get("/account/export").get_json()
    assert data["clients"] == ["runner@a.test"]


def test_export_needs_sign_in(client):
    resp = client.get("/account/export")
    assert resp.status_code == 302 and "/login" in resp.headers["Location"]


# --- delete --------------------------------------------------------------------------------

def test_wrong_password_keeps_the_account(app, client):
    _, athlete_id, _ = _pair(app)
    login(client, "runner@a.test")
    resp = client.post("/account/delete", data={"password": "nope"})
    assert resp.status_code == 400
    assert "The password is incorrect." in resp.get_data(as_text=True)
    with app.app_context():
        assert db.session.get(User, athlete_id) is not None


def test_deleting_removes_everything_of_the_user_and_nothing_else(app, client):
    trainer_id, athlete_id, other_id = _pair(app)
    login(client, "coach@t.test")
    client.post(f"/trainer/client/{athlete_id}/recommend", data={"content": "Sleep eight hours"})
    client.post("/logout")
    login(client, "runner@a.test")

    resp = client.post("/account/delete", data={"password": "secret123"})
    assert resp.status_code == 302 and "/login" in resp.headers["Location"]
    assert resp.headers["Clear-Site-Data"] == '"cache", "storage"'

    with app.app_context():
        assert db.session.get(User, athlete_id) is None
        for model in (Profile, Goal, FoodLog, Workout, WeightLog, CoachMessage, Report):
            assert model.query.filter_by(user_id=athlete_id).count() == 0, model.__name__
        assert Product.query.filter_by(created_by_id=athlete_id).count() == 0
        assert Recommendation.query.count() == 0
        assert AuthAttempt.query.filter(AuthAttempt.key.contains("runner@a.test")).count() == 0
        # other people are untouched
        assert db.session.get(User, trainer_id) is not None
        assert FoodLog.query.filter_by(user_id=other_id).count() == 1
        assert Product.query.filter_by(created_by_id=other_id).count() == 1

    assert client.get("/dashboard").status_code == 302  # signed out
    assert login(client, "runner@a.test").status_code == 401  # and cannot sign in again


def test_deleting_a_trainer_unlinks_clients_and_keeps_their_advice(app, client):
    trainer_id, athlete_id, _ = _pair(app)
    login(client, "coach@t.test")
    client.post(f"/trainer/client/{athlete_id}/recommend", data={"content": "Sleep eight hours"})
    client.post("/trainer/invite")
    assert client.post("/account/delete", data={"password": "secret123"}).status_code == 302

    with app.app_context():
        assert db.session.get(User, trainer_id) is None
        athlete = db.session.get(User, athlete_id)
        assert athlete is not None and athlete.trainer_id is None
        assert TrainerInvite.query.count() == 0
        assert [r.content for r in Recommendation.query.all()] == ["Sleep eight hours"]


def test_deleting_is_rate_limited(app, client):
    _pair(app)
    login(client, "runner@a.test")
    for _ in range(5):
        client.post("/account/delete", data={"password": "nope"})
    resp = client.post("/account/delete", data={"password": "secret123"})
    assert resp.status_code == 400
    assert "Too many attempts" in resp.get_data(as_text=True)


def test_profile_and_trainer_pages_link_to_export_and_delete(app, client):
    _pair(app)
    login(client, "runner@a.test")
    page = client.get("/profile").get_data(as_text=True)
    assert "/account/export" in page and "/account/delete" in page
    client.post("/logout")
    login(client, "coach@t.test")
    page = client.get("/trainer").get_data(as_text=True)
    assert "/account/export" in page and "/account/delete" in page
