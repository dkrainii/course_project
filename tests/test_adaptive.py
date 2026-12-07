from datetime import date, timedelta

from conftest import create_user, login
from models import FoodLog, Goal, Product, Profile, WeightLog, db
from nutrition import calculate_daily_targets, weekly_checkin


def _product_2000():
    """A 2000 kcal/100 g test product, so a 100 g portion is 2000 kcal."""
    p = Product(name="Test 2000", calories_per_100g=2000, proteins=0, fats=0, carbs=0)
    db.session.add(p)
    db.session.flush()
    return p


def _seed_history(user_id, days_logged=10, kcal_per_day=2000, start_kg=80.0, end_kg=79.0, span=10):
    today = date.today()
    product = _product_2000()
    for offset in range(1, days_logged + 1):
        db.session.add(FoodLog(user_id=user_id, date=today - timedelta(days=offset),
                               product_id=product.id, portion_grams=kcal_per_day / 20))
    db.session.add(WeightLog(user_id=user_id, date=today - timedelta(days=span), weight_kg=start_kg))
    db.session.add(WeightLog(user_id=user_id, date=today, weight_kg=end_kg))
    db.session.commit()


def _profile(uid):
    return Profile.query.filter_by(user_id=uid).one()


def _goal(uid):
    return Goal.query.filter_by(user_id=uid, status="active").first()


# --- weekly_checkin ---------------------------------------------------------------

def test_checkin_needs_logged_days_and_weigh_in_span(app):
    with app.app_context():
        uid = create_user("n@user.test").id
        _seed_history(uid, days_logged=6, span=5)
        c = weekly_checkin(uid, _profile(uid), _goal(uid))
        assert c["ready"] is False
        assert (c["days_logged"], c["weigh_ins"], c["weigh_in_span"]) == (6, 2, 5)


def test_checkin_real_tdee_and_suggested_target(app):
    with app.app_context():
        uid = create_user("t@user.test").id  # goal: weight loss
        # 2000 kcal/day while losing 1 kg in 10 days → 2000 + 7700/10 = 2770 kcal.
        _seed_history(uid)
        c = weekly_checkin(uid, _profile(uid), _goal(uid))
        assert c["ready"] is True
        assert (c["avg_intake"], c["weight_change"], c["real_tdee"]) == (2000, -1.0, 2770)
        assert c["suggested_target"] == 2270  # weight loss: −500


def test_checkin_ignores_todays_open_log(app):
    with app.app_context():
        uid = create_user("o@user.test").id
        _seed_history(uid)
        db.session.add(FoodLog(user_id=uid, date=date.today(),
                               product_id=Product.query.filter_by(name="Test 2000").one().id,
                               portion_grams=5))
        db.session.commit()
        assert weekly_checkin(uid, _profile(uid), _goal(uid))["avg_intake"] == 2000


# --- targets ------------------------------------------------------------------------

def test_override_replaces_calories_and_rescales_macros(app):
    with app.app_context():
        uid = create_user("m@user.test").id
        profile, goal = _profile(uid), _goal(uid)
        calculated = calculate_daily_targets(profile, goal)
        assert calculated["is_adaptive"] is False
        profile.calorie_target_override = 2000
        t = calculate_daily_targets(profile, goal)
        assert (t["calories"], t["calculated_calories"], t["is_adaptive"]) == (
            2000, calculated["calories"], True)
        assert (t["proteins"], t["fats"], t["carbs"]) == (150.0, 55.6, 225.0)  # 30/25/45 %


def test_apply_and_reset_adaptive_target(app, client):
    with app.app_context():
        uid = create_user("a@user.test").id
    login(client, "a@user.test")
    assert client.post("/targets/adaptive").status_code == 302
    with app.app_context():
        assert _profile(uid).calorie_target_override is None  # not enough data yet
        _seed_history(uid)

    # The form never sends a number; the server recomputes it.
    client.post("/targets/adaptive", data={"calories": "900"})
    with app.app_context():
        assert _profile(uid).calorie_target_override == 2270
    html = client.get("/dashboard").get_data(as_text=True)
    assert "Weekly check-in" in html and "Adaptive target on" in html

    client.post("/targets/adaptive", data={"action": "reset"})
    with app.app_context():
        assert _profile(uid).calorie_target_override is None


def test_changing_goal_type_clears_override(app, client):
    with app.app_context():
        uid = create_user("g@user.test").id
        _profile(uid).calorie_target_override = 2100
        db.session.commit()
    login(client, "g@user.test")
    client.post("/profile", data={"weight": "80", "goal_type": "weight_loss", "target_weight": "74",
                                  "activity_level": "moderate"})
    with app.app_context():
        assert _profile(uid).calorie_target_override == 2100  # same goal type: kept
    client.post("/profile", data={"weight": "80", "goal_type": "muscle_gain", "target_weight": "85",
                                  "activity_level": "moderate"})
    with app.app_context():
        assert _profile(uid).calorie_target_override is None



# --- check-in with a trainer --------------------------------------------------------

def test_with_a_trainer_the_athlete_cannot_change_the_target(app, client):
    with app.app_context():
        trainer = create_user("tr@coach.test", role="trainer")
        uid = create_user("ath@user.test", trainer=trainer).id
        _seed_history(uid)
    login(client, "ath@user.test")
    client.post("/targets/adaptive")
    with app.app_context():
        assert _profile(uid).calorie_target_override is None
    assert "Weekly check-in" not in client.get("/dashboard").get_data(as_text=True)


def test_trainer_applies_and_resets_the_target_and_the_athlete_is_told(app, client):
    from models import Recommendation

    with app.app_context():
        trainer = create_user("tr@coach.test", role="trainer")
        uid = create_user("ath@user.test", trainer=trainer).id
        _seed_history(uid)
    login(client, "tr@coach.test")
    page = client.get(f"/trainer/client/{uid}").get_data(as_text=True)
    assert "Weekly check-in" in page and "Apply 2270 kcal" in page

    client.post(f"/trainer/client/{uid}/target", data={"calories": "900"})  # the number is recomputed
    with app.app_context():
        assert _profile(uid).calorie_target_override == 2270
        notes = [r.content for r in Recommendation.query.all()]
        assert any("2270" in n for n in notes)

    client.post(f"/trainer/client/{uid}/target", data={"action": "reset"})
    with app.app_context():
        assert _profile(uid).calorie_target_override is None
        assert Recommendation.query.count() == 2
    client.post("/logout")

    login(client, "ath@user.test")
    assert "2270 kcal from your weekly check-in" in client.get("/dashboard").get_data(as_text=True)


def test_inconsistent_data_offer_no_target(app, client):
    with app.app_context():
        trainer = create_user("tr@coach.test", role="trainer")
        uid = create_user("ath@user.test", trainer=trainer).id
        # 1500 kcal a day while gaining 2 kg in 10 days: no body works like that.
        _seed_history(uid, kcal_per_day=1500, start_kg=80.0, end_kg=82.0)
        c = weekly_checkin(uid, _profile(uid), _goal(uid))
        assert c["ready"] is True and c["plausible"] is False and c["suggested_target"] is None
    login(client, "tr@coach.test")
    assert "The data disagree" in client.get(f"/trainer/client/{uid}").get_data(as_text=True)
    client.post(f"/trainer/client/{uid}/target")
    with app.app_context():
        assert _profile(uid).calorie_target_override is None
