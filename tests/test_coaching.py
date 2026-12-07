"""Trainer ↔ athlete ↔ Zernia: advice reaches the athlete, its status reaches the trainer,
the coach builds on it, and the trainer's roster flags athletes who need a look."""
from datetime import date, timedelta

from coach_agent import chat_system_prompt, system_prompt, trainer_advice
from conftest import create_user, login
from models import FoodLog, Product, Recommendation, db


def _pair(app):
    with app.app_context():
        trainer = create_user("coach@t.test", role="trainer")
        athlete = create_user("runner@a.test", trainer=trainer)
        return trainer.id, athlete.id


def _send(client, athlete_id, text):
    login(client, "coach@t.test")
    client.post(f"/trainer/client/{athlete_id}/recommend", data={"content": text})
    client.post("/logout")


def test_trainer_advice_reaches_the_athlete_at_once(app, client):
    _, athlete_id = _pair(app)
    _send(client, athlete_id, "Add a portion of vegetables to lunch")
    login(client, "runner@a.test")
    html = client.get("/dashboard").get_data(as_text=True)
    assert "Add a portion of vegetables to lunch" in html
    assert "New advice from your trainer" in html
    assert "data-advice-unread" in html


def test_reading_and_finishing_advice_shows_up_for_the_trainer(app, client):
    _, athlete_id = _pair(app)
    _send(client, athlete_id, "Drink a glass of water with every meal")
    login(client, "runner@a.test")
    assert client.post("/recommendations/read").get_json() == {"ok": True, "read": 1}
    with app.app_context():
        rec = Recommendation.query.one()
        assert rec.status == "read"
        rec_id = rec.id
    html = client.get("/dashboard").get_data(as_text=True)
    assert "New advice from your trainer" not in html

    client.post(f"/recommendation/{rec_id}/done")
    with app.app_context():
        assert db.session.get(Recommendation, rec_id).status == "done"
    html = client.get("/dashboard").get_data(as_text=True)
    assert "Done: 1 piece of advice" in html
    client.post("/logout")

    login(client, "coach@t.test")
    page = client.get(f"/trainer/client/{athlete_id}").get_data(as_text=True)
    assert "Drink a glass of water with every meal" in page and ">Done<" in page
    assert "Awaiting approval" not in page


def test_athlete_cannot_finish_someone_elses_advice(app, client):
    _, athlete_id = _pair(app)
    _send(client, athlete_id, "Private advice")
    with app.app_context():
        create_user("other@a.test")
        rec_id = Recommendation.query.one().id
    login(client, "other@a.test")
    client.post(f"/recommendation/{rec_id}/done")
    with app.app_context():
        assert db.session.get(Recommendation, rec_id).status == "sent"


def test_zernia_builds_on_open_trainer_advice_only(app, client):
    _, athlete_id = _pair(app)
    _send(client, athlete_id, "Eat oats for breakfast")
    _send(client, athlete_id, "Stop snacking after 21:00")
    with app.app_context():
        done = Recommendation.query.filter_by(content="Stop snacking after 21:00").one()
        done.status = "done"
        db.session.commit()
        advice = trainer_advice(athlete_id)
    assert advice == ["Eat oats for breakfast"]
    for prompt in (system_prompt("en", advice), chat_system_prompt("uk", advice)):
        assert "- Eat oats for breakfast" in prompt and "do not contradict it" in prompt
    assert "trainer" not in system_prompt("en").split("You analyze")[0].lower()


def test_roster_puts_athletes_who_need_a_look_first(app, client):
    with app.app_context():
        trainer = create_user("coach@t.test", role="trainer")
        quiet = create_user("a-quiet@a.test", trainer=trainer)        # never logged food
        busy = create_user("b-busy@a.test", trainer=trainer)
        product = Product.query.first()
        for back in range(1, 4):  # a big eater: well above any target
            db.session.add(FoodLog(user_id=busy.id, date=date.today() - timedelta(days=back),
                                   product_id=product.id, portion_grams=2000))
        db.session.add(FoodLog(user_id=busy.id, date=date.today(), product_id=product.id, portion_grams=2000))
        db.session.commit()
        del quiet
    login(client, "coach@t.test")
    html = client.get("/trainer").get_data(as_text=True)
    assert "No food logged yet" in html
    assert html.index("a-quiet@a.test") < html.index("b-busy@a.test")
    assert "Need attention" in html
