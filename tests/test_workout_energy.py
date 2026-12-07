from datetime import date

from conftest import create_user, login
from llm_providers import Reply, ToolCall
from models import WeightLog, db
from workout_energy import estimate_workout, kcal_for, match_activity


class _FakeConvo:
    def __init__(self, reply):
        self.reply = reply

    def send(self):
        return self.reply


class _FakeProvider:
    engine = "fake"

    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def start(self, system, user_text, tools, history=None):
        self.calls += 1
        assert tools and tools[0]["name"] == "submit_met"
        return _FakeConvo(self.reply)


def test_workout_types_match_in_english_and_ukrainian():
    assert match_activity("Running") == "running"
    assert match_activity("Ранкова пробіжка") == "running"
    assert match_activity("Біг") == "running"
    assert match_activity("Силове тренування") == "strength training"
    assert match_activity("Кросфіт") == "HIIT / circuit training"
    assert match_activity("Плавання в басейні") == "swimming"
    assert match_activity("Jump rope") == "jump rope"
    assert match_activity("Шахи") is None


def test_kcal_is_met_times_weight_times_hours():
    assert kcal_for(9.8, 70, 30) == 343
    est = estimate_workout("Running", 30, "moderate", 70)
    assert (est.kcal, est.met, est.source) == (343, 9.8, "table")
    assert estimate_workout("Running", 30, "vigorous", 70).kcal > est.kcal > estimate_workout("Running", 30, "light", 70).kcal


def test_unknown_workout_without_ai_falls_back_to_a_general_activity():
    est = estimate_workout("Шахи", 60, "light", None)
    assert est.source == "general" and est.weight_kg == 70.0 and est.kcal == round(3.5 * 70)


def test_unknown_workout_asks_the_ai_for_a_met_value_and_clamps_it():
    provider = _FakeProvider(Reply(tool_calls=[ToolCall(id="1", name="submit_met", args={"met": 40, "activity": "chess"})]))
    est = estimate_workout("Шахи", 60, "moderate", 80, provider=provider)
    assert provider.calls == 1 and est.source == "ai" and est.met == 16.0 and est.activity == "chess"

    known = _FakeProvider(Reply())
    estimate_workout("Yoga", 60, "moderate", 80, provider=known)
    assert known.calls == 0  # the table answers first, no AI call


def test_estimate_endpoint_uses_the_latest_weigh_in(app, client):
    with app.app_context():
        user = create_user("w@user.test")  # profile weight 80 kg
        uid = user.id
    login(client, "w@user.test")
    r = client.post("/api/workout/estimate", json={"type": "Біг", "duration_minutes": 30, "intensity": "moderate"})
    assert r.status_code == 200 and r.get_json()["kcal"] == round(9.8 * 80 * 0.5)
    assert "MET" in r.get_json()["note"]

    with app.app_context():
        db.session.add(WeightLog(user_id=uid, date=date.today(), weight_kg=90))
        db.session.commit()
    r = client.post("/api/workout/estimate", json={"type": "Біг", "duration_minutes": 30})
    assert r.get_json()["kcal"] == round(9.8 * 90 * 0.5)

    assert client.post("/api/workout/estimate", json={"type": "Біг"}).status_code == 400
