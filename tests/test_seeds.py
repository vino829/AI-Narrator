import json

from ai_narrator.config import Config, SeedSettings
from ai_narrator.seeds import audition_text, generate_candidates

from conftest import TEST_CONFIG


def test_audition_text_priority():
    cfg = Config(seed=SeedSettings(narrator_audition_text="N", dialogue_audition_text="D"))
    assert audition_text("narrator", {}, cfg) == "N"
    assert audition_text("角色A", {}, cfg) == "D"
    assert audition_text("角色A", {"audition_text": "own"}, cfg) == "own"


def test_generate_candidates_for_roles_without_seed(fake_model, tmp_workspace):
    voices_path = tmp_workspace / "voices" / "voices.json"
    voices = json.loads(voices_path.read_text(encoding="utf-8"))
    voices["角色A"]["audition_text"] = "角色A的試聽。"
    voices_path.write_text(json.dumps(voices, ensure_ascii=False), encoding="utf-8")

    written = generate_candidates(fake_model, voices_path, tmp_workspace / "voices", TEST_CONFIG, num_candidates=2)
    assert [p.name for p in written] == ["角色A_candidate_0.wav", "角色A_candidate_1.wav"]
    kw = fake_model.generate.call_args.kwargs
    assert kw == {"text": "(年輕女性)角色A的試聽。", "cfg_value": 2.0, "inference_timesteps": 10}


def test_generate_candidates_nothing_to_do(fake_model, tmp_workspace):
    voices_path = tmp_workspace / "voices" / "voices.json"
    voices = json.loads(voices_path.read_text(encoding="utf-8"))
    voices["角色A"]["seed_audio"] = "voices/narrator.wav"
    voices_path.write_text(json.dumps(voices, ensure_ascii=False), encoding="utf-8")
    assert generate_candidates(fake_model, voices_path, tmp_workspace / "voices", TEST_CONFIG) == []
    assert fake_model.generate.call_count == 0


def test_candidates_reproducible_with_seed(fake_model, tmp_workspace, monkeypatch):
    seeds = []
    monkeypatch.setattr("ai_narrator.seeds.set_seed", seeds.append)
    voices_path = tmp_workspace / "voices" / "voices.json"
    generate_candidates(fake_model, voices_path, tmp_workspace / "voices", TEST_CONFIG, num_candidates=3, seed=100)
    assert seeds == [100, 101, 102]
    seeds.clear()
    generate_candidates(fake_model, voices_path, tmp_workspace / "voices", TEST_CONFIG, num_candidates=2)
    assert seeds == []
