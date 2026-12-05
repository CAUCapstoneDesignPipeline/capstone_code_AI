import os

from experiments import env


def test_parse_reads_plain_quoted_and_commented_values():
    text = 'A="x y" # 설명\nB=v   # 설명\nexport C=1\nD=\n#E=2\n\nF=\'q\''
    assert env.parse(text) == {"A": "x y", "B": "v", "C": "1", "F": "q"}


def test_shared_file_wins_over_repo_env_and_existing_environment_wins_over_both(tmp_path, monkeypatch):
    repo = tmp_path / "work" / "ai"
    repo.mkdir(parents=True)
    (tmp_path / env.SHARED_NAME).write_text("OPENAI_API_KEY=shared\nGEMINI_API_KEY=shared\nANTHROPIC_API_KEY=\n", encoding="utf-8")
    (repo / ".env").write_text("OPENAI_API_KEY=local\nANTHROPIC_API_KEY=local\n", encoding="utf-8")
    monkeypatch.delenv(env.FILE_ENV, raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "already")

    loaded = env.load_env(repo)

    assert os.environ["OPENAI_API_KEY"] == "shared"
    assert os.environ["ANTHROPIC_API_KEY"] == "local"       # 공용 파일의 빈 값은 없는 것으로 본다
    assert os.environ["GEMINI_API_KEY"] == "already"
    assert loaded[str(tmp_path / env.SHARED_NAME)] == ["OPENAI_API_KEY"]


def test_models_and_effort_fall_back_to_defaults(monkeypatch):
    monkeypatch.delenv("EXPERIMENT_GOOGLE_MODEL", raising=False)
    monkeypatch.delenv("EXPERIMENT_LLM_EFFORT", raising=False)
    monkeypatch.setenv("EXPERIMENT_OPENAI_MODEL", "other")
    assert (env.model_for("google"), env.model_for("openai"), env.effort()) == ("gemini-4-neon", "other", "medium")
