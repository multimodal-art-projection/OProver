from server.settings import BASE_DIR, Settings


def test_default_repl_paths_match_setup_layout() -> None:
    settings = Settings(_env_file=None)

    assert settings.repl_path == BASE_DIR / "repl/.lake/build/bin/repl"
    assert settings.project_dir == BASE_DIR / "mathlib4"
