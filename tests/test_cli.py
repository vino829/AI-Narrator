import shutil
from unittest.mock import patch

import pytest

from ai_narrator.cli import build_parser, main


class TestParsing:
    def parse(self, *argv):
        return build_parser().parse_args(list(argv))

    def test_generate_args(self):
        args = self.parse("generate", "-p", "proj", "-c", "ch01.json", "-f", "segments", "--force")
        assert args.command == "generate" and args.project == "proj"
        assert args.chapter == ["ch01.json"] and args.format == "segments" and args.force is True
        assert args.all is False and args.dry_run is False

    def test_generate_multiple_chapters_and_all(self):
        assert self.parse("generate", "-p", "x", "-c", "a.json", "b.json").chapter == ["a.json", "b.json"]
        assert self.parse("generate", "-p", "x", "--all").all is True
        with pytest.raises(SystemExit):
            self.parse("generate", "-p", "x", "-c", "a.json", "--all")

    def test_generate_seed_and_dry_run(self):
        args = self.parse("generate", "-p", "x", "-c", "ch01.json", "--seed", "42", "--dry-run")
        assert args.seed == 42 and args.dry_run is True
        assert self.parse("generate", "-p", "x", "-c", "ch01.json").seed is None

    def test_migrate_args(self):
        args = self.parse("migrate", "-p", "x", "-c", "ch01.json")
        assert args.command == "migrate" and args.apply is False and args.ignore_mtime is False
        args = self.parse("migrate", "-p", "x", "-c", "ch01.json", "--apply", "--ignore-mtime")
        assert args.apply is True and args.ignore_mtime is True

    def test_mark_paragraphs_args(self):
        args = self.parse("mark-paragraphs", "-p", "x", "-c", "ch01.json")
        assert args.command == "mark-paragraphs" and args.raw is None and args.apply is False
        args = self.parse("mark-paragraphs", "-p", "x", "-c", "ch01.json", "--raw", "a.md", "--apply")
        assert args.raw == "a.md" and args.apply is True

    def test_seed_args(self):
        args = self.parse("seed", "-p", "proj", "-n", "5", "--select")
        assert args.command == "seed" and args.project == "proj" and args.candidates == 5 and args.select is True
        assert self.parse("seed", "-p", "proj").candidates is None

    def test_test_args(self):
        args = self.parse("test", "-t", "你好", "-d", "年輕女性", "-r", "ref.wav", "-o", "out.wav")
        assert (args.text, args.voice_desc, args.reference, args.output) == ("你好", "年輕女性", "ref.wav", "out.wav")

    @pytest.mark.parametrize(
        "argv",
        [
            [],
            ["generate"],
            ["generate", "-p", "x"],
            ["generate", "-p", "x", "-c", "ch01.json", "-f", "mp3"],
        ],
    )
    def test_invalid_args_fail(self, argv):
        with pytest.raises(SystemExit):
            self.parse(*argv)


@pytest.fixture
def workspace(tmp_workspace, tmp_path_factory):
    """A workspace directory holding tmp_workspace as project 'demo'."""
    ws = tmp_path_factory.mktemp("ws")
    shutil.copytree(tmp_workspace, ws / "demo", ignore=shutil.ignore_patterns("config.yaml", "output"))
    (ws / "demo" / "output").mkdir()
    return ws


def cli(ws, *argv):
    main(["--workspace", str(ws), *argv])


class TestCommands:
    def test_init_creates_project(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)  # no config.yaml here -> defaults
        cli(tmp_path, "init", "新作品")
        proj = tmp_path / "新作品"
        assert (proj / "voices" / "voices.json").is_file()
        assert (proj / "input" / "ch01.json").is_file()
        assert (proj / "output").is_dir()

    def test_init_refuses_existing(self, workspace, capsys):
        with pytest.raises(SystemExit):
            cli(workspace, "init", "demo")
        assert "already exists" in capsys.readouterr().err

    def test_unknown_project(self, workspace, capsys):
        with pytest.raises(SystemExit):
            cli(workspace, "generate", "-p", "nope", "-c", "x.json", "--dry-run")
        assert "not found" in capsys.readouterr().err

    def test_dry_run_does_not_load_model(self, workspace, capsys):
        with patch("ai_narrator.model.load_model") as load:
            cli(workspace, "generate", "-p", "demo", "-c", "test_input.json", "--dry-run")
        load.assert_not_called()
        out = capsys.readouterr().out
        assert "需生成       : 4" in out and "Dry run" in out

    def test_batch_loads_model_once(self, workspace, fake_model):
        shutil.copy(workspace / "demo" / "input" / "test_input.json", workspace / "demo" / "input" / "ch02.json")
        with patch("ai_narrator.model.load_model", return_value=fake_model) as load:
            cli(workspace, "generate", "-p", "demo", "--all")
        load.assert_called_once()
        assert (workspace / "demo" / "output" / "ch02" / "manifest.json").is_file()
        assert (workspace / "demo" / "output" / "test_input" / "manifest.json").is_file()
        assert fake_model.generate.call_count == 8

    def test_missing_chapter_file(self, workspace, capsys):
        with pytest.raises(SystemExit):
            cli(workspace, "generate", "-p", "demo", "-c", "missing.json", "--dry-run")
        assert "chapter not found" in capsys.readouterr().err

    def test_schema_export(self, tmp_path):
        cli(tmp_path, "schema", "-o", str(tmp_path / "schemas"))
        assert sorted(p.name for p in (tmp_path / "schemas").iterdir()) == [
            "chapter.schema.json",
            "config.schema.json",
            "voices.schema.json",
        ]
