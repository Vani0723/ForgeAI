"""Security tests for the web UI layer: auth, lockout, isolation, upload sanitising."""
import json

import pytest

from forge import auth, workspace


@pytest.fixture()
def tmp_data(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DATA_DIR", tmp_path)
    monkeypatch.setattr(auth, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr(workspace, "DATA_DIR", tmp_path)
    return tmp_path


def test_password_is_hashed_never_stored(tmp_data):
    auth.create_user("alice", "correct horse 42")
    raw = (tmp_data / "users.json").read_text()
    assert "correct horse 42" not in raw
    assert auth.authenticate("alice", "correct horse 42")["username"] == "alice"


def test_wrong_password_and_unknown_user_give_same_error(tmp_data):
    auth.create_user("alice", "correct horse 42")
    with pytest.raises(auth.AuthError) as a:
        auth.authenticate("alice", "nope nope 1")
    with pytest.raises(auth.AuthError) as b:
        auth.authenticate("mallory", "nope nope 1")
    assert str(a.value) == str(b.value)


def test_lockout_after_repeated_failures(tmp_data):
    auth.create_user("bob", "s3cure password")
    for _ in range(auth.MAX_FAILS):
        with pytest.raises(auth.AuthError):
            auth.authenticate("bob", "guess guess 1")
    with pytest.raises(auth.AuthError, match="Too many"):
        auth.authenticate("bob", "s3cure password")  # even the right password is blocked while locked


def test_weak_passwords_and_bad_usernames_rejected(tmp_data):
    with pytest.raises(auth.AuthError):
        auth.create_user("carol", "short1")
    with pytest.raises(auth.AuthError):
        auth.create_user("../etc", "long enough 123")


def test_signup_needs_invite_code(tmp_data, monkeypatch):
    monkeypatch.delenv("FORGE_INVITE_CODE", raising=False)
    with pytest.raises(auth.AuthError, match="closed"):
        auth.signup("dave", "long enough 123", "x")
    monkeypatch.setenv("FORGE_INVITE_CODE", "letmein")
    with pytest.raises(auth.AuthError, match="invite"):
        auth.signup("dave", "long enough 123", "wrong")
    assert auth.signup("dave", "long enough 123", "letmein")["username"] == "dave"


def test_upload_names_cannot_escape(tmp_data):
    assert workspace.safe_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert workspace.safe_filename("..\\..\\win.ini.txt") == "win.ini.txt"
    assert workspace.check_upload("evil.exe", 10) is not None
    assert workspace.check_upload("big.pdf", 50 * 1024 * 1024) is not None
    assert workspace.check_upload("ok.pdf", 1000) is None


def test_workspaces_are_isolated(tmp_data):
    a, b = workspace.Workspace("alice"), workspace.Workspace("bob")
    run = a.run_dir("my agent")
    run.mkdir(parents=True)
    (run / "agent.yaml").write_text("x")
    assert run in a.my_runs() and not b.my_runs()
    assert a.can_read(run) and not b.can_read(run)
    assert a.run_dir("../../bob/runs/x").parent == (tmp_data / "workspaces" / "alice" / "runs").resolve()


def test_chat_history_roundtrip_and_id_validation(tmp_data):
    ws = workspace.Workspace("alice")
    sid = ws.new_chat(tmp_data / "runs" / "x")
    chat = ws.load_chat(sid)
    chat["messages"].append({"role": "user", "content": "hi"})
    ws.save_chat(sid, chat)
    assert ws.chats()[0][1]["messages"][0]["content"] == "hi"
    with pytest.raises(ValueError):
        ws.save_chat("../../evil", {})


def test_guest_purge_keeps_activity_for_quota(tmp_data):
    ws = workspace.Workspace("guest_abc123")
    ws.log("build", agent="x")
    (ws.run_dir("x")).mkdir(parents=True)
    workspace.purge_guest("guest_abc123")
    assert not (ws.root / "runs").exists()
    assert (ws.root / "activity.jsonl").exists()      # shared build cap cannot be reset by logging out
    workspace.purge_guest("alice")                      # never touches registered users
