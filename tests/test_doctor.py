from video_transcription_agent.doctor import environment_report


def test_doctor_reports_torch_torchaudio_compatibility(monkeypatch):
    import video_transcription_agent.doctor as doctor

    class FakeModule:
        __version__ = "2.10.0+cpu"

    monkeypatch.setattr(doctor.importlib.util, "find_spec", lambda _name: True)
    monkeypatch.setattr(doctor.importlib, "import_module", lambda _name: FakeModule())
    monkeypatch.setattr(doctor.shutil, "which", lambda name: f"/usr/bin/{name}")
    report = environment_report()
    assert report["checks"]["torch_torchaudio_compatibility"]["compatible_major_minor"] is True


def test_doctor_does_not_require_torchaudio_for_pipeline(monkeypatch):
    import video_transcription_agent.doctor as doctor

    def fake_find_spec(name):
        return None if name == "torchaudio" else True

    class FakeModule:
        __version__ = "2.10.0"

    monkeypatch.setattr(doctor.importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(doctor.importlib, "import_module", lambda _name: FakeModule())
    monkeypatch.setattr(doctor.shutil, "which", lambda name: f"/usr/bin/{name}")
    report = doctor.environment_report()
    assert report["ready_for_full_pipeline"] is True
    assert report["checks"]["torchaudio"]["available"] is False


def test_doctor_requires_onnxruntime_for_full_pipeline(monkeypatch):
    import video_transcription_agent.doctor as doctor

    def fake_find_spec(name):
        return None if name == "onnxruntime" else True

    class FakeModule:
        __version__ = "2.10.0"

    monkeypatch.setattr(doctor.importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(doctor.importlib, "import_module", lambda _name: FakeModule())
    monkeypatch.setattr(doctor.shutil, "which", lambda name: f"/usr/bin/{name}")
    report = environment_report()

    assert report["ready_for_full_pipeline"] is False
    assert report["checks"]["onnxruntime"]["available"] is False
