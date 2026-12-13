

def test_static_files_resolve_inside_the_two_public_directories():
    from voice_ai.server import resolve_static

    assert resolve_static("/").name == "index.html"
    assert resolve_static("/app.js").name == "app.js"
    assert resolve_static("/fixtures/demo-weather.wav").suffix == ".wav"
    assert resolve_static("/../voice_ai/server.py") is None
    assert resolve_static("/nope.txt") is None


def test_optional_vosk_backend_fails_loudly_when_the_extra_is_missing():
    import pytest

    from voice_ai import backends

    if backends.vosk_available():
        pytest.skip("vosk is installed here, so the missing-dependency path cannot be tested")
    with pytest.raises(backends.BackendUnavailable) as error:
        backends.VoskRecognizer("model")
    assert "pip install" in str(error.value)
