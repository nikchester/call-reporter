from call_reporter.transcribe import (
    Segment,
    format_ts,
    load_transcript,
    load_wav_16k_mono,
    save_transcript,
    transcript_text,
)


def test_format_ts():
    assert format_ts(0) == "00:00:00"
    assert format_ts(61.9) == "00:01:01"
    assert format_ts(3725) == "01:02:05"
    assert format_ts(-3) == "00:00:00"


def test_transcript_text_has_timestamps():
    segs = [Segment(0.0, 2.0, "Привет."), Segment(65.2, 70.0, "Начнём.")]
    assert transcript_text(segs) == "[00:00:00] Привет.\n[00:01:05] Начнём."


def test_load_wav_16k_mono(tmp_path):
    import wave

    import pytest

    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((16384).to_bytes(2, "little", signed=True) + (-32768).to_bytes(2, "little", signed=True))
    samples = load_wav_16k_mono(p)
    assert samples.dtype.name == "float32"
    assert samples.tolist() == [0.5, -1.0]

    bad = tmp_path / "b.wav"
    with wave.open(str(bad), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(b"\x00" * 8)
    with pytest.raises(ValueError):
        load_wav_16k_mono(bad)


def test_save_and_load_roundtrip(tmp_path):
    segs = [Segment(1.5, 3.0, "Решили выпустить релиз в пятницу.")]
    json_path, txt_path = save_transcript(segs, tmp_path / "out", {"source_file": "a.mp4"})
    loaded, meta = load_transcript(json_path)
    assert loaded == segs
    assert meta == {"source_file": "a.mp4"}
    assert "Решили" in txt_path.read_text(encoding="utf-8")
