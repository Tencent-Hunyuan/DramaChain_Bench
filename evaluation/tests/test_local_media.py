import os
import subprocess

import pytest

from dramachain import mediaref
from dramachain.agents.tools import media
from dramachain.contract import Sample
from dramachain.llm import gateway

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_video(path):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "testsrc2=size=320x180:rate=12", "-t", "2", "-pix_fmt", "yuv420p", path],
                   check=True)


@pytest.mark.skipif(not __import__("shutil").which("ffmpeg"), reason="needs ffmpeg")
def test_download_accepts_local_path_and_file_url(tmp_path):
    src = tmp_path / "clip.mp4"
    _make_video(str(src))
    for ref in (str(src), f"file://{src}"):
        got = media._download(ref, str(tmp_path / "cache"))
        assert got and os.path.isfile(got) and os.path.getsize(got) == os.path.getsize(src)


@pytest.mark.skipif(not __import__("shutil").which("ffmpeg"), reason="needs ffmpeg")
def test_prepare_sample_media_with_local_video(tmp_path, monkeypatch):
    monkeypatch.setenv("DRAMACHAIN_CACHE_DIR", str(tmp_path / "cache"))
    src = tmp_path / "clip.mp4"
    _make_video(str(src))
    s = Sample(prompt_id="local_demo", stage="video", paradigm="fflf2v", shot_scope="single",
               prompt="demo", video_res_url=str(src), meta_info={"drama_id": "demo"})
    ctx = media.prepare_sample_media(s)
    assert ctx.available
    assert os.path.abspath(ctx.work_dir).startswith(str(tmp_path / "cache"))


def _png(path, color):
    from PIL import Image
    Image.new("RGB", (32, 24), color).save(path)
    return str(path)


def test_media_cache_tells_apart_samples_that_share_a_prompt_id(tmp_path, monkeypatch):
    monkeypatch.setenv("DRAMACHAIN_CACHE_DIR", str(tmp_path / "cache"))
    red, blue = _png(tmp_path / "red.png", (200, 0, 0)), _png(tmp_path / "blue.png", (0, 0, 200))
    samples = [Sample(prompt_id="shared", stage="image", video_model="gen-a", reference_urls=[red]),
               Sample(prompt_id="shared", stage="image", video_model="gen-b", reference_urls=[blue]),
               Sample(prompt_id="shared", stage="image", video_model="gen-c", reference_urls=[red])]
    ctxs = [media.prepare_sample_media(s) for s in samples]
    assert len({id(c) for c in ctxs}) == 3
    assert len({c.work_dir for c in ctxs}) == 3
    with open(ctxs[0].image_paths[0], "rb") as a, open(ctxs[1].image_paths[0], "rb") as b:
        assert a.read() != b.read()               # 第二条拿到的是自己的图，不是第一条的
    assert media.prepare_sample_media(samples[0]) is ctxs[0]


def test_media_cache_is_bounded_and_released(tmp_path, monkeypatch):
    monkeypatch.setenv("DRAMACHAIN_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(media, "_download", lambda url, dst_dir: None)
    samples = [Sample(prompt_id=f"s{i}", stage="video", video_res_url=f"https://media.test/{i}.mp4")
               for i in range(20)]
    for s in samples:
        media.prepare_sample_media(s)
    assert 0 < len(media._CACHE) <= 8
    last = samples[-1]
    ctx = media.prepare_sample_media(last)
    assert media.prepare_sample_media(last) is ctx
    media.release_sample_media(last)
    assert media.prepare_sample_media(last) is not ctx


def _readable(path):
    try:
        with open(path, "rb"):
            return True
    except PermissionError:
        return False


def test_download_unreadable_local_file_returns_none(tmp_path):
    src = tmp_path / "locked.mp4"
    src.write_bytes(b"\x00" * 64)
    cache = tmp_path / "cache"
    src.chmod(0)
    try:
        if _readable(src):
            pytest.skip("chmod 000 does not block reads here (running as root?)")
        assert media._download(str(src), str(cache)) is None
        assert media._download(f"file://{src}", str(cache)) is None
    finally:
        src.chmod(0o644)
    assert not cache.exists() or list(cache.iterdir()) == []


def test_download_copy_failure_returns_none(tmp_path, monkeypatch):
    src = tmp_path / "clip.bin"
    src.write_bytes(b"\x00" * 64)
    cache = tmp_path / "cache"

    def deny(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(media.shutil, "copyfile", deny)
    assert media._download(str(src), str(cache)) is None
    assert list(cache.iterdir()) == []


def test_download_reuses_the_copy_of_an_unchanged_source(tmp_path, monkeypatch):
    src = tmp_path / "clip.bin"
    src.write_bytes(b"\x00" * 64)
    copies = []
    real = media.shutil.copyfile

    def counting(a, b, *args, **kwargs):
        copies.append(a)
        return real(a, b, *args, **kwargs)

    monkeypatch.setattr(media.shutil, "copyfile", counting)
    first = media._download(str(src), str(tmp_path / "cache"))
    second = media._download(str(src), str(tmp_path / "cache"))
    assert first == second and copies == [str(src)]


def test_download_copy_survives_a_failing_utime(tmp_path, monkeypatch):
    src = tmp_path / "clip.bin"
    src.write_bytes(b"abcd")

    def deny(*args, **kwargs):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(media.os, "utime", deny)             # 有的挂载不允许改时间戳
    got = media._download(str(src), str(tmp_path / "cache"))
    with open(got, "rb") as f:
        assert f.read() == b"abcd"


class _FakeStream:
    def __init__(self, status, chunks):
        self.status_code, self._chunks = status, chunks

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_bytes(self):
        for c in self._chunks:
            if isinstance(c, Exception):
                raise c
            yield c


def test_remote_download_is_atomic(tmp_path, monkeypatch):
    import httpx
    cache = tmp_path / "cache"
    url = "https://media.test/clip.mp4"
    monkeypatch.setattr(httpx, "stream",
                        lambda *a, **k: _FakeStream(200, [b"abc", httpx.ReadError("connection reset")]))
    assert media._download(url, str(cache)) is None
    assert list(cache.iterdir()) == []                       # 下到一半的文件既不留下，也不会被当成缓存
    monkeypatch.setattr(httpx, "stream", lambda *a, **k: _FakeStream(404, []))
    assert media._download(url, str(cache)) is None and list(cache.iterdir()) == []
    monkeypatch.setattr(httpx, "stream", lambda *a, **k: _FakeStream(200, [b"abc", b"def"]))
    got = media._download(url, str(cache))
    with open(got, "rb") as f:
        assert f.read() == b"abcdef"
    assert [p.name for p in cache.iterdir()] == [os.path.basename(got)]

    def forbidden(*args, **kwargs):
        raise AssertionError("complete download must be reused")

    monkeypatch.setattr(httpx, "stream", forbidden)
    assert media._download(url, str(cache)) == got


def test_fetch_failure_log_hides_the_query_string(tmp_path, monkeypatch, caplog):
    import httpx

    def refuse(*args, **kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "stream", refuse)
    with caplog.at_level("WARNING", logger=media.logger.name):
        assert media._download("https://media.test/clip.mp4?sig=s3cr3t", str(tmp_path / "cache")) is None
    text = caplog.text
    assert "https://media.test/clip.mp4" in text and "s3cr3t" not in text


def test_download_rejects_non_string_refs(tmp_path):
    for ref in (None, 42, {"url": "media/shot0.mp4"}):
        assert media._download(ref, str(tmp_path / "cache")) is None


def test_download_recopies_when_source_changes(tmp_path):
    src = tmp_path / "clip.bin"
    src.write_bytes(b"aaaa")
    cache = tmp_path / "cache"
    first = media._download(str(src), str(cache))
    with open(first, "rb") as f:
        assert f.read() == b"aaaa"
    src.write_bytes(b"bbbb")
    st = src.stat()
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    second = media._download(str(src), str(cache))
    assert second == first
    with open(second, "rb") as f:
        assert f.read() == b"bbbb"
    assert [p.name for p in cache.iterdir()] == [os.path.basename(first)]


@pytest.mark.parametrize("ref,expected", [
    ("media/shot0.mp4", "media/shot0.mp4"),
    ("/videos/clip.mp4", "/videos/clip.mp4"),
    ("media/100%25.mp4", "media/100%25.mp4"),
    ("file:///videos/clip.mp4", "/videos/clip.mp4"),
    ("file://localhost/videos/clip.mp4", "/videos/clip.mp4"),
    ("file:///videos/my%20clip%231.mp4", "/videos/my clip#1.mp4"),
    ("file://otherhost/videos/clip.mp4", None),
    ("http://example.com/clip.mp4", None),
    ("https://example.com/clip.mp4", None),
    ("HTTPS://EXAMPLE.COM/clip.mp4", None),
    ("s3://bucket/clip.mp4", None),
    ("data:image/png;base64,iVBORw0KGgo=", None),
    ("", None),
    (None, None),
    (42, None),
    (b"/videos/clip.mp4", None),
])
def test_local_path_parses_media_refs(ref, expected):
    assert mediaref.local_path(ref) == expected


def test_gateway_local_path_keeps_existence_rule(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"x")
    missing = tmp_path / "missing.png"
    assert gateway._local_path(str(img)) == str(img)
    assert gateway._local_path(f"file://{img}") == str(img)
    assert gateway._local_path(str(missing)) is None
    assert gateway._local_path(f"file://{missing}") == str(missing)
    assert gateway._local_path("https://example.com/a.png") is None
