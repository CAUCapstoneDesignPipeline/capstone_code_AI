"""쪽 이미지 검사: 형식, 크기 상한(머리의 크기를 먼저 본다), 열 수 없는 이미지. 이미지는 모두 지어낸 것이다."""

import base64
import struct
import zlib

import pytest

from app.services.conversion import image as image_mod
from app.services.conversion.image import ImageRejected, inspect_image
from conversion_util import JPEG_BASELINE, JPEG_PROGRESSIVE, b64, chunk, png

PNG, JPG = "image/png", "image/jpeg"


def reject(data: bytes | str, media_type: str = PNG) -> tuple[str, str]:
    with pytest.raises(ImageRejected) as e:
        inspect_image(data if isinstance(data, str) else b64(data), media_type)
    return e.value.field, e.value.reason


@pytest.mark.parametrize("kw", [{}, {"color": 0}, {"color": 4}, {"color": 6}, {"color": 3}, {"color": 2, "depth": 16}, {"color": 0, "depth": 1},
                                {"interlace": 1}, {"width": 21, "height": 19, "interlace": 1}, {"width": 17, "height": 16, "color": 0, "depth": 4}])
def test_ordinary_pngs_open(kw):
    img = inspect_image(b64(png(**kw)), PNG)
    assert (img.width, img.height) == (kw.get("width", 32), kw.get("height", 16)) and img.media_type == PNG and img.size == len(png(**kw))


@pytest.mark.parametrize("raw, size", [(JPEG_BASELINE, (32, 16)), (JPEG_PROGRESSIVE, (32, 16))])
def test_ordinary_jpegs_open(raw, size):
    img = inspect_image(b64(raw), JPG)
    assert (img.width, img.height) == size and img.data == raw


def test_the_size_limits_are_on_the_edges_pixels_and_bytes():
    assert inspect_image(b64(png(8192, 16)), PNG).width == 8192                      # 한 변 8,192 는 된다
    assert reject(png(8193, 16)) == ("image.data", "too_large")
    assert reject(png(16, 8193)) == ("image.data", "too_large")
    assert inspect_image(b64(png(2500, 2500)), PNG).height == 2500                   # 6,250,000픽셀은 된다
    assert reject(png(2501, 2500)) == ("image.data", "too_large")
    assert reject(png(4000, 4000)) == ("image.data", "too_large")


def test_a_side_under_16_pixels_is_a_bad_image_not_a_big_one():
    assert inspect_image(b64(png(16, 16)), PNG).width == 16
    assert reject(png(15, 100)) == ("image.data", "invalid")
    assert reject(png(100, 1)) == ("image.data", "invalid")


def test_the_byte_limit_is_4_mib_of_decoded_bytes_and_is_checked_before_decoding(monkeypatch):
    base = png(64, 64)
    exact = base + b"\x00" * (4 * 1024 * 1024 - len(base))                           # IEND 뒤의 덧붙임은 무시한다
    assert inspect_image(b64(exact), PNG).size == 4 * 1024 * 1024
    # 4 MiB 를 한 바이트라도 넘으면 디코드하지 않고 거절한다
    over = b64(exact + b"\x00")
    monkeypatch.setattr(image_mod.base64, "b64decode", lambda *a, **k: pytest.fail("디코드하면 안 된다"))
    assert reject(over) == ("image.data", "too_large")
    assert reject("A" * 5592412) == ("image.data", "too_large")


def test_the_size_is_read_from_the_header_before_the_image_is_opened():
    # 머리는 9000x9000 을 말하고 그 뒤는 쓰레기다: 열어 보지 않고 413 이다 (열었다면 400)
    head = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 9000, 9000, 8, 2, 0, 0, 0))
    assert reject(head + b"garbage") == ("image.data", "too_large")
    jpeg = b"\xff\xd8" + b"\xff\xc0" + struct.pack(">HBHHB", 17, 8, 9000, 9000, 3) + b"\x01\x11\x00\x02\x11\x01\x03\x11\x01" + b"garbage"
    assert reject(jpeg, JPG) == ("image.data", "too_large")


@pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\n", b"GIF89a" + b"\x00" * 40, b"RIFF....WEBP" + b"\x00" * 40])
def test_something_that_is_not_a_png_or_jpeg_is_invalid(data):
    assert reject(data) == ("image.data", "invalid")


@pytest.mark.parametrize("text", ["abc", "AAA=A", "AA=A", "AA==AAAA", "A@AA", "AAAA\n"])
def test_text_that_is_not_base64_is_invalid(text):
    assert reject(text) == ("image.data", "invalid")


def test_a_jpeg_cut_right_after_its_signature_is_invalid():
    assert reject(b"\xff\xd8\xff", JPG) == ("image.data", "invalid")


def test_the_declared_media_type_must_match_the_real_format():
    assert reject(png(), JPG) == ("image.mediaType", "invalid")
    assert reject(JPEG_BASELINE, PNG) == ("image.mediaType", "invalid")


def test_the_declared_media_type_cannot_hide_a_non_image():
    assert reject(b"<svg></svg>", PNG) == ("image.data", "invalid")


@pytest.mark.parametrize("name, raw", [
    ("bad header crc", png()[:29] + b"\x00\x00\x00\x00" + png()[33:]),
    ("no end chunk", png(end=False)),
    ("truncated", png()[:60]),
    ("no data chunk", b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 16, 8, 2, 0, 0, 0)) + chunk(b"IEND", b"")),
    ("data not zlib", png(idat=b"this is not zlib data")),
    ("data too short", png(raw=b"\x00" * 10)),
    ("data too long", png(raw=b"\x00" * (16 * (1 + 96) + 5))),
    ("palette image without a palette", png(color=3, plte=False)),
    ("bad bit depth for the color type", png(color=2, depth=4, raw=b"\x00" * 100)),
])
def test_a_png_that_cannot_be_opened_is_invalid(name, raw):
    assert reject(raw) == ("image.data", "invalid"), name


def test_a_corrupt_idat_crc_is_invalid():
    good = png()
    i = good.index(b"IDAT") + 4
    bad = good[:i + 3] + bytes([good[i + 3] ^ 0xFF]) + good[i + 4:]
    assert reject(bad) == ("image.data", "invalid")


def test_a_compression_bomb_is_stopped_at_the_size_the_header_allows():
    bomb = zlib.compress(b"\x00" * (200 * 1024 * 1024), 9)                           # 머리가 말하는 32x16 의 몇 십만 배로 풀린다
    assert len(bomb) < 1024 * 1024
    assert reject(png(32, 16, idat=bomb)) == ("image.data", "invalid")


@pytest.mark.parametrize("name, raw", [
    ("no start of scan", JPEG_BASELINE[:JPEG_BASELINE.index(b"\xff\xda")]),
    ("no end marker", JPEG_BASELINE[:-2]),
    ("cut in the middle of a segment", JPEG_BASELINE[:40]),
    ("only the start marker", b"\xff\xd8\xff\xd9"),
    ("lossless frame", JPEG_BASELINE.replace(b"\xff\xc0", b"\xff\xc3", 1)),
    ("zero height", JPEG_BASELINE.replace(b"\x08\x00\x10\x00\x20", b"\x08\x00\x00\x00\x20", 1)),
])
def test_a_jpeg_that_cannot_be_opened_is_invalid(name, raw):
    assert reject(raw, JPG) == ("image.data", "invalid"), name


def sof_segment(raw: bytes) -> bytes:
    i = raw.index(b"\xff\xc0")
    return raw[i:i + 2 + struct.unpack(">H", raw[i + 2:i + 4])[0]]


def test_a_jpeg_with_a_second_frame_header_is_invalid_whatever_it_claims():
    """머리에서 읽은 크기를 믿고 열기 때문에 SOF 가 둘이면 뒤의 것이 다른 크기를 말할 수 있다."""
    sof = sof_segment(JPEG_BASELINE)
    big = sof.replace(b"\x08\x00\x10\x00\x20", b"\x08\x20\x00\x20\x00")                       # 8192x8192 를 말하는 다른 SOF
    assert big != sof
    for second in (sof, big, b"\xff\xc2" + big[2:]):
        raw = JPEG_BASELINE.replace(sof, sof + second, 1)
        assert reject(raw, JPG) == ("image.data", "invalid")
    late = JPEG_BASELINE[:JPEG_BASELINE.index(b"\xff\xda")] + b"\xff\xc2" + sof[2:] + JPEG_BASELINE[JPEG_BASELINE.index(b"\xff\xda"):]
    assert reject(late, JPG) == ("image.data", "invalid")                                             # 첫 SOF 뒤에 다른 SOFn
    assert inspect_image(b64(JPEG_BASELINE), JPG).width == 32 and inspect_image(b64(JPEG_PROGRESSIVE), JPG).width == 32     # 하나뿐이면 된다


def test_a_jpeg_may_carry_data_after_its_end_marker():
    assert inspect_image(b64(JPEG_BASELINE + b"\x00" * 100 + b"trailer"), JPG).width == 32


def test_no_error_text_carries_the_image():
    with pytest.raises(ImageRejected) as e:
        inspect_image(b64(b"\x89PNG\r\n\x1a\n" + b"secret-page-bytes" * 4), PNG)
    assert "secret" not in str(e.value) and "c2VjcmV0" not in str(e.value)
