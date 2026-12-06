"""쪽 이미지 검사 (표준 라이브러리만). 계약 AiConversionPageImage: PNG·JPEG, 디코드한 바이트 4 MiB, 6,250,000픽셀, 한 변 16~8,192픽셀.

순서가 중요하다. 큰 이미지를 열기 전에 싼 검사부터 한다.
  1. base64 길이로 디코드 바이트 수를 알아 4 MiB 를 넘으면 디코드하지 않고 거절한다.
  2. 디코드해 머리 부분으로 형식과 가로·세로를 읽는다 (PNG 는 IHDR, JPEG 는 첫 SOF). 상한을 넘으면 여기서 거절한다. 이미지를 줄여 받아 주지 않는다.
  3. 그 크기를 믿고 이미지가 열리는지 본다 (PNG 는 모든 chunk 의 CRC 와 압축을 풀었을 때의 크기, JPEG 는 마커 구조와 끝 표시).
     압축을 풀 때는 머리의 크기로 정한 만큼만 풀므로 압축 폭탄이 상한을 넘는 메모리를 쓰지 못한다. 픽셀 자체를 그리지는 않는다.
거절은 ImageRejected(field, reason) 이다. reason 은 too_large (413) 또는 invalid (400)이고 field 는 image.data 또는 image.mediaType 이다.
이미지 바이트와 base64 는 예외 메시지에도 넣지 않는다.
"""

import base64
import binascii
import re
import struct
import zlib
from dataclasses import dataclass

MAX_BYTES = 4 * 1024 * 1024
MAX_PIXELS = 6_250_000
MAX_SIDE = 8192
MIN_SIDE = 16
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MEDIA_TYPES = {"image/png": "png", "image/jpeg": "jpeg"}
_NEXT_MARKER = re.compile(rb"\xff[^\x00\xd0-\xd7\xff]")      # 압축된 데이터 안의 FF00(채움)·RSTn 이 아닌 다음 마커
_SOF = {0xC0, 0xC1, 0xC2}                                   # baseline, extended sequential, progressive (허프만). 그 밖의 SOFn 은 열지 않는다
_OTHER_SOF = {0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
_PNG_DEPTHS = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
_PNG_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
_ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))


class ImageRejected(Exception):
    def __init__(self, field: str, reason: str):
        self.field, self.reason = field, reason
        super().__init__(f"{field}: {reason}")


def invalid(field: str = "image.data") -> ImageRejected:
    return ImageRejected(field, "invalid")


@dataclass(frozen=True)
class PageImage:
    media_type: str
    width: int
    height: int
    data: bytes

    @property
    def size(self) -> int:
        return len(self.data)


def inspect_image(data: str, media_type: str) -> PageImage:
    """base64 문자열과 선언한 mediaType → 검사를 마친 이미지. 계약의 한도를 넘으면 ImageRejected."""
    if len(data) % 4:
        raise invalid()
    padding = len(data) - len(data.rstrip("="))
    if len(data) // 4 * 3 - padding > MAX_BYTES:
        raise ImageRejected("image.data", "too_large")
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise invalid()
    if len(raw) > MAX_BYTES:
        raise ImageRejected("image.data", "too_large")
    actual = "png" if raw.startswith(PNG_SIGNATURE) else "jpeg" if raw.startswith(b"\xff\xd8\xff") else None
    if actual is None:
        raise invalid()
    if MEDIA_TYPES[media_type] != actual:
        raise invalid("image.mediaType")
    if actual == "png":
        width, height, bits = _png_header(raw)
    else:
        width, height = _jpeg_header(raw)
    if width > MAX_SIDE or height > MAX_SIDE or width * height > MAX_PIXELS:
        raise ImageRejected("image.data", "too_large")
    if min(width, height) < MIN_SIDE:
        raise invalid()
    if actual == "png":
        _png_opens(raw, width, height, bits)
    else:
        _jpeg_opens(raw)
    return PageImage(media_type, width, height, raw)


# ---- PNG ----

def _png_header(raw: bytes) -> tuple[int, int, tuple]:
    """(가로, 세로, (채널 수 × 비트 수, interlace)). 첫 chunk 는 CRC 가 맞는 IHDR 이어야 한다."""
    head = raw[8:33]
    if len(head) < 25 or head[:8] != b"\x00\x00\x00\x0dIHDR" or zlib.crc32(head[4:21]) != struct.unpack(">I", head[21:25])[0]:
        raise invalid()
    width, height, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", head[8:21])
    if depth not in _PNG_DEPTHS.get(color, ()) or compression or filtering or interlace not in (0, 1) or not width or not height:
        raise invalid()
    if width >= 2 ** 31 or height >= 2 ** 31:
        raise ImageRejected("image.data", "too_large")
    return width, height, (color, _PNG_CHANNELS[color] * depth, interlace)


def _png_raw_size(width: int, height: int, bits: tuple) -> int:
    """필터 바이트를 포함해 압축을 풀었을 때 나와야 하는 크기."""
    _, per_pixel, interlace = bits
    if not interlace:
        return height * (1 + (width * per_pixel + 7) // 8)
    total = 0
    for x0, y0, dx, dy in _ADAM7:
        w, h = (width - x0 + dx - 1) // dx if width > x0 else 0, (height - y0 + dy - 1) // dy if height > y0 else 0
        if w and h:
            total += h * (1 + (w * per_pixel + 7) // 8)
    return total


def _png_opens(raw: bytes, width: int, height: int, bits: tuple):
    pos, idat, palette, ended = 8, [], False, False
    while pos + 12 <= len(raw):
        length, kind = struct.unpack(">I4s", raw[pos:pos + 8])
        end = pos + 12 + length
        if end > len(raw):
            raise invalid()
        body = raw[pos + 8:pos + 8 + length]
        if zlib.crc32(raw[pos + 4:pos + 8 + length]) != struct.unpack(">I", raw[pos + 8 + length:end])[0]:
            raise invalid()
        if kind == b"IDAT":
            idat.append(body)
        elif kind == b"PLTE":
            palette = True
        elif kind == b"IEND":
            ended = True
            break
        pos = end
    if not ended or not idat or (bits[0] == 3 and not palette):
        raise invalid()
    want = _png_raw_size(width, height, bits)
    inflater, got = zlib.decompressobj(), 0
    try:
        for part in idat:
            tail = part
            while tail:
                got += len(inflater.decompress(tail, 1 << 20))
                tail = inflater.unconsumed_tail
                if got > want:
                    raise invalid()
        got += len(inflater.flush())
    except zlib.error:
        raise invalid()
    if got != want or not inflater.eof:
        raise invalid()


# ---- JPEG ----

def _jpeg_segments(raw: bytes):
    """(마커, 길이 칸을 뺀 내용) 을 순서대로. SOS 의 압축 데이터는 건너뛰고 다음 마커로 간다. 구조가 깨졌으면 ImageRejected."""
    pos = 2
    while True:
        while pos < len(raw) and raw[pos] == 0xFF and pos + 1 < len(raw) and raw[pos + 1] == 0xFF:
            pos += 1                                            # 채움
        if pos + 2 > len(raw) or raw[pos] != 0xFF:
            raise invalid()
        marker, pos = raw[pos + 1], pos + 2
        if marker == 0xD9:
            yield marker, b""
            return
        if marker in (0x01, 0x00) or 0xD0 <= marker <= 0xD8:
            raise invalid()                                     # 이 자리에 올 수 없는 마커
        if pos + 2 > len(raw):
            raise invalid()
        length = struct.unpack(">H", raw[pos:pos + 2])[0]
        if length < 2 or pos + length > len(raw):
            raise invalid()
        yield marker, raw[pos + 2:pos + length]
        pos += length
        if marker == 0xDA:                                      # 압축된 데이터. 다음 마커까지 건너뛴다
            found = _NEXT_MARKER.search(raw, pos)
            if found is None:
                raise invalid()
            pos = found.start()


def _jpeg_frame(content: bytes) -> tuple[int, int]:
    if len(content) < 6:
        raise invalid()
    precision, height, width, components = struct.unpack(">BHHB", content[:6])
    if precision != 8 or not width or not height or components not in (1, 3, 4) or len(content) != 6 + 3 * components:
        raise invalid()
    return width, height


def _jpeg_header(raw: bytes) -> tuple[int, int]:
    for marker, content in _jpeg_segments(raw):
        if marker in _SOF:
            return _jpeg_frame(content)
        if marker in _OTHER_SOF or marker in (0xDA, 0xD9):
            raise invalid()                                     # 지원하지 않는 방식이거나 SOF 없이 데이터가 시작했다
    raise invalid()


def _jpeg_opens(raw: bytes):
    frames = scans = 0
    ended = False
    for marker, _ in _jpeg_segments(raw):
        frames += marker in _SOF or marker in _OTHER_SOF
        scans += marker == 0xDA
        ended = marker == 0xD9
    if frames != 1 or not scans or not ended:           # SOF 는 정확히 하나다. 뒤에 SOF 가 더 있으면 머리에서 읽은 크기를 믿을 수 없다
        raise invalid()
