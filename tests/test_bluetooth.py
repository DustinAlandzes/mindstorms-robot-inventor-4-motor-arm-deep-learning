from lego_arm.bluetooth import KEYS, PacketParser, pack, unpack


def packet(kind: str, *values: float) -> bytes:
    return kind.encode() + pack(dict(zip(KEYS, values, strict=True)))


def test_pack_roundtrip():
    joints = dict(zip(KEYS, (1.5, -95.0, 0.0, 20.0), strict=True))
    assert unpack(pack(joints)) == joints


def test_ignores_text_before_stream_start():
    parser = PacketParser()
    parser.feed(b"boot {'reset_reason': 0}\nready\n" + packet("O", 9, 9, 9, 9))
    assert not parser.started and parser.latest == {}
    parser.feed(b"stream_start\n" + packet("O", 1, 2, 3, 4))
    assert parser.latest["O"] == dict(zip(KEYS, (1, 2, 3, 4), strict=True))


def test_packets_split_across_reads_and_types_kept_apart():
    parser = PacketParser()
    first, second = packet("O", 1, 2, 3, 4), packet("A", 5, 6, 7, 8)
    parser.feed(b"stream_start\n" + first[:6])
    assert parser.started and parser.latest == {}
    parser.feed(first[6:] + second)
    assert parser.latest["O"]["base_pan.pos"] == 1 and parser.latest["A"]["base_pan.pos"] == 5


def test_resyncs_after_dropped_byte():
    parser = PacketParser()
    damaged = packet("O", 1, 2, 3, 4)
    damaged = damaged[:5] + damaged[6:]  # lost byte: the frame swallows the next type byte
    good = b"".join(packet("O", float(i), 2, 3, 4) for i in range(100, 104))
    parser.feed(b"stream_start\n" + damaged + good)
    assert parser.counts["resync"] >= 1
    assert parser.counts["O"] == 4 and parser.latest["O"]["base_pan.pos"] == 103


def test_skips_type_byte_followed_by_garbage():
    parser = PacketParser()
    valid = packet("O", 7, 8, 9, 10)
    parser.feed(b"stream_start\n" + b"A" + b"\xff" * 16 + valid + valid)
    assert parser.counts["O"] == 2 and "A" not in parser.latest
