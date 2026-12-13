from mlx_asr_server.http_server import parse_multipart


def _body(parts, boundary=b"X"):
    out = b""
    for headers, data in parts:
        out += b"--" + boundary + b"\r\n" + headers + b"\r\n\r\n" + data + b"\r\n"
    return out + b"--" + boundary + b"--\r\n"


def test_field_and_file():
    body = _body([
        (b'Content-Disposition: form-data; name="model"', b"funasr"),
        (b'Content-Disposition: form-data; name="file"; filename="a.wav"', b"RIFF...."),
    ])
    fields, files = parse_multipart(body, b"X")
    assert fields["model"] == "funasr"
    assert files["file"] == b"RIFF...."


def test_binary_ending_in_crlf_is_preserved():
    """Regression: stripping all trailing CR/LF silently truncates audio."""
    payload = b"RIFF" + b"\x00\x01" * 4 + b"\n"
    body = _body([(b'Content-Disposition: form-data; name="file"; filename="a.wav"', payload)])
    _, files = parse_multipart(body, b"X")
    assert files["file"] == payload
    assert files["file"].endswith(b"\x01\n")
