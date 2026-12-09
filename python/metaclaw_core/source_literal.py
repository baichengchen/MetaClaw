"""Source-language string literals; data serialization belongs to yaml_io."""


def java_string_literal(value: str) -> str:
    """Return an ASCII Java UTF-16 string literal, preserving Unicode exactly."""
    if not isinstance(value, str):
        raise TypeError('Java string literal requires a string')
    escapes = {'"': '\\"', '\\': '\\\\', '\b': '\\b', '\f': '\\f',
               '\n': '\\n', '\r': '\\r', '\t': '\\t'}
    parts = ['"']
    for char in value:
        code = ord(char)
        if 0xD800 <= code <= 0xDFFF:
            raise ValueError('Java string literal requires well-formed Unicode')
        if char in escapes:
            parts.append(escapes[char])
        elif 0x20 <= code < 0x7F:
            parts.append(char)
        elif code <= 0xFFFF:
            parts.append('\\u'+format(code, '04x'))
        else:
            code -= 0x10000
            parts.extend(('\\u'+format(0xD800+(code >> 10), '04x'),
                          '\\u'+format(0xDC00+(code & 0x3FF), '04x')))
    return ''.join(parts)+'"'
