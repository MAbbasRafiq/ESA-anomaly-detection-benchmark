class Duration(str):
    """Minimal fallback Duration implementation for environments without the external `durations` package."""

    def __new__(cls, value):
        return str.__new__(cls, value)

    def to_seconds(self):
        value = str(self).strip()
        if value.endswith("h"):
            return int(float(value[:-1]) * 3600)
        if value.endswith("m"):
            return int(float(value[:-1]) * 60)
        if value.endswith("s"):
            return int(float(value[:-1]))
        if value.endswith("ms"):
            return int(float(value[:-2]) / 1000)
        if value.endswith("us"):
            return int(float(value[:-2]) / 1000000)
        if value.endswith("ns"):
            return int(float(value[:-2]) / 1000000000)
        return int(float(value))
