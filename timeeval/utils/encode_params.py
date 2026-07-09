import json
from pathlib import Path
from typing import Dict, Any, TextIO, Union

try:
    from numpyencoder import NumpyEncoder
except ImportError:  # pragma: no cover - optional dependency
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, Path):
                return str(obj)
            if hasattr(obj, "tolist"):
                return obj.tolist()
            return super().default(obj)


def dumps_params(params: Dict[str, Any]) -> str:
    return json.dumps(params, cls=NumpyEncoder)


def dump_params(params: Dict[str, Any], fh: Union[str, Path, TextIO]) -> None:
    if isinstance(fh, str):
        fh = Path(fh)
    if isinstance(fh, Path):
        fh = fh.open("w", encoding="utf-8")
    json.dump(params, fh, cls=NumpyEncoder)
    fh.close()
