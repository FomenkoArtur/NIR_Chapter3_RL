import importlib.metadata
import importlib.util
import os


_DLL_DIRECTORY_HANDLES = []
_PYSIDE_PATHS = []

for _module_name in ("PySide6", "shiboken6"):
    try:
        _spec = importlib.util.find_spec(_module_name)
    except (ImportError, ValueError):
        _spec = None
    if _spec is None:
        continue
    _paths = _spec.submodule_search_locations
    if _paths is None and _spec.origin:
        _paths = (os.path.dirname(_spec.origin),)
    for _path in _paths or ():
        if not os.path.isdir(_path):
            continue
        if _module_name == "PySide6":
            _PYSIDE_PATHS.append(_path)
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(_path))

if _PYSIDE_PATHS:
    _plugin_path = os.path.join(_PYSIDE_PATHS[0], "plugins")
    _platform_path = os.path.join(_plugin_path, "platforms")
    if os.path.isdir(_plugin_path):
        os.environ.setdefault("QT_PLUGIN_PATH", _plugin_path)
    if os.path.isdir(_platform_path):
        os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", _platform_path)

try:
    import PySide6 as _pyside6
    if not hasattr(_pyside6, "__version__"):
        _pyside6.__version__ = importlib.metadata.version("PySide6")
except (ImportError, importlib.metadata.PackageNotFoundError):
    pass