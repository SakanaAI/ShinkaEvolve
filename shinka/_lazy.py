from importlib import import_module
from pkgutil import iter_modules
from typing import Any, Callable, List, Tuple


def make_lazy_exports(
    package: str, *submodules: str
) -> Tuple[Callable[[str], Any], Callable[[], List[str]]]:
    """
    Make the module-level __getattr__ and __dir__ of a package that imports the
    given submodules, in this order, when a name from one of them is first used.
    """

    def load(name: str) -> Any:
        namespace = vars(import_module(package))
        own_modules = {module.name for module in iter_modules(namespace["__path__"])}
        if name in own_modules.union(namespace["__all__"]):
            for submodule in submodules:
                try:
                    exports = vars(import_module(f"{package}.{submodule}"))
                except AttributeError as error:
                    # `from package import name` would hide an AttributeError.
                    raise ImportError(f"{package}.{submodule}: {error}") from error
                for public_name in namespace["__all__"]:
                    if public_name in exports:
                        namespace.setdefault(public_name, exports[public_name])
        if name not in namespace:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        return namespace[name]

    def list_names() -> List[str]:
        namespace = vars(import_module(package))
        return sorted({*namespace, *namespace["__all__"]})

    return load, list_names
