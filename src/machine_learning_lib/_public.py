"""Resolve top-level application exports without importing the worker on component imports."""


# Keep runtime, storage and framework modules out of component-only imports.
def resolve_export(name):
    from . import __all__

    if name in __all__:
        from . import api

        return getattr(api, name)
    raise AttributeError(name)
