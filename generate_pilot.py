"""Compatibility entrypoint for the standalone generator."""

from gaussiancube_data.generate_pilot import *


if __name__ == "__main__":
    parse_gin(__doc__)
    raise SystemExit(1 if generate() else 0)
