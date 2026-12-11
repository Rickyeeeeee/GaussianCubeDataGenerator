"""Compatibility entrypoint for the standalone generator."""

from gaussiancube_data.prepare_pilot import *


if __name__ == "__main__":
    parse_gin(__doc__)
    prepare()
