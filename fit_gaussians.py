"""Compatibility entrypoint for the standalone generator."""

from gaussiancube_data.fit_gaussians import *


if __name__ == "__main__":
    parse_gin(__doc__)
    fit()
