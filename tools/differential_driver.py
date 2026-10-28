#!/usr/bin/env python3
"""Run ``eiger2`` with internal settings that have no command-line option.

    python tools/differential_driver.py [--chunk-rows N] [--finite-block-rows N] \\
        [--scan-block-rows N] [--axis-block-rows N] [--centre-block-rows N] \\
        -- call ...

Used by ``tools/differential.py`` only, and run by BOTH the reference and the
candidate interpreter, so it relies only on names present in v2.2.0:
``eiger2.cli.main`` and ``eiger2.cli._config_from_args``. Everything after
``--`` goes to ``eiger2.cli.main`` unchanged.

``--chunk-rows`` forces ``RegionFdrConfig.permutation_chunk_rows``, so that
permutation chunks can be cut off chromosome boundaries on a small input. The
value is recorded in the manifest (``settings.permutation_chunk_rows``) and so
is compared like any other setting.

``--finite-block-rows`` sets ``eiger2.coordination.FINITE_BLOCK_ROWS``, the
block size of the per-row finite counts (v2.3.0). v2.2.0 has no such
setting and counts in one go; the attribute set on it is never read. The
same holds for the low-memory block sizes of v2.3.0: ``--scan-block-rows``
(``coordination.SCAN_BLOCK_ROWS``, the streamed adj scan),
``--axis-block-rows`` (``core.LOADING_BLOCK_ROWS``, the blocked axis
loadings, with the byte floor ``LOADING_MIN_BLOCK_BYTES`` lifted) and
``--centre-block-rows`` (``core.CENTRE_BLOCK_ROWS``, in-place centring).

This file lives in ``tools/``, which contains no ``eiger2`` package: the
``eiger2`` imported is always the interpreter's own install.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit("usage: differential_driver.py [--chunk-rows N] "
                         "[--finite-block-rows N] [--scan-block-rows N] "
                         "[--axis-block-rows N] [--centre-block-rows N] "
                         "-- call ...")
    split = argv.index("--")
    parser = argparse.ArgumentParser(prog="differential_driver.py")
    parser.add_argument("--chunk-rows", type=int, default=None)
    parser.add_argument("--finite-block-rows", type=int, default=None)
    parser.add_argument("--scan-block-rows", type=int, default=None)
    parser.add_argument("--axis-block-rows", type=int, default=None)
    parser.add_argument("--centre-block-rows", type=int, default=None)
    options = parser.parse_args(argv[:split])
    eiger_argv = argv[split + 1:]

    from eiger2 import cli, coordination, core

    for module, name, value in (
        (coordination, "FINITE_BLOCK_ROWS", options.finite_block_rows),
        (coordination, "SCAN_BLOCK_ROWS", options.scan_block_rows),
        (core, "LOADING_BLOCK_ROWS", options.axis_block_rows),
        (core, "CENTRE_BLOCK_ROWS", options.centre_block_rows),
    ):
        if value is not None:
            setattr(module, name, value)
    if options.axis_block_rows is not None:
        core.LOADING_MIN_BLOCK_BYTES = 0      # the forced row count is M
    if options.chunk_rows is not None:
        original = cli._config_from_args

        def forced(args):
            return replace(original(args), permutation_chunk_rows=options.chunk_rows)

        cli._config_from_args = forced
    # The manifest's "command" is " ".join(sys.argv); keep it readable.
    sys.argv = ["eiger2", *eiger_argv]
    return cli.main(eiger_argv)


if __name__ == "__main__":
    raise SystemExit(main())
