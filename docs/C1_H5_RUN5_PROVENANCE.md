# C1 H5 recovery run-5 provenance audit

**Status:** `POST_RUN_TREE_DIFF`. This read-only audit recalculates source hashes only; no controller rollout or training was run.
- Run result: `FAIL`; manifest SHA-256 `94341ebaff57302d372db2325958e765a153f8fd0c95415c61ece42bb066e34c`.
- Frozen inputs: `2053`; mismatches `2`; missing `0`.
- Registry/result manifest bindings: `True` / `True`.
- Validation/independent-test opened: `False`.

- Mismatch `tools/freeze_c1_h5_recovery.py`: expected `5ef5f0981c273efdb8520a302be70994c732beda91a37d3c1e302c150d22fc67`, current `302ad8c16d3ff3e876e86cada4e1a39196e683746ccca4763297ca05244ebf96`.
- Mismatch `ensemble/acceptance/test_c1_h5_recovery.py`: expected `4b028296292adbf22e444d8141b2167f82e234381cad87fd0feff859a3480fd3`, current `2dc1f78fd7508082af74e512aa72f1b2c8ec924c8d071f61571c2d456a6161da`.
