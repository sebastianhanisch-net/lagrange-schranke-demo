"""Gemeinsame Fixtures: das Handbeispiel (6 Fahrten auf 3 Fahrzeuge), an dem jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

import lgs_instance as I  # noqa: E402


@pytest.fixture
def hand():
    """Handbeispiel: Kosten c = [[5,5,2,2,2,4],[2,4,9,10,16,14],[17,3,11,14,1,13]], Bedarf a = [[4,2,4,5,4,4],[6,4,3,6,2,3],[3,6,3,4,5,4]], Kapazität 8 je Fahrzeug.
    Von Hand: ganzzahliges Optimum 47, LP-Schranke 674/21, Dual-Optimum D* = 43 (siehe tests/test_handbeispiel.py)."""
    return I.handbeispiel()
