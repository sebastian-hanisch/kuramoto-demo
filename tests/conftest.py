"""Gemeinsame Fixtures: die Handbeispiele, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def hand():
    """Zwei Oszillatoren θ̇₁ = ω₁ + (K/2) sin(θ₂ − θ₁), θ̇₂ analog; mit φ = θ₁ − θ₂ ist φ̇ = Δω − K sin φ.

    Verriegelt genau für |Δω| ≤ K. Δω = 1, K = 2: sin φ = 1/2, φ = π/6, r = cos(φ/2) = cos(π/12) = 0,96593. Wandernd (Δω = 2, K = 1): Periode 2π/√(Δω² − K²) = 2π/√3 = 3,6276.
    Dieselben Verhältnisse mit Werten, die keine Zweierpotenzen sind: Δω = 1,2 und K = 2,4 (φ = π/6); Δω = 2,4 und K = 1,2 (Periode 2π/√(4,32) = 3,0230)."""
    return {"phi": 3.141592653589793 / 6, "r": 0.9659258262890683, "periode": 3.6275987284684357, "periode_variante": 3.0230}
