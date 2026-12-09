"""Verify the local dependencies against a tiny offline fixture."""

from io import BytesIO
from pathlib import Path
import unittest

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np


class SetupSmokeTest(unittest.TestCase):
    def test_fixture_to_plot(self):
        fixture = Path(__file__).parent / "fixtures" / "setup-smoke.txt"
        characters = list(fixture.read_bytes().decode("utf-8").rstrip("\n"))
        symbols, counts = np.unique(characters, return_counts=True)
        self.assertEqual(symbols.tolist(), ["a", "b"])
        np.testing.assert_allclose(
            counts / counts.sum(), [2 / 3, 1 / 3], rtol=0, atol=1e-15
        )

        figure = Figure()
        figure.subplots().bar(symbols, counts)
        output = BytesIO()
        FigureCanvasAgg(figure).print_png(output)
        self.assertTrue(output.getvalue().startswith(b"\x89PNG\r\n\x1a\n"))
