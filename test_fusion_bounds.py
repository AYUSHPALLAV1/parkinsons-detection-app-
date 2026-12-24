import unittest
from fusion_engine.fusion import MultimodalFusionEngine


class FusionTest(unittest.TestCase):
    def test_missing(self):
        engine = MultimodalFusionEngine()
        self.assertIsNone(engine.fuse({}))
        self.assertAlmostEqual(engine.fuse({'voice': 1, 'handwriting': 0}), .45/.8)
        self.assertIsNone(MultimodalFusionEngine(voice_weight=0).fuse({'voice': .5}))

    def test_invalid(self):
        engine = MultimodalFusionEngine()
        for value in (float('nan'), float('inf'), -.1, 1.1, 'bad'):
            self.assertIsNone(engine.fuse({'voice': value, 'eye': .9}))
            self.assertEqual(engine.get_clinical_verdict(value), 'Inconclusive')
        with self.assertRaises(ValueError):
            MultimodalFusionEngine(eye_weight=-1)
