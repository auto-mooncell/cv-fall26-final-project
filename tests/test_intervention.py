import json
import unittest

from src.intervention import Intervention, InterventionType, stroke_to_intervention


class InterventionSchemaTest(unittest.TestCase):
    def test_stroke_rule_and_json_round_trip(self):
        item = stroke_to_intervention([[0, 0], [1, 0]], line_width=0.1, frame=3, density_kg_m3=10, thickness=0.2)
        self.assertEqual(item.type, InterventionType.STROKE_PHYSICAL)
        self.assertGreater(item.physics.mass_kg, 0)
        restored = Intervention.from_json(json.dumps(item.to_dict()))
        self.assertEqual(restored.to_dict(), item.to_dict())

    def test_static_stroke_has_zero_mass(self):
        item = stroke_to_intervention([[0, 0], [1, 0]], line_width=0.1, frame=0, is_static=True)
        self.assertEqual(item.physics.mass_kg, 0.0)
        self.assertFalse(item.physics.gravity_enabled)


if __name__ == "__main__":
    unittest.main()
