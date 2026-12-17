import tempfile
import unittest
from pathlib import Path
from genesis.simulation import World,SIZE

class SimulationTests(unittest.TestCase):
    def test_seed_reproducibility(self):
        a,b=World.new(7),World.new(7)
        a.step(48)
        b.step(48)
        self.assertEqual(a,b)
    def test_bounds_and_resources(self):
        w=World.new()
        w.step(500)
        self.assertEqual(w.day,21)
        self.assertTrue(all(0<=a.x<SIZE and 0<=a.y<SIZE for a in w.agents))
        self.assertTrue(all(a.food>=0 and a.wood>=0 and 0<=a.energy<=100 for a in w.agents))
        self.assertTrue(all(v>=0 for v in w.food.values()))
    def test_save_reload(self):
        w=World.new(18).step(40)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"state.json"
            w.save(p)
            self.assertEqual(w,World.load(p))
            self.assertEqual(w.step(1),World.load(p).step(1))
    def test_step_limit(self):
        for n in (0,-1,1001):
            with self.assertRaises(ValueError):
                World.new().step(n)

if __name__=="__main__":
    unittest.main()
