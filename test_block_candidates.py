import unittest
import numpy as np
from main import SAMPLES, demo
from qrart import Renderer, readable
from binary_set import FILMS, GENERATED, SQUARE, TALL, WIDE, source
from main import ordered_map

class BlockCandidateTests(unittest.TestCase):
    def test_active_set(self):
        self.assertEqual((len(FILMS),len(GENERATED),len(SQUARE),len(WIDE),len(TALL)),(14,11,6,2,3))
        self.assertEqual(len(set(FILMS)),14)
        for name in FILMS:
            for inv in (False,True):
                self.assertEqual(source(name,inv).parent.parent.name,'binary')
        for name in ['Pong','Checkerboard','LineRider','Lemon','RunAway']:
            with self.assertRaises(ValueError): source(name)

    def test_invalid_search(self):
        for args in [dict(candidates=0,spatial=True),dict(candidates=2),
                     dict(candidates=2,mode='ecc',spatial=True)]:
            with self.assertRaises(ValueError):
                Renderer(SAMPLES[0],**args)

    def test_paired_reference_and_limits(self):
        for version,level,rate in [(20,'M',.5),(5,'L',0),(10,'H',.5)]:
            engine=Renderer(SAMPLES[0],version,level=level,ecc_rate=rate,spatial=True,candidates=4)
            base=Renderer(SAMPLES[0],version,level=level,ecc_rate=rate,spatial=True)
            for ratio in [(1,1),(9,16),(16,9)]:
                im=demo(12,ratio)
                canvas,region=engine._fit(im)
                gray=255-np.asarray(canvas,np.int16)
                ref,selected,changed=engine._best_blocks(gray,region)
                target=gray>=128
                before=base.symbol(im).ravel()
                actual=engine.symbol(im)
                np.testing.assert_array_equal(selected,actual.ravel())
                for code in (ref.reshape(actual.shape),actual):
                    self.assertTrue(readable(engine.raster(code),SAMPLES[0]))
                active=np.zeros_like(target)
                active[region]=True
                errors=lambda x: (target.ravel()!=x)&active.ravel()
                count=0
                for loc,limit in engine.ecc_groups:
                    uses=(ref[loc]!=selected[loc]).any(axis=2).sum(axis=1)
                    self.assertTrue((uses<=limit).all())
                    count+=int(uses.sum())
                    self.assertTrue((errors(selected)[loc].sum((1,2))<=errors(before)[loc].sum((1,2))).all())
                self.assertEqual(changed,count)

    def test_parallel_candidates(self):
        engine=Renderer(SAMPLES[0],spatial=True,ecc_rate=.5,candidates=4)
        samples=[demo(i) for i in range(6)]
        np.testing.assert_array_equal(list(ordered_map(engine.symbol,samples,1)),
                                      list(ordered_map(engine.symbol,samples,3)))

