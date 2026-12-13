import unittest
import numpy as np
from main import demo, SAMPLES, ordered_map
from PIL import Image
from local_score import lengths, shape, _line_delta, repair
from reader_metrics import structure
from qrart import Renderer
from local_check import background


class LocalTests(unittest.TestCase):
    def test_balanced_halves_and_polarity(self):
        mask=np.zeros((96,96),bool)
        mask[:,48:]=True
        eligible=np.ones_like(mask)
        eligible[:,47:49]=False
        pick=shape(mask,eligible)
        np.testing.assert_array_equal(pick,shape(~mask,eligible))
        self.assertTrue(pick[:,:47].any() and pick[:,49:].any())
        self.assertFalse(pick[:,47:49].any())
        before,after=[structure(v[None]) for v in (mask,mask^pick)]
        self.assertEqual(before['vertical40'],96)
        self.assertEqual(before['horizontal40'],192)
        for k in ('vertical40','horizontal40','bias5','bias9','bias15'):
            self.assertLess(after[k],before[k])

    def test_run_delta(self):
        from itertools import groupby
        def score(line):
            return sum(max(0,len(list(group))-12)**2 for _,group in groupby(line))
        for line in (np.zeros(70,bool),np.arange(70)<35,np.arange(70)==23):
            for x in range(len(line)):
                alternate=line.copy()
                alternate[x]^=True
                self.assertEqual(_line_delta(line,x),score(alternate)-score(line))

    def test_protect_thin_lines(self):
        code=np.zeros((48,48),bool)
        code[:,20]=True
        ref=code.ravel().copy()
        ids=np.arange(code.size).reshape(-1,8)
        edges=np.ones_like(code,np.float32)
        repair(code,ref,ids,np.zeros(len(ids),int),np.array([100]),edges,np.ones_like(code),ref)
        self.assertTrue(code[:,20].all())

    def test_zero_and_parallel(self):
        e=Renderer(SAMPLES[0],local=True,ecc_rate=0)
        frames=[Image.new('L',(90,90),255),demo(5),demo(10)]
        codes=list(ordered_map(e.symbol,frames,3))
        for im,out in zip(frames,codes):
            c,region=e._fit(im)
            np.testing.assert_array_equal(e.reference(e.target(im),region),out.ravel())
            self.assertEqual(e._symbol(im)[1],0)
        self.assertEqual([background(i) for i in (0,100,150,210,300,355)],
                         ['white','wipe','black','black','wipe','white'])
