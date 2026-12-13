import unittest
import numpy as np
from PIL import Image
from qrcode import util
from main import SAMPLES, ordered_map
from mask_score import penalties, delta, texture, refine
from qrart import Renderer, readable
from reader_metrics import read


class ReadabilityTests(unittest.TestCase):
    def test_mask_penalties_and_local_change(self):
        rng=np.random.default_rng(175)
        for n in (21,97):
            for p in (0,.1,.45,.5,.9,1):
                a=rng.random((n,n))<p
                a[0,:11]=list(map(int,'10111010000'))
                a[-11:,-1]=list(map(int,'00001011101'))
                base=penalties(a)
                self.assertEqual(sum(base),util.lost_point(a.tolist()))
                for y,x in [(0,0),(n-1,n-1),(0,5),*rng.integers(n,size=(12,2))]:
                    changes=delta(a,int(y),int(x),int(a.sum()))
                    a[y,x]^=True
                    np.testing.assert_array_equal(np.subtract(penalties(a),base),changes)
                    a[y,x]^=True

    def test_contours_and_polarity(self):
        a=np.ones((21,21),bool)
        edges=np.zeros(a.shape,np.float32)
        edges[5:8]=1
        fixed=np.eye(21,dtype=bool)
        pick=texture(a.ravel(),a,edges,fixed,a)
        self.assertTrue(pick.any())
        self.assertFalse((pick.reshape(a.shape)&(fixed|(edges>0))).any())
        np.testing.assert_array_equal(pick,texture(~a.ravel(),a,edges,fixed,~a))
        out=a.copy()
        refine(out,np.arange(a.size),a.ravel(),a,edges)
        np.testing.assert_array_equal(out[5:8],a[5:8])

    def test_flat_images_and_parallelism(self):
        url=SAMPLES[0]
        engine=Renderer(url,readability=True)
        old=Renderer(url,joint=True)
        frames=[Image.new('L',(97,97),v) for v in (0,255)]
        for image,code in zip(frames,ordered_map(engine.symbol,frames,2)):
            np.testing.assert_array_equal(code,engine.symbol(image))
            self.assertLess(sum(penalties(code)),sum(penalties(old.symbol(image))))
            self.assertTrue(readable(engine.raster(code),url))
        e=Renderer(url,readability=True,ecc_rate=0)
        code,count=e._symbol(frames[0])
        self.assertEqual(count,0)
        np.testing.assert_array_equal(code.ravel(),e.reference(e.target(frames[0])))
        standard=e.raster(e.base.reshape(e.n,e.n))
        self.assertEqual(read(standard,url),(1,1,0))
        self.assertEqual(read(standard,'wrong'),(1,0,0))
        self.assertEqual(read(np.zeros((240,240),np.uint8),url),(0,0,0))
