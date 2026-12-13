import unittest
from itertools import combinations
import numpy as np
import qrcode
from qrcode import base, util
from main import SAMPLES, demo, ordered_map
from qrart import Renderer, positions, deinterleave, readable
from joint import EDGE_EXTRA, residual, improve


class JointTests(unittest.TestCase):
    def test_fixed_reference_scores_match_exhaustive_search(self):
        rng = np.random.default_rng(100)
        for _ in range(12):
            err, move, active, edges = rng.integers(256, size=(4,7), dtype=np.uint8)
            cost=[]
            for x,y,m,a in zip(err,move,active,edges):
                z=int((x^y)&m)
                cost.append(z.bit_count()+EDGE_EXTRA*(z&int(a)).bit_count())
            for limit in range(4):
                expected=min(sum(v for i,v in enumerate(cost) if i not in group)
                             for group in combinations(range(7),limit))
                hist=np.zeros(1+8*(1+EDGE_EXTRA),np.int32)
                self.assertEqual(residual(err,move,active,edges,limit,hist),expected)

    def test_moving_errors_to_one_word_beats_raw_hamming_distance(self):
        # Two bit errors in two bytes become three in a single ECC-correctable byte.
        err=np.array([1,1],np.uint8)
        rows=np.array([[0x0106]],np.uint64)
        out=improve(rows,np.arange(16),err,np.full(2,255,np.uint8),np.zeros(2,np.uint8),1)
        np.testing.assert_array_equal(out,[7,0])

    def test_reference_parity_payload_and_limits(self):
        self.check_limits(False)

    def test_readability_parity_payload_and_limits(self):
        self.check_limits(True)

    def test_local_parity_payload_and_limits(self):
        self.check_limits(True,local=True)

    def check_limits(self,readability,local=False):
        for v,level,rate,url in [(1,'L',.5,'Hello'),(5,'L',.25,SAMPLES[0]),
                                  (10,'H',1,SAMPLES[0]),(20,'M',.5,SAMPLES[0]),
                                  (12,'Q',.5,SAMPLES[0])]:
            with self.subTest(version=v):
                e=Renderer(url,v,level=level,ecc_rate=rate,joint=True,readability=readability,local=local)
                ec=getattr(qrcode.constants,'ERROR_CORRECT_'+level)
                q=qrcode.QRCode(version=v,error_correction=ec,border=0)
                q.add_data(util.QRData(url.encode(),mode=util.MODE_8BIT_BYTE))
                q.make(fit=False)
                cells=positions(q)
                blocks=base.rs_blocks(v,ec)
                parts=deinterleave(blocks)
                for ratio in [(1,1),(9,16),(16,9)]:
                    image=demo(9,ratio)
                    shown,spent=e._symbol(image)
                    canvas,region=e._fit(image)
                    ref=e.reference(e.target(image),region)
                    diff=ref^e.base
                    self.assertEqual(diff.sum(),diff[cells].sum())
                    raw=np.packbits(diff[cells])^np.asarray(q.data_cache,np.uint8)
                    buf=util.BitBuffer()
                    original=[]
                    changed=shown.ravel()^ref
                    self.assertEqual(changed.sum(),changed[cells].sum())
                    words=changed[cells].any(axis=1)
                    self.assertEqual(words.sum(),spent)
                    for b,part in zip(blocks,parts):
                        limit=int(rate*((b.total_count-b.data_count)//2))
                        self.assertLessEqual(words[part].sum(),limit)
                        for i in part[:b.data_count]:
                            buf.put(int(raw[i]),8)
                            original.append(q.data_cache[i])
                    fixed=len(url.encode())+(3 if v>=10 else 2)
                    self.assertEqual(buf.buffer[:fixed],original[:fixed])
                    np.testing.assert_array_equal(raw,util.create_bytes(buf,blocks))
                    self.assertTrue(readable(e.raster(shown),url))
                    if readability:
                        continue
                    gray=255-np.asarray(canvas,np.int16)
                    _,want,active,edges=e._spatial_reference(gray,region)
                    old=Renderer(url,v,level=level,ecc_rate=rate,spatial=True).symbol(image)
                    def loss(code):
                        return (active*(code!=want.reshape(code.shape))*(1+EDGE_EXTRA*(edges>0))).sum()
                    self.assertLessEqual(loss(shown),loss(old))

    def test_zero_and_parallel(self):
        z=Renderer(SAMPLES[0],joint=True,ecc_rate=0)
        s=Renderer(SAMPLES[0],spatial=True)
        np.testing.assert_array_equal(z.symbol(demo(2)),s.symbol(demo(2)))
        e=Renderer(SAMPLES[0],joint=True)
        frames=[demo(i,(1,1)) for i in range(5)]
        np.testing.assert_array_equal(list(ordered_map(e.symbol,frames,1)),
                                      list(ordered_map(e.symbol,frames,3)))
        self.assertEqual(e.budget,96)
        for params in (dict(candidates=4),dict(mode='ecc')):
            with self.assertRaises(ValueError):
                Renderer(SAMPLES[0],joint=True,**params)

