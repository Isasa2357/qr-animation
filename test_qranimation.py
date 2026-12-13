import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import av
import numpy as np
from PIL import Image, ImageOps
import qrcode
from qrcode import base, util

from main import SAMPLES, demo, main, ordered_map
from qrart import Renderer, deinterleave, positions, readable
from spatial import importance, gains


class RateTests(unittest.TestCase):
    def test_art_budgets(self):
        url = SAMPLES[0]
        ec = qrcode.constants.ERROR_CORRECT_M
        qr = qrcode.QRCode(version=20, error_correction=ec, border=0)
        qr.add_data(util.QRData(url.encode(), mode=util.MODE_8BIT_BYTE))
        qr.make(fit=False)
        cells = positions(qr)
        parts = deinterleave(base.rs_blocks(20, ec))
        image = demo(15)
        reference = Renderer(url).symbol(image)
        for rate, limit in [(0, 0), (.25, 3), (.5, 6), (.75, 9), (1, 13)]:
            with self.subTest(rate=rate):
                renderer = Renderer(url, ecc_rate=rate)
                symbol = renderer.symbol(image)
                diff = (reference ^ symbol).ravel()
                words = diff[cells].any(axis=1)
                self.assertEqual(diff.sum(), diff[cells].sum())
                self.assertEqual(renderer.budget, 16 * limit)
                self.assertTrue(all(words[part].sum() <= limit for part in parts))
                self.assertEqual(bool(words.any()), rate > 0)
                self.assertTrue(readable(renderer.raster(symbol), url))
                _, fallback, changed = renderer.render(image)
                self.assertFalse(fallback)
                self.assertEqual(changed, words.sum())

    def test_ecc_defaults(self):
        default = Renderer(SAMPLES[0], mode='ecc', level='H')
        self.assertEqual(default.budget, 175)
        plain = Renderer(SAMPLES[0], mode='ecc', level='H', ecc_rate=0)
        np.testing.assert_array_equal(plain.symbol(demo(0)).ravel(), plain.base)

    def test_invalid_rates(self):
        for rate in (-.1, 1.01, float('nan')):
            with self.assertRaises(ValueError):
                Renderer(SAMPLES[0], ecc_rate=rate)

    def test_parallel_order(self):
        renderer = Renderer(SAMPLES[0], ecc_rate=.5)
        images = [demo(i) for i in range(12)]
        expected = list(ordered_map(renderer.symbol, images, 1))
        actual = list(ordered_map(renderer.symbol, images, 4))
        np.testing.assert_array_equal(actual, expected)

    def test_video_matches_independent_frames(self):
        args = ['main.py', '--demo', '--ecc-rate', '0.5', '--size', '630',
                '--seconds', '0.6', '--workers', '2']
        renderer = Renderer(SAMPLES[0], size=630, ecc_rate=.5)
        with TemporaryDirectory() as directory, patch('main.ROOT', Path(directory)):
            with patch('sys.argv', args):
                main()
            video = Path(directory) / 'output' / 'demo_v20M_art_630_ecc50_0.6s_play.mp4'
            with av.open(str(video)) as saved:
                for i, frame in zip(range(18), saved.decode(video=0), strict=True):
                    expected, _, _ = renderer.render(demo(i))
                    np.testing.assert_array_equal(frame.to_ndarray(format='gray'), expected)


class SpatialTests(unittest.TestCase):
    def test_polarity_and_local_tone(self):
        gray = np.zeros((17,17), np.int16)
        gray[:,9:] = 255
        gray[4,3] = 255
        active = np.ones_like(gray, bool)
        active[0] = False
        edges = importance(gray, active)
        np.testing.assert_array_equal(edges, importance(255-gray, active))
        self.assertGreater(edges[4,3], edges[5,8])
        self.assertEqual(edges[5,8], edges[5,9])
        self.assertEqual(edges[0].sum(), 0)
        code = gray.astype(bool)
        code[10:13,2:5] = True
        code[11,13] = False
        score = gains(gray, active, edges, code.ravel())
        np.testing.assert_array_equal(score, gains(255-gray, active, edges, ~code.ravel()))
        self.assertGreater(score.reshape(gray.shape)[11,3],score.reshape(gray.shape)[11,13])

    def test_protect_both_sides_of_outline(self):
        gray = np.zeros((97,97),np.uint8)
        gray[12:85,21:80] = 255
        gray[21:78,32:64] = 0
        gray[35:55,40] = 255
        img = Image.fromarray(gray)
        ordinary = Renderer(SAMPLES[0])
        spatial = Renderer(SAMPLES[0],spatial=True)
        for image in (img,ImageOps.invert(img)):
            want = np.asarray(image)<128
            border = importance(np.asarray(image,dtype=np.int16),np.ones_like(want))>0
            for side in (want,~want):
                mask = border & side
                old = np.mean(ordinary.symbol(image)[mask]==want[mask])
                new = np.mean(spatial.symbol(image)[mask]==want[mask])
                self.assertGreater(new, old+.1)

    def test_spatial_parity_and_word_limits(self):
        for v, level in [(5,'L'),(20,'M'),(10,'H')]:
            with self.subTest(version=v):
                url = SAMPLES[0]
                ec = getattr(qrcode.constants,'ERROR_CORRECT_'+level)
                qr = qrcode.QRCode(version=v,error_correction=ec,border=0)
                qr.add_data(util.QRData(url.encode(),mode=util.MODE_8BIT_BYTE))
                qr.make(fit=False)
                cells = positions(qr)
                blocks = base.rs_blocks(v,ec)
                parts = deinterleave(blocks)
                image = demo(13,(9,16))
                engine = Renderer(url,v,level=level,spatial=True)
                reference = engine.symbol(image).ravel()
                _,region = engine._fit(image)
                np.testing.assert_array_equal(reference,engine.reference(engine.target(image),region))
                diff = reference ^ engine.base
                self.assertEqual(diff.sum(), diff[cells].sum())
                raw = np.packbits(diff[cells]) ^ np.array(qr.data_cache,np.uint8)
                buf = util.BitBuffer()
                initial = []
                for block,part in zip(blocks,parts):
                    for index in part[:block.data_count]:
                        buf.put(int(raw[index]),8)
                        initial.append(qr.data_cache[index])
                frozen = len(url.encode())+(3 if v>=10 else 2)
                self.assertEqual(buf.buffer[:frozen], initial[:frozen])
                np.testing.assert_array_equal(raw, util.create_bytes(buf,blocks))
                for rate in (.5,1):
                    renderer = Renderer(url,v,level=level,ecc_rate=rate,spatial=True)
                    result, changed = renderer._symbol(image)
                    diff = result.ravel() ^ reference
                    words = diff[cells].any(axis=1)
                    self.assertEqual(diff.sum(),diff[cells].sum())
                    self.assertEqual(words.sum(),changed)
                    for b,part in zip(blocks,parts):
                        self.assertLessEqual(words[part].sum(),int(rate*((b.total_count-b.data_count)//2)))
                    self.assertTrue(readable(renderer.raster(result),url))

    def test_spatial_video_is_frame_local(self):
        engine = Renderer(SAMPLES[0],size=630,spatial=True,ecc_rate=.5)
        with TemporaryDirectory() as directory, patch('main.ROOT',Path(directory)):
            args = ['main.py','--demo','--spatial','--size','630','--seconds','0.3',
                    '--workers','3','--ecc-rate','0.5']
            with patch('sys.argv',args):
                main()
            path = Path(directory)/'output'/'demo_v20M_art_630_spatial_ecc50_0.3s_play.mp4'
            with av.open(str(path)) as video:
                for i, frame in zip(range(9),video.decode(video=0),strict=True):
                    expected = engine.render(demo(i))[0]
                    np.testing.assert_array_equal(frame.to_ndarray(format='gray'),expected)


if __name__ == '__main__':
    unittest.main()
