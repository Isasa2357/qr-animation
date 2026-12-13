"""Cross-check the optimized adapters on real frames against upstream code."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np
from PIL import Image
from qrcode import QRCode, base, constants, util
from convert import Amazing, Halftone, HERE, SOURCE, URL, amzqr, hqr, square
from nico import DirectPadding
from qrart import deinterleave, positions


def check_padding(symbol):
    # Recover all codewords by unmasking with the plain QR, then have
    # qrcode 8.2 independently encode the recovered data and check parity.
    level = constants.ERROR_CORRECT_M
    qr = QRCode(version=20, error_correction=level, border=0)
    qr.add_data(util.QRData(URL.encode(), mode=util.MODE_8BIT_BYTE))
    qr.make(fit=False)
    diff = np.rot90(symbol == 0) ^ qr.modules
    actual = np.packbits(diff.ravel()[positions(qr)]) ^ np.array(qr.data_cache, np.uint8)
    blocks = base.rs_blocks(20, level)
    data = util.BitBuffer()
    for b, part in zip(blocks, deinterleave(blocks)):
        for byte in actual[part[:b.data_count]]:
            data.put(int(byte),8)
    np.testing.assert_array_equal(util.create_bytes(data, blocks), actual)


def main():
    amazing, halftone, nico = Amazing(), Halftone(), DirectPadding(URL)
    old = Path.cwd()
    with TemporaryDirectory() as tmp, av.open(str(SOURCE)) as src:
        try:
            os.chdir(tmp)  # hqr writes a fixed tmp.png
            for second in [0, 9, 14, 48, 180]:
                src.seek(second * av.time_base)
                frame = next(f for f in src.decode(video=0) if f.time >= second)
                Image.fromarray(square(frame)).save('gray.png')
                _, _, filename = amzqr.run(URL, 20, 'M', picture='gray.png', save_dir=tmp)
                with Image.open(filename) as reference:
                    expected = np.array(reference.convert('L'))[36:-36:3,36:-36:3]
                np.testing.assert_array_equal(amazing(frame), expected)
                hqr.HalftoneQrCode(URL, Path('gray.png'), Path('hq.png'),
                    mask_path=HERE/'halftone-qrcode'/'mask.png', border_width=0).run()
                expanded = cv2.resize(halftone(frame), (480,480), interpolation=cv2.INTER_NEAREST_EXACT)
                np.testing.assert_array_equal(expanded, cv2.imread('hq.png',0))
                check_padding(nico(frame))
                print('OK', second)
        finally:
            os.chdir(old)


if __name__ == '__main__':
    main()
