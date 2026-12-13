"""Independent approximation of sm47153994 from its description, no source available."""
import numpy as np
import qrcode
from qrcode import base, util
from qrart import deinterleave, generators, positions


class DirectPadding:
    """Write target pixels to available data bits, then recompute all RS parity."""
    def __init__(self, url):
        ec = qrcode.constants.ERROR_CORRECT_M
        qr = qrcode.QRCode(version=20, error_correction=ec, border=0)
        qr.add_data(util.QRData(url.encode(), mode=util.MODE_8BIT_BYTE))
        qr.make(fit=False)
        self.base = np.asarray(qr.modules).ravel()
        cells = positions(qr)
        blocks = base.rs_blocks(20, ec)
        frozen = 3 + len(url.encode())  # byte header + URL + terminator
        self.plans = []
        for block, words in zip(blocks, deinterleave(blocks)):
            k = block.data_count
            size = block.total_count
            skip = min(frozen, k)
            frozen -= skip
            if skip == k:
                continue
            # Precompute one valid data+parity XOR for each byte delta.
            tables = []
            for row in range(skip, k):
                values = [0]
                for vector in reversed(generators(k, size-k)[8*row:8*(row+1)]):
                    values += [v ^ vector for v in values]
                tables.append(values)
            self.plans.append((cells[words].ravel(), cells[words[skip:k]].ravel(), tables))
        self.noise = np.random.default_rng(47153994).random((73, 97)) < .125

    def __call__(self, frame):
        image = frame.to_ndarray(format='gray', width=97, height=73)
        result = self.base.copy()
        target = np.rot90(result.reshape(97,97), -1).copy()
        target[12:85] = (image < 128) ^ self.noise
        delta = np.rot90(target).ravel() ^ self.base
        for loc, writable, tables in self.plans:
            change = 0
            for table, byte in zip(tables, np.packbits(delta[writable])):
                change ^= table[byte]
            bits = np.frombuffer(change.to_bytes(len(loc)//8, 'big'), np.uint8)
            result[loc] ^= np.unpackbits(bits).astype(bool)
        return np.where(np.rot90(result.reshape(97,97), -1), 0, 255).astype(np.uint8)
