// Adapter for examples/horse.ts, Kyle Zheng, MIT (see furious-qr/LICENSE).
// The module solver is the unmodified upstream PixelArt v3.0.0.
import { PixelArt } from './furious-qr/typescript/src/extras/PixelArt.ts';
import { ByteEncoder, Module } from './furious-qr/typescript/src/furious-qr.ts';
import { once } from 'node:events';

const [v, level, history, url] = process.argv.slice(2);
const version = Number(v);
const n = version * 4 + 17;
const h = ((n * 3) / 4) | 1;
const top = (n - h) / 2 - 1;
const encoder = new ByteEncoder(url);
let fixer;
let pending = Buffer.alloc(0);
for await (const chunk of process.stdin) {
  pending = Buffer.concat([pending,chunk]);
  while (pending.length >= n*h) {
    const img = pending.subarray(0, n*h);
    pending = pending.subarray(n*h);
    // Black silhouette replaces the original horse alpha channel.
    const stencil = new Uint8Array(n*n);
    for (let y = 0; y < h; y++) for (let x = 0; x < n; x++) {
      let bit = 0;
      if (img[y*n+x] < 128) bit = 255;
      else {
        neighbors: for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x+dx, yy = y+dy;
            if (xx >= 0 && yy >= 0 && xx < n && yy < h && img[yy*n+xx] < 128) {
              bit = 254;
              break neighbors;
            }
          }
        }
      }
      stencil[(n-1-x)*n + top+y] = bit;
    }
    if (!fixer || history === 'off') fixer = new PixelArt(stencil);
    fixer.weightedStencil = stencil;
    const {matrix} = fixer.build(encoder,{version,ecl:Number(level),mask:0});
    const pixels = Buffer.alloc(n*n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++)
      pixels[x*n+n-1-y] = (matrix[y*n+x] & Module.ON) ? 0 : 255;
    if (!process.stdout.write(pixels)) await once(process.stdout,'drain');
  }
}
if (pending.length) throw Error('Truncated input');
