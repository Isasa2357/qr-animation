// Based on examples/bad_apple.rs, Copyright (c) 2024 Kyle Zheng.
// MIT license, see furious-qr/LICENSE. Input: packed red channel, output: binary luma.
use fuqr::{generate_qart, matrix::Module, qart::WeightPixel, qr_code::{ECL, Mode, Version}, QrOptions};
use std::io::{self, Read, Write};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let version: usize = args[1].parse().unwrap();
    let pattern = args[2] == "pattern";
    let url = &args[3];
    let level = match version { 13 => ECL::Low, 20 => ECL::Medium, _ => panic!() };
    let opts = QrOptions::new().mode(Some(Mode::Byte)).min_version(Version(version))
        .strict_version(true).min_ecl(level).strict_ecl(true);
    let n = 4 * version + 17;
    let w = n - 4;
    let h = (w * 3 / 4) | 1;
    let top = (n - h) / 2 - 1;
    let mut red = vec![0; w*h];
    let mut weights = vec![WeightPixel::new(false, 0); n*n];
    let mut out = vec![255; n*n];
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    while input.read(&mut red[..1]).unwrap() == 1 {
        input.read_exact(&mut red[1..]).unwrap();
        for (i, &r) in red.iter().enumerate() {
            let (x, y) = (i % w, i / w);
            let bit = if !pattern {
                r < 127
            } else if r < 127 {
                (x+y)%6 != 0 || (w-1-x+y)%6 != 0
            } else {
                x%6 == y%6 || x%6 == (w-1-y)%6
            };
            weights[(n-3-x)*n + top+y] = WeightPixel::new(bit, 127);
        }
        let qr = generate_qart(url, &opts, &weights).unwrap();
        for (i, m) in qr.matrix.value.iter().enumerate() {
            let (x, y) = (i % n, i / n);
            let bit = if weights[i].weight() > 0 &&
                (m.has(Module::TIMING) || m.has(Module::ALIGNMENT)) {
                weights[i].value()
            } else {
                m.has(Module::ON)
            };
            out[x*n + (n-1-y)] = if bit { 0 } else { 255 };
        }
        output.write_all(&out).unwrap();
        output.flush().unwrap();
    }
}
