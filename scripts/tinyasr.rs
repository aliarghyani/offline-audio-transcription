// SPDX-License-Identifier: GPL-3.0-or-later
//! Offline bridge. Each blank line ends one native iterator piece.
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::time::Instant;
use tinyasr::{Models, Transcription, DEFAULT_BEAM, SAMPLE_RATE};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 5 {
        return Err("expected ASR, VAD, mono f32le PCM, threads".into());
    }
    let threads: usize = args[4].to_str().ok_or("invalid threads")?.parse()?;
    if threads == 0 {
        return Err("invalid threads".into());
    }
    let start = Instant::now();
    let mut models = Models::load_file(&args[1], &args[2])?;
    models.set_threads(threads);
    let load = start.elapsed().as_secs_f64();

    let mut file = BufReader::new(File::open(&args[3])?);
    let mut remaining = file.get_ref().metadata()?.len();
    if remaining == 0 || remaining % 4 != 0 {
        return Err("invalid PCM size".into());
    }
    let mut out = BufWriter::new(io::stdout().lock());
    let start = Instant::now();
    let mut asr = Transcription::new(&models, "fa", DEFAULT_BEAM)?;
    let mut bytes = vec![0; SAMPLE_RATE as usize * 4];
    let mut samples = Vec::with_capacity(SAMPLE_RATE as usize);
    loop {
        let eof = remaining == 0;
        if eof {
            asr.finish();
        } else {
            let count = remaining.min(bytes.len() as u64) as usize;
            file.read_exact(&mut bytes[..count])?;
            remaining -= count as u64;
            samples.clear();
            samples.extend(bytes[..count].chunks_exact(4).map(|b| {
                f32::from_le_bytes(b.try_into().unwrap())
            }));
            asr.push(&samples);
        }
        for piece in asr.by_ref() {
            for word in piece {
                if word.text.contains(['\r', '\n']) {
                    return Err("unexpected newline in native word".into());
                }
                writeln!(out, "{}\t{}\t{}\t{}", word.start, word.end, word.join, word.text)?;
            }
            writeln!(out)?;
        }
        if eof {
            break;
        }
    }
    out.flush()?;
    writeln!(out, "END\t{}\t{}\t{}", tinyasr::version(), load, start.elapsed().as_secs_f64())?;
    out.flush()?;
    Ok(())
}
