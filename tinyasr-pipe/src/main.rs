//! tinyasr as a child process local-llm and coderote feed over a pipe, so the GPL library stays in a
//! program of its own (local-llm's docs/speech.md).
//!
//! `tinyasr-pipe ASR.tzf.gz VAD.onnx.gz LANGS START THREADS [words]`: prints `ready` once the models load,
//! then reads frames from stdin, each a little-endian u32 count and that many f32 samples (mono,
//! 16 kHz); a count of 0 ends the audio. After every frame it prints one line: the whole text so
//! far, final words and the open ones. With `words`, the end's line is followed by one more: a JSON
//! array of the words, each `{"text","start","end","logp"}`, logp its least sure token's. Errors go to
//! stderr with exit 1.

use std::io::{self, BufRead, BufWriter, Read, Write};
use std::time::Instant;

use tinyasr::{Event, Files, Models, Options, Session, Word};

fn main() {
    if let Err(e) = run() {
        eprintln!("tinyasr-pipe: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let (asr, vad, langs, start, threads, words) = match args.as_slice() {
        [_, a, v, l, s, t] => (a, v, l, s, t, false),
        [_, a, v, l, s, t, w] if w == WORDS => (a, v, l, s, t, true),
        _ => return Err(format!("usage: tinyasr-pipe ASR.tzf.gz VAD.onnx.gz LANGS START THREADS [{WORDS}]")),
    };
    let threads: usize = threads.parse().map_err(|_| format!("threads: {threads}"))?;
    let asr = gunzip(asr)?;
    let vad = gunzip(vad)?;
    let mut models = Models::load(Files { asr: &asr, vad: &vad }).map_err(|e| format!("models: {e}"))?;
    drop((asr, vad));
    // The library's threads follow this one's affinity; mixing big and little cores is slower.
    let big = pin_to_big_cores();
    models.set_threads(if big > 0 { big.min(threads) } else { threads });

    let codes: Vec<&str> = langs.split(',').filter(|c| !c.is_empty()).collect();
    let started = Instant::now();
    // START: the language assumed until the first pick among several; empty: the first of LANGS.
    let options = Options {
        start_lang: start.clone(),
        clock: Some(Box::new(move || started.elapsed().as_secs_f64())),
        ..Options::default()
    };
    let mut session = Session::new(&models, &codes, options);
    let mut text = Text::default();

    let mut input = io::stdin().lock();
    let mut output = BufWriter::new(io::stdout().lock());
    line(&mut output, "ready")?;
    let mut samples = Vec::new();
    loop {
        let Some(count) = read_count(&mut input)? else { return Ok(()) };
        if count == 0 {
            text.apply(session.finish());
            line(&mut output, &text.render())?;
            return if words { line(&mut output, &text.json()) } else { Ok(()) };
        }
        read_samples(&mut input, count, &mut samples)?;
        text.apply(session.push(&samples));
        line(&mut output, &text.render())?;
    }
}

/// Final words, appended as they come, and the open ones, replaced by each partial.
#[derive(Default)]
struct Text {
    committed: Vec<Word>,
    open: Vec<Word>,
}

impl Text {
    fn apply(&mut self, events: Vec<Event>) {
        for event in events {
            match event {
                Event::Commit(words) => self.committed.extend(words),
                Event::Replace(words) => self.committed = words,
                Event::Partial { open, tail } => self.open = open.into_iter().chain(tail).collect(),
                Event::Language(_) | Event::Eou { .. } => {}
            }
        }
    }

    /// One line: a line break would end the protocol's line and submit the prompt.
    fn render(&self) -> String {
        let mut out = String::new();
        for word in self.committed.iter().chain(&self.open) {
            let piece = word.text.replace(['\n', '\r'], " ");
            let piece = piece.trim();
            if piece.is_empty() {
                continue;
            }
            if !out.is_empty() && !word.join {
                out.push(' ');
            }
            out.push_str(piece);
        }
        out
    }
}

/// A gzip file's one member, inflated; its sha256 was checked at download, so its CRC is not.
const WORDS: &str = "words";

impl Text {
    fn json(&self) -> String {
        let items: Vec<String> = self
            .committed
            .iter()
            .chain(&self.open)
            .filter(|w| !w.text.trim().is_empty())
            .map(|w| {
                format!(
                    "{{\"text\":\"{}\",\"start\":{:.2},\"end\":{:.2},\"logp\":{:.4}}}",
                    escape(w.text.trim()),
                    w.start,
                    w.end,
                    w.logp
                )
            })
            .collect();
        format!("[{}]", items.join(","))
    }
}

fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn gunzip(path: &str) -> Result<Vec<u8>, String> {
    let file = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let body = gzip_body(&file).ok_or_else(|| format!("{path}: not gzip"))?;
    miniz_oxide::inflate::decompress_to_vec(body).map_err(|e| format!("{path}: {e:?}"))
}

/// The deflate stream after RFC 1952's header and before its 8-byte trailer.
fn gzip_body(file: &[u8]) -> Option<&[u8]> {
    const FEXTRA: u8 = 4;
    const FNAME: u8 = 8;
    const FCOMMENT: u8 = 16;
    const FHCRC: u8 = 2;
    if file.len() < 18 || file[..3] != [0x1f, 0x8b, 8] {
        return None;
    }
    let flags = file[3];
    let mut at = 10;
    if flags & FEXTRA != 0 {
        at += 2 + u16::from_le_bytes([*file.get(at)?, *file.get(at + 1)?]) as usize;
    }
    for field in [FNAME, FCOMMENT] {
        if flags & field != 0 {
            at += file.get(at..)?.iter().position(|&b| b == 0)? + 1;
        }
    }
    if flags & FHCRC != 0 {
        at += 2;
    }
    file.get(at..file.len().checked_sub(8)?)
}

/// None at the end of input: the app went away without finishing.
fn read_count(input: &mut impl BufRead) -> Result<Option<usize>, String> {
    let mut head = [0u8; 4];
    match input.read_exact(&mut head) {
        Ok(()) => Ok(Some(u32::from_le_bytes(head) as usize)),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(None),
        Err(e) => Err(format!("stdin: {e}")),
    }
}

fn read_samples(input: &mut impl Read, count: usize, samples: &mut Vec<f32>) -> Result<(), String> {
    if count > MAX_FRAME {
        return Err(format!("a frame of {count} samples"));
    }
    let mut bytes = vec![0u8; count * 4];
    input.read_exact(&mut bytes).map_err(|e| format!("stdin: {e}"))?;
    samples.clear();
    samples.extend(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
    Ok(())
}

fn line(output: &mut impl Write, text: &str) -> Result<(), String> {
    writeln!(output, "{text}").and_then(|()| output.flush()).map_err(|e| format!("stdout: {e}"))
}

/// macOS gives no affinity call: the scheduler keeps the threads on performance cores itself.
#[cfg(not(target_os = "linux"))]
fn pin_to_big_cores() -> usize {
    0
}

/// Pins this thread to the cores within a tenth of the fastest one's capacity, as tinyasr.h
/// advises; returns how many, 0 when the kernel does not say.
#[cfg(target_os = "linux")]
fn pin_to_big_cores() -> usize {
    let capacity: Vec<u32> = (0..)
        .map_while(|cpu| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity")).ok())
        .map(|s| s.trim().parse().unwrap_or(0))
        .collect();
    let max = capacity.iter().copied().max().unwrap_or(0);
    if max == 0 {
        return 0;
    }
    // The kernel's cpu_set_t: a bit per CPU, 1024 of them.
    let mut set = [0u64; 16];
    let mut big = 0;
    for (cpu, &c) in capacity.iter().enumerate().take(set.len() * 64) {
        if c * 10 >= max * 9 {
            set[cpu / 64] |= 1 << (cpu % 64);
            big += 1;
        }
    }
    // SAFETY: the set outlives the call, which only reads its size in bytes.
    if unsafe { sched_setaffinity(0, std::mem::size_of_val(&set), set.as_ptr()) } != 0 {
        return 0;
    }
    big
}

// musl's, which std already links; the libc crate would bring a build script.
#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn sched_setaffinity(pid: i32, size: usize, set: *const u64) -> i32;
}

// Ten seconds of audio; the app sends a tenth of a second at a time.
const MAX_FRAME: usize = 160_000;

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, logp: f32) -> Word {
        Word { text: text.into(), start: 1.0, end: 1.5, join: false, logp }
    }

    #[test]
    fn the_words_line_is_json_with_each_doubt() {
        let text = Text { committed: vec![word("Он сказал \"да\",", -0.25)], open: vec![word(" ", 0.0), word("\\x", -1.0)] };
        assert_eq!(
            text.json(),
            r#"[{"text":"Он сказал \"да\",","start":1.00,"end":1.50,"logp":-0.2500},{"text":"\\x","start":1.00,"end":1.50,"logp":-1.0000}]"#
        );
    }
}
