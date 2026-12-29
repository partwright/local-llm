//! Which of several languages is spoken: tinyasr hears exactly one, so tinylid names it from the
//! first seconds. The steps and thresholds are Telegram's (DictationLid.java, 2026-12-29); why the
//! start language keeps its place and "other" does not count: local-llm's docs/speech.md.

use tinyasr::lid::{Mode, Model};

const RATE: usize = tinyasr::SAMPLE_RATE as usize;
/// Speech heard (s, pauses cut) at which tinylid is asked, and how sure it has to be there.
const STEPS: [(usize, f32); 5] = [(1, 0.85), (2, 0.75), (5, 0.6), (10, 0.5), (20, 0.5)];
/// Once it left the start language, another needs this much, so close ones do not flip.
const SWITCH: f32 = 0.8;
/// The voice detector hears all the audio again each time, so not on every frame.
const RECHECK: usize = RATE / 5;

/// Keeps the audio until the last step, to be recognised again in another language.
pub struct Picker {
    audio: Vec<f32>,
    step: usize,
    next: usize,
    lang: String,
    left: bool,
    done: bool,
}

impl Picker {
    pub fn new(start: &str) -> Picker {
        Picker { audio: Vec::new(), step: 0, next: STEPS[0].0 * RATE, lang: start.into(), left: false, done: false }
    }

    pub fn audio(&self) -> &[f32] {
        &self.audio
    }

    /// The language to go on in, when these samples showed it is another; `last` asks once more.
    pub fn hear(&mut self, model: &Model, codes: &[String], samples: &[f32], last: bool) -> Option<String> {
        if self.done {
            return None;
        }
        self.audio.extend_from_slice(samples);
        if self.audio.len() < self.next && !last {
            return None;
        }
        let speech = model.speech(&self.audio)?;
        let due = STEPS[self.step].0 * RATE;
        if speech.len() < due && !last {
            self.next = self.audio.len() + (due - speech.len()).max(RECHECK);
            return None;
        }
        let allowed: Vec<&str> = codes.iter().map(String::as_str).collect();
        let probs = model.restrict(&model.predict_parallel(&speech, Mode::Fast), &allowed);
        let (code, p) = likeliest(model.languages(), &probs, codes)?;
        let verdict = self.accepts(code, p, speech.len()).then(|| code.to_string());
        if let Some(code) = &verdict {
            (self.lang, self.left) = (code.clone(), true);
        }
        match STEPS.iter().position(|&(s, _)| s * RATE > speech.len()) {
            Some(step) => {
                self.step = step;
                self.next = self.audio.len() + (STEPS[step].0 * RATE - speech.len()).max(RECHECK);
            }
            None => self.done = true,
        }
        verdict
    }

    fn accepts(&self, code: &str, p: f32, speech: usize) -> bool {
        let Some(&(_, least)) = STEPS.iter().rev().find(|&&(s, _)| speech >= s * RATE) else {
            return false;
        };
        code != self.lang && p >= if self.left { SWITCH.max(least) } else { least }
    }
}

/// The likeliest of `codes` and its share among them alone: accented speech is mostly "other".
fn likeliest<'a>(known: &[String], probs: &[f32], codes: &'a [String]) -> Option<(&'a str, f32)> {
    let of = |code: &String| known.iter().position(|k| k.eq_ignore_ascii_case(code)).map_or(0.0, |i| probs[i]);
    let all: f32 = codes.iter().map(of).sum();
    let best = codes.iter().max_by(|a, b| of(a).total_cmp(&of(b)))?;
    (all > 0.0).then(|| (best.as_str(), of(best) / all))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_window_has_to_be_surer() {
        let picker = Picker::new("ru");
        assert!(!picker.accepts("en", 0.99, RATE / 2));
        assert!(!picker.accepts("en", 0.8, RATE));
        assert!(picker.accepts("en", 0.8, 2 * RATE));
        assert!(picker.accepts("en", 0.55, 12 * RATE));
        assert!(!picker.accepts("ru", 0.99, 12 * RATE));
    }

    #[test]
    fn a_picked_language_holds_against_a_less_sure_one() {
        let picker = Picker { left: true, ..Picker::new("en") };
        assert!(!picker.accepts("ru", 0.7, 12 * RATE));
        assert!(picker.accepts("ru", 0.8, 12 * RATE));
    }

    #[test]
    fn other_does_not_count() {
        let strings = |all: &[&str]| all.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let (known, codes) = (strings(&["ru", "en", "other"]), strings(&["ru", "en"]));
        let (code, p) = likeliest(&known, &[0.02, 0.08, 0.9], &codes).unwrap();
        assert_eq!((code, (p * 10.0).round()), ("en", 8.0));
        assert_eq!(likeliest(&known, &[0.0, 0.0, 1.0], &codes), None);
    }
}
