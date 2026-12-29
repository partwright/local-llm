# Which language is spoken

**Conclusion (2026-12-29): start in the main language, let tinylid leave it, ignore its "other".**
Over 177 dictations of up to 30 s by one accented bilingual speaker (101 Russian, 76 English) the
words that differ from GigaAM's fall from 23.9 % (Russian alone) to 19.0 %; the better of the two
languages for every clip, known in advance, gives 18.1 %. GigaAM is a reference, not the truth.

## The cost of a wrong language is lopsided

| spoken  | tinyasr fixed to Russian | fixed to English |
|---------|--------------------------|------------------|
| Russian | 15.7 %                   | 100.6 %          |
| English | 35.3 %                   | 22.9 %           |

Fixed to Russian, tinyasr still writes English in Latin letters: 2 of 76 clips came out Cyrillic. So
waiting in Russian costs some words, a false switch to English costs all of them.

## Policies

Checks at 1, 2, 5, 10 and 20 s of speech with Telegram's thresholds (85, 75, 60, 50, 50 %), 80 % to
leave a picked language; simulated on tinylid's scores at those points.

| policy                        | Russian | English | all    | switched | median switch |
|-------------------------------|---------|---------|--------|----------|---------------|
| Russian alone                 | 15.7 %  | 35.3 %  | 23.9 % | 0        |               |
| Telegram's, "other" counted   | 15.7 %  | 31.5 %  | 22.4 % | 9        | 12.0 s        |
| **the same without "other"**  | 15.7 %  | 23.4 %  | 19.0 % | 57       | 3.0 s         |
| checks at 1 and 2 s only      | 15.7 %  | 28.8 %  | 21.2 % | 31       | 2.3 s         |
| more checks (1.5 and 3 s too) | 15.7 %  | 23.5 %  | 19.0 % | 62       | 2.9 s         |

None moved a Russian clip to English. Later checks matter: at 2 s of speech tinylid's likelier of
the two was Russian for 41 of 94 English clips, at 10 s for 7 of 59. A check costs 7 ms at 1 s of
speech and 13 ms at 2 s on two big cores of an S26 Ultra; tinylid adds 8 MB to the helper's peak.

## Lost

- **Recognise the first seconds in both languages, keep the surer**: 42 of 237 clips wrong at 2 s,
  as many as tinylid, for 150 ms; joined with tinylid's score 19, but with weights fitted to the
  same clips. Worth another look if English needs to switch sooner.
- **Upstream before 2026-12-23**, the surest language at every re-decode: the text flips, the work
  doubles, and upstream removed it.

Sources: tinyasr `39021c5` (one language only), Telegram for Android's `DictationLid.java` (steps,
thresholds), Telegram Web A's `speechLid.ts` (the same).
