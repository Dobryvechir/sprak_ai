# word_collector — correcting audio-recognized Norwegian with the original manuscript

## Purpose

An audio recording (e.g. a sermon) has been transcribed automatically into a JSON file.
The presenter read from a manuscript, which is available as a `.txt` file.
Speech recognition makes mistakes (wrong words, misheard names, broken phrases), so the
Norwegian text in the JSON is improved using the manuscript, and the Ukrainian translation
is updated for every sentence whose Norwegian text was changed.

## Input files (in this folder)

| File | Content |
|------|---------|
| `<name>.json` | Result of audio recognition (e.g. `prekke20261206.json`) |
| `<name>.txt`  | Manuscript the presenter read (e.g. `prekke20261206.txt`) |

### JSON structure

```json
{
  "audio": {
    "nb": {
      "url": "...mp3",
      "audio_key": "...",
      "start_ms": [ ... one number per sentence ... ],
      "end_ms":   [ ... one number per sentence ... ]
    }
  },
  "sentences": {
    "nb": [ "Norwegian sentence 0", "Norwegian sentence 1", ... ],
    "uk": [ "Ukrainian sentence 0", "Ukrainian sentence 1", ... ]
  }
}
```

`sentences.nb[i]`, `sentences.uk[i]`, `audio.nb.start_ms[i]` and `audio.nb.end_ms[i]`
all describe the **same sentence i**.

## Output

A new file, e.g. `pr20261206.json` (the original JSON is not modified).

## Rules

1. **Do not change the structure.** Never split, merge, add or remove sentences. The number
   of entries in `nb`, `uk`, `start_ms`, `end_ms` must stay the same. Each sentence is tied
   to its audio timing. A sentence that is only a fragment (e.g. `"Vi"`, `"Og"`) stays a fragment.
2. **Copy everything else unchanged**: `audio` block, timings, URL, and every sentence that
   needs no correction. Keep the JSON format: 2-space indentation, UTF-8, no `\u` escaping,
   newline at the end.
3. **Correct Norwegian (`nb`) using the manuscript:**
   - Fix misheard words (e.g. `fredsbyrste` → `Fredsfyrste`, `Ibelen` → `Bibelen`,
     `Lensel` → `Lengsel`, `verstrollen` → `vers 12`, `klybba` → `krybben`).
   - Fix names and Bible references (`Isaksfolket` → `Israelsfolket`, `Sajas` → `Jesajas`,
     `Kolossal brev` → `Kolosserbrevet`, `Evelske` → `Himmelske`).
   - Quotations (Bible verses) that were read from the manuscript should follow the manuscript wording.
   - The presenter often **improvises** and departs from the manuscript. Where the sentence is
     clearly improvised (no matching text in the manuscript), do not replace it with manuscript
     text. Only fix obvious recognition errors so that the sentence makes sense.
   - Keep the speaker's spoken dialect forms when recognized (`sjøl`, `mista`, `lengta`, `fins`,
     `forsona`). Do not normalise them to bokmål.
   - If a sentence is unintelligible and cannot be reconstructed with confidence, leave it.
4. **Update Ukrainian (`uk`)** for every index whose `nb` was changed: translate the corrected
   Norwegian sentence. Also fix clearly wrong existing translations, for example `Lengsel`
   translated as `Скука` (it should be `прагнення`/`туга`), or a translation that does not
   match the Norwegian sentence. Fragments are translated as fragments so that the halves of a split
   sentence read together (e.g. `[108] "Det"` / `[109] "er krig."` → `"Йде"` / `"війна."`).
5. **Verify** at the end: the `audio` block is identical to the source, and the lengths of `nb`
   and `uk` are equal to the source length.

## How it was done (reusable method)

1. Print all sentences with their index: `index | nb | uk`.
2. Read the manuscript and match each sentence to the corresponding passage.
3. Write the corrections as a Python dict `{index: (new_nb or None, new_uk)}` and apply it
   with a small script that loads the source JSON, replaces only those entries, and writes
   the new file with `json.dumps(data, ensure_ascii=False, indent=2) + "\n"`.
4. Run the verification checks from rule 5.

## Prompt to reuse with Claude

> In folder `word_collector` there is `<name>.json` (audio recognition; Norwegian in
> `sentences.nb`, Ukrainian in `sentences.uk`, timings in `audio.nb`) and `<name>.txt`
> (the manuscript the presenter read). Following `Readme.md`, create `<output>.json`:
> improve the Norwegian sentences using the manuscript without splitting or merging
> sentences. Update the Ukrainian translation at the same index for every changed
> sentence, and copy everything else unchanged.
