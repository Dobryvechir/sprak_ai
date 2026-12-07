# word_translator

This folder holds JSON files (for example `pr20261206.json`) with a `sentences`
section. Claude adds a `word_translations` section to them: a dictionary of every
word used in the sentences of one language, translated into another language.

## JSON structure

Input (already in the file):

```json
{
  "audio": { ... },
  "sentences": {
    "nb": ["Norwegian sentence 1", "..."],
    "uk": ["Ukrainian sentence 1", "..."]
  }
}
```

Output (section added by Claude; everything else stays unchanged):

```json
"word_translations": {
  "nb_uk": {
    "er": "є",
    "dyr": "звір, дорогий"
  }
}
```

- The key `nb_uk` is `<source language>_<target language>`.
- Each key inside it is one word from the source sentences. Words are in lower case
  and sorted alphabetically.
- Each value is the translation. When a word has several translations, they are
  separated by a comma and one space: `"звір, дорогий"`.

## Rules for the translation

1. Take **every** unique word from `sentences.<source>`. Split on anything that
   is not a letter, so you skip punctuation and numbers. Lower-case each word.
2. Translate each word into the target language. Use the context first: look at
   the sentences that contain the word and at the matching sentence (same index)
   in `sentences.<target>`, if it exists. Put the meaning from the context first,
   then add other common meanings.
3. Proper names are translated with a capital letter (`jesus` → `Ісус`).
4. Function words with no direct equivalent get a short explanation in
   parentheses (`å` → `(частка інфінітива)`).
5. Keep the file's formatting: UTF-8 without `\u` escapes, 2-space indent and a
   final newline. If `word_translations` already exists, add or replace only the
   language pair you were asked for, and keep the other pairs.
6. Check that every word from the sentences has a translation and that there are
   no extra keys.

## Example prompts for Claude

```
Read pr20261206.json in this folder and follow Readme.md: add
word_translations "nb_uk" (Norwegian -> Ukrainian) for all words in sentences.nb.
```

```
Follow Readme.md for every JSON file in this folder that has no
word_translations.nb_uk yet.
```

```
Follow Readme.md for prekke20261213.json, but make "nb_en" (Norwegian -> English).
```
