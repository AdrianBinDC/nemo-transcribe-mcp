# Tool reference

All `path` inputs accept a local audio file or a YouTube link. Long-running tools wait up to `wait_seconds` (default 25), then return a job id if the work is still running.

For a full-episode summary or topics list, call `transcribe` (prefer `style clean`), then summarize from `get_job_result` text. Do not use `ask_about_audio` for that workflow: it answers one short question about a clip or known range and does not auto-chunk long files. `transcribe` and `translate` cut long audio at pauses and send pieces.

## Transcription and understanding

### `transcribe`

```text
transcribe(path, speakers=0, style="verbatim", wait_seconds=25)
```

Returns a transcript or a job id. Prefer this for full-episode summary or topics (then summarize the transcript text).

| Input          | Values                                            | Notes                                                                                           |
| -------------- | ------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `path`         | Local file or YouTube link                        | Required                                                                                        |
| `speakers`     | `0` or `2`–`8`                                    | Any value from 2 to 8 enables cross-chunk speaker matching; the model finds the actual speakers |
| `style`        | `verbatim`, `clean`, `technical`, `raw_dictation` | Defaults to `verbatim`                                                                          |
| `wait_seconds` | Number, at least `0`                              | Defaults to `25`                                                                                |

Styles:

- `verbatim` keeps fillers and repetitions.
- `clean` drops fillers and accidental repetitions while keeping the remaining wording unchanged.
- `technical` preserves emails, URLs, file paths, commands, and IDs exactly. It cannot be combined with speaker labels.
- `raw_dictation` has no punctuation and writes numbers as spoken words.

### `translate`

```text
translate(path, target_language="", source_language="", wait_seconds=25)
```

Returns a translation or a job id. Exactly one side must be English; English-to-English is rejected. If `source_language` is empty, the server detects it from the audio. `target_language` defaults to `NEMOTRON_TARGET_LANGUAGE`.

### `ask_about_audio`

```text
ask_about_audio(path, question, start=None, end=None, show_reasoning=False, wait_seconds=25)
```

Returns an answer or a job id. Use for one short question about a clip or a known time range—not for full-episode summary or topics (use `transcribe` first). Pass both `start` and `end`, or neither; they are times in seconds. Does not auto-chunk: the selected span can be at most about 59 minutes. Set `show_reasoning` to include the model's reasoning before the answer. Audio Q&A was only evaluated in English.

### `identify_language`

```text
identify_language(path, candidates=None, label_set="fleurs", clip_seconds=10, wait_seconds=25)
```

Returns one language label, such as `en_us`. The server listens to about 10 seconds of speech by default, skipping leading silence. `clip_seconds` can be from 1 to 30. `label_set` is `fleurs` (default) or `voxlingua`; when `candidates` is provided, it is used instead. Pass `candidates` to restrict the answer to a chosen set of labels.

### `list_languages`

```text
list_languages()
```

Returns the language matrix, including support level, translation eligibility, and language-ID reliability. See [languages.md](languages.md).

## Jobs

### `get_job_status`

```text
get_job_status(job_id, wait_seconds=0)
```

Returns the job state and progress. `wait_seconds` can be from 0 to 45. Agents should report status rather than poll in a loop.

### `get_job_result`

```text
get_job_result(job_id, format="text", offset=0, limit=8000)
```

Returns a slice of the result text. When more text remains, the response includes the total length and next offset. Only `format="text"` is stored.

### `list_jobs`

```text
list_jobs(state="", limit=20)
```

Returns recent jobs, newest first. Filter by `state` or use it to recover a job id.

### `cancel_job`

```text
cancel_job(job_id)
```

Stops a job. Pieces that already finished remain readable through `get_job_result`.

### Job workflow

1. Call a long-running tool. It waits up to 25 seconds by default.
2. If it returns a job id, tell the user and call `get_job_status` when needed.
3. Call `get_job_result` when the job is done. Use `offset` and `limit` to page through long results.

Repeat requests can return cached results. An interrupted job resumes from its completed pieces when requested again.

## Output examples

The same sentence from a 5-minute business-news clip:

| Call                          | Output                                                                                                                                         |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `transcribe`, `verbatim`      | That's according to earnings calls this week at both UPS and Fed Ex, some of the biggest players in this space                                 |
| `transcribe`, `raw_dictation` | that's according to earnings calls this week at both ups and fedex some of the biggest players in this space                                   |
| `translate` to French         | Selon les conférences téléphoniques sur les résultats de cette semaine chez UPS et FedEx, deux des acteurs les plus importants dans ce secteur |
| `identify_language`           | `en_us`                                                                                                                                        |
