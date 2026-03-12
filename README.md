# View Claude Log

`viewclaudelog.py` is a tiny Python web app that renders Claude Code JSONL traces as a readable conversation timeline. Point it at any Claude session `*.jsonl` file and it serves a local HTML view with the same core UX as `viewcodexlog`.

## Features

- Conversation cards for Claude `user`, `assistant`, `queue-operation`, and `last-prompt` records.
- Smart formatting for assistant `tool_use`, user `tool_result`, thinking blocks, JSON payloads, and code snippets.
- A tool timeline for Claude tool calls with quick jump navigation.
- A secondary `/run_code_log.html` page that extracts `mcp__kernelmcp__vm_compile_c_and_upload` calls and shows git-style diffs between uploads.
- Works offline with Python stdlib only.

## Quick start

```bash
python3 viewclaudelog.py \
  -l FILE.jsonl \
  -p 8123
```

Then open `http://127.0.0.1:8123`.

To generate a static export:

```bash
python3 viewclaudelog.py -l session.jsonl -o outdir
```

If `-o` points to a directory, the script writes both `index.html` and `run_code_log.html`.

## Command reference

| Flag | Description |
| ---- | ----------- |
| `-l, --log` | Path to the Claude JSONL log (required). |
| `-p, --port` | Port for the HTTP server (default `8000`). |
| `-o, --output` | Write HTML output to this file or directory and exit. |

## Development

- Python 3.8+ recommended.
- No external dependencies.
- Quick check: `python3 -m py_compile viewclaudelog.py`
