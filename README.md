# mailflow

A power layer for macOS Mail.app — bringing features from Hey.com, Superhuman, and Shortwave to your native email client via Claude Code.

## What it does

mailflow is an MCP server that gives Claude Code deep access to your macOS Mail.app. Instead of switching to a proprietary email client, it adds smart features on top of your existing setup:

- **Screener** — First-time sender quarantine (inspired by Hey.com). Unknown senders are held for review; you approve or block them.
- **Split Inbox** — 3-tier email classification: header rules, behavioral scoring, and ML. Automatically categorizes emails as VIP, newsletter, receipt, notification, personal, or work.
- **Reply Tracker** — Conditional "if no reply" reminders (inspired by Superhuman). Tracks sent emails and surfaces unanswered threads after a configurable window.
- **Search** — Dual search engine: SQLite FTS5 for keyword search + sqlite-vec for semantic vector search. Progressive indexing with background backfill.
- **AI Triage** — Local LLM integration via Ollama or MLX for offline summarization and action item extraction. When used through Claude Code, Claude itself handles the AI tasks.

## Architecture

```
┌─────────────────────────┐     Unix Socket     ┌──────────────────────┐
│   mailflow-daemon       │<------------------->│   MCP Server         │
│   (long-running)        │                     │   (FastMCP v3.0)     │
│                         │                     │                      │
│ - FSEvents watcher      │                     │ - 16 MCP tools       │
│ - Classification engine │  state_db (WAL)     │ - Reads mail_db      │
│ - Reply tracker         │<------------------->│ - Reads state_db     │
│ - Embedding indexer     │  (daemon = sole     │ - Routes writes to   │
│ - AppleScript executor  │   writer)           │   daemon             │
└─────────────────────────┘                     └──────────────────────┘
         |                                               |
         v                                               v
  ~/Library/Mail/V10/                            Claude Code (you)
  (read-only access)
```

**Hybrid read/write**: SQLite for fast reads (~20ms), AppleScript for writes to any mailbox. No dependency on Apple's limited MailKit extension API.

## Requirements

- macOS 12+ (Monterey or later)
- Python 3.12+
- macOS Mail.app configured with at least one email account
- Full Disk Access granted to Terminal (System Settings > Privacy & Security > Full Disk Access)
- [Claude Code](https://claude.ai/claude-code) for the MCP interface

## Installation

```bash
# Clone the repository
git clone https://github.com/kevvykevwin/mailflow.git
cd mailflow

# Install with pip (or uv)
pip install -e .

# For development
pip install -e ".[dev]"

# Optional: local LLM support
pip install -e ".[ollama]"  # Ollama via OpenAI client
pip install -e ".[mlx]"     # Apple Silicon MLX inference
```

### Grant Full Disk Access

mailflow reads Mail.app's SQLite database directly. This requires Full Disk Access:

1. Open **System Settings** > **Privacy & Security** > **Full Disk Access**
2. Add **Terminal** (or your terminal app: iTerm2, Warp, etc.)
3. Restart your terminal

### Register with Claude Code

Add to `~/.claude/settings.json`:

```json
{
  "mcpServers": {
    "mailflow": {
      "command": "python3",
      "args": ["-m", "mailflow.server"]
    }
  }
}
```

### Start the daemon (optional, needed for write operations)

```bash
mailflow-daemon
```

The daemon watches for new emails via FSEvents and handles write operations (move, approve, block). Read-only tools work without it.

## Usage

Once registered, ask Claude naturally:

```
"Show my screening queue"
"What emails are unanswered?"
"Search for emails about the Q3 budget"
"Approve sender alice@example.com"
"Classify message #12345"
"Show my email stats"
"What needs my attention?" (priority inbox)
```

### Available Tools

| Tool | Type | Description |
|------|------|-------------|
| `list_emails` | READ | Browse emails with mailbox/unread filters |
| `get_email` | READ | Full metadata for a single message |
| `search` | READ | FTS5 keyword search with sender/date filters |
| `get_screening_queue_tool` | READ | First-time senders awaiting review |
| `get_unanswered_tool` | READ | Sent emails without replies |
| `get_priority_inbox` | READ | Triage overview: VIP + overdue + screening |
| `get_stats` | READ | System health across all features |
| `summarize_thread` | READ | AI summary (local LLM or Claude fallback) |
| `get_action_items` | READ | Extract action items from email |
| `approve_sender_tool` | WRITE | Allow a sender through the screener |
| `block_sender_tool` | WRITE | Block a sender permanently |
| `move_message` | WRITE | Move email to any mailbox (via daemon) |
| `classify_message_tool` | WRITE | Run 3-tier classification pipeline |
| `mark_replied_tool` | WRITE | Mark a tracked email as replied |
| `reclassify` | WRITE | Correct a classification (feeds ML training) |
| `set_reminder_window` | CONFIG | Set reply reminder window (global or per-sender) |

## How Classification Works

```
Tier 1: Header rules (<0.1ms) — 95% of emails
  ├── Newsletter: List-Unsubscribe + Precedence + ESP fingerprints
  ├── Receipt: subject regex + known transactional domains
  ├── Notification: noreply pattern + keyword matching
  └── Direct addressing: To vs CC vs BCC priority signal

Tier 2: Behavioral scoring (<1ms)
  ├── Reply rate (how often you reply to this sender)
  ├── Recency-weighted frequency (exponential decay)
  └── Contact book membership

Tier 3: scikit-learn (activates after 50+ user corrections)
  └── TF-IDF + LogisticRegression trained on YOUR corrections
```

The classifier starts in **shadow mode** — it classifies but doesn't move messages until you review and trust the results.

## Optional: Local LLM

For offline AI features (summarization, action items, priority scoring), install Ollama:

```bash
# Install Ollama (https://ollama.com)
brew install ollama

# Pull a model (auto-selected based on your RAM)
ollama pull qwen3:8b          # 6-8GB RAM
ollama pull qwen3:14b         # 10-12GB RAM
ollama pull qwen3.5:35b-a3b   # 22GB+ RAM (MoE, best quality)

# Start Ollama
ollama serve
```

When used through Claude Code, Claude handles AI tasks directly — no local LLM needed for the interactive path.

## Development

```bash
# Run tests
python3 -m pytest tests/ -v

# Run tests with coverage
python3 -m pytest tests/ --cov=mailflow

# Current stats: 335 tests, 0.5s
```

### Project Structure

```
src/mailflow/
├── server.py              # FastMCP server (16 tools)
├── daemon.py              # Background daemon (FSEvents + IPC)
├── protocol.py            # Unix socket IPC protocol
├── core/
│   ├── sqlite_reader.py   # Mail.app Envelope Index reader
│   ├── emlx_parser.py     # .emlx file parser
│   ├── applescript.py     # AppleScript bridge
│   └── config.py          # Configuration manager
├── features/
│   ├── screener.py        # Hey-style sender quarantine
│   ├── classifier.py      # 3-tier classification
│   ├── reply_tracker.py   # Reply reminders
│   ├── search.py          # FTS5 + vector search
│   └── llm.py             # Ollama/MLX backends
└── db/
    └── schema.sql         # State database schema
```

## Tech Stack

- **Python 3.12+** with type hints throughout
- **FastMCP** for MCP server framework
- **SQLite FTS5** for full-text search (built-in, no deps)
- **sqlite-vec** for semantic vector search (optional)
- **sentence-transformers** with nomic-embed-text-v1.5 for embeddings (optional)
- **Ollama 0.19** (MLX backend on Apple Silicon) or **mlx-lm** for local LLM (optional)
- **scikit-learn** for ML classification (activates after training)
- **watchdog** for FSEvents file system monitoring

## License

MIT
