# mailflow

## Recovery
After compaction or session start:
```bash
cd ~/Projects/mcp/mailflow
python3 -m pytest tests/ -q  # verify state
git log --oneline -5          # recent commits
```

## Commands
```bash
python3 -m pytest tests/ -v          # run all tests
python3 -m pytest tests/ -q          # quick summary
python3 -m mailflow.server           # start MCP server
mailflow-daemon                      # start background daemon
mailflow-doctor                      # system health check
```

## Testing
- Framework: pytest + pytest-asyncio
- Fixtures: `tests/conftest.py` (synthetic Envelope Index DB, sample .emlx)
- Pattern: `state_db` fixture creates state DB from `db/schema.sql`
- All tests run without Mail.app — synthetic data throughout
- AppleScript tests mock `subprocess.run` — no osascript executed

## Structure
```
src/mailflow/
├── server.py              # FastMCP MCP server (16 tools)
├── daemon.py              # Background daemon (FSEvents + classification pipeline)
├── protocol.py            # Unix socket IPC (daemon ↔ MCP server)
├── doctor.py              # CLI health checks + launchd management
├── core/
│   ├── sqlite_reader.py   # Mail.app Envelope Index (read-only)
│   ├── emlx_parser.py     # .emlx file parser
│   ├── applescript.py     # AppleScript bridge (write operations)
│   └── config.py          # Config + state DB paths + init_state_db
├── features/
│   ├── screener.py        # Hey-style sender quarantine
│   ├── classifier.py      # 3-tier classification (rules → behavioral → ML)
│   ├── reply_tracker.py   # Reply reminders
│   ├── search.py          # FTS5 + sqlite-vec search
│   └── llm.py             # Ollama/MLX LLM backends
└── db/
    └── schema.sql         # State database schema
```

## Conventions
- Python 3.12+, type hints on all public functions
- MCP tool output: pipe-delimited CSV for lists, structured text for details
- SQLite: WAL mode + busy_timeout=5000ms for Envelope Index reads
- State DB: single-writer (daemon), readers (MCP server)
- Shadow mode: classifier logs but doesn't move messages by default
- Optional deps (sqlite-vec, sentence-transformers, openai, mlx-lm): try/except import, graceful degradation
