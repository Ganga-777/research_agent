# AI Research Assistant

Enter a topic or question. The agent plans the research, searches the web, compares what it finds and
writes a structured report in which every citation links to a page it really visited. Reports are saved
and can be downloaded as Markdown.

| Part | Technology |
| --- | --- |
| AI model | Google Gemini (`gemini-3.5-flash-lite`, see the note below) |
| Agent workflow | LangGraph |
| Web search | Tavily |
| Backend | FastAPI |
| Dashboard | Streamlit |
| Storage | SQLite |

> **Why not Gemini 2.5 Flash?** Google shut it down on 1 December 2026 and names `gemini-3.5-flash-lite` as
> the replacement. To use another model, set `GEMINI_MODEL` in `.env`.

## Run it on Windows

You need Python 3.11 or newer. These steps use 3.13. If `py -0` does not list it, install it with
`winget install Python.Python.3.13`.

Open PowerShell in this folder and run each command once:

```powershell
py -3.13 -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

```powershell
notepad .env
```

Paste your two free keys into `.env` and save it:

- `GEMINI_API_KEY` from <https://aistudio.google.com/apikey>
- `TAVILY_API_KEY` from <https://app.tavily.com>

From then on, this one command starts everything:

```powershell
.\.venv\Scripts\python.exe run.py
```

Open <http://localhost:8501>. Press Ctrl+C in PowerShell to stop.

## Settings

Set these in `.env`, or as environment variables on a server. Environment variables win over `.env`.

| Name | Needed | Meaning |
| --- | --- | --- |
| `GEMINI_API_KEY` | Yes | Gemini API key |
| `TAVILY_API_KEY` | Recommended | Without it, Tavily allows only a few searches before it makes you wait |
| `GEMINI_MODEL` | No | Default `gemini-3.5-flash-lite` |
| `GEMINI_FALLBACK_MODEL` | No | Asked when the main model is overloaded or out of quota. Default `gemini-3.1-flash-lite` |
| `DATABASE_PATH` | No | Default `data/research.db` |
| `APP_PASSWORD` | When public | Asks visitors for a password |
| `FRONTEND_HOST` | No | Default `127.0.0.1`, this computer only. Use `0.0.0.0` to accept outside visitors |
| `PORT`, `BACKEND_PORT` | No | Default `8501` and `8000` |

## How it works

```
Question -> Plan -> Web search -> Collect -> Analyze -> Write report -> Save -> Display
            Gemini  Tavily        Python     Gemini     Gemini          SQLite  Streamlit
```

```
backend/
  main.py       API endpoints, input checks, background runs
  agent.py      LangGraph workflow, Gemini prompts, report formatting
  search.py     Tavily search and source collection
  database.py   SQLite storage
frontend/
  app.py        Streamlit dashboard
tests/          Tests that need no keys and no internet
deploy/         systemd service for Ubuntu
render.yaml     Render configuration
run.py          Starts the backend and the dashboard together
```

**Against invented facts and sources**

- Gemini refers to sources only by number. The code attaches the real URLs.
- Citation numbers without a matching source, and any URL the model writes itself, are removed.
- Findings without a real source are dropped before the report is written.
- Every report has a section for missing or uncertain information.

These checks prove that each cited page exists and was read. They cannot prove that the model understood it
correctly, so open the source before you rely on an important claim.

**Security**

- Keys are read from the environment and are never sent to the browser. The dashboard process does not
  receive them.
- The API listens on `127.0.0.1` only. Visitors reach nothing but the dashboard.
- Input is limited to 500 characters, and at most two research runs can be active at once.
- Temporary Gemini and Tavily failures are retried, then a second Gemini model is tried. Lasting failures
  show a plain explanation.

### API

| Method and path | Purpose |
| --- | --- |
| `GET /health` | Health check: database state and whether keys are set |
| `POST /api/research` | Start research, body `{"question": "..."}`. Returns an id |
| `GET /api/research` | Research history |
| `GET /api/research/{id}` | Progress or finished report |
| `GET /api/research/{id}/download` | Report as a Markdown file |

Interactive API docs are at <http://127.0.0.1:8000/docs> while the app runs.

### Tests

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
```

```powershell
.\.venv\Scripts\python.exe -m pytest tests
```

## Deploy to the cloud

| | Render free | Oracle Cloud Always Free |
| --- | --- | --- |
| Effort | A few clicks | About 30 minutes, some Linux |
| Saved reports | **Lost** on every restart, redeploy or sleep | Kept |
| Sleeps when idle | After 15 minutes, then about a minute to wake | No |

### Render

1. Put this folder in a GitHub repository of its own, with `render.yaml` at the top level. Create an empty
   private repository on GitHub, then run the following with your own address. `.gitignore` keeps `.env` out.

   ```powershell
   git init -b main; git add .; git commit -m "AI Research Assistant"
   ```

   ```powershell
   git remote add origin https://github.com/YOUR-NAME/ai-research-agent.git; git push -u origin main
   ```

2. In the [Render dashboard](https://dashboard.render.com) choose **New > Blueprint** and pick the repository.
3. Enter `GEMINI_API_KEY` and `TAVILY_API_KEY` when asked, then apply.
4. Render creates a random `APP_PASSWORD`. Find it under **Environment** in the service and use it to sign in.

Render's health check uses `/_stcore/health`, the dashboard's own endpoint. If the API stops, `run.py` exits
and Render restarts the service.

Free services have no permanent disk, so download the reports you want to keep.

### Oracle Cloud (Ubuntu)

**1. Create the server.** In the Oracle Cloud console create a compute instance with the **Ubuntu 24.04** image
and a shape marked *Always Free-eligible*. Download the SSH key when it is offered. `VM.Standard.A1.Flex` is the
more comfortable choice. `VM.Standard.E2.1.Micro` has only 1 GB of memory.

**2. Copy the project** from PowerShell in this folder. Replace the key path and the address:

```powershell
ssh -i C:\path\to\key.key ubuntu@SERVER_IP "mkdir -p ai-research-agent"
```

```powershell
scp -i C:\path\to\key.key -r backend frontend deploy .streamlit requirements.txt run.py .env.example ubuntu@SERVER_IP:ai-research-agent/
```

**3. Install it.** Connect with `ssh -i C:\path\to\key.key ubuntu@SERVER_IP`, then run on the server:

```bash
sudo apt update && sudo apt install -y python3-venv
cd ~/ai-research-agent
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env && chmod 600 .env
nano .env    # paste your keys, then Ctrl+O, Enter, Ctrl+X
```

**4. Start it, now and after every reboot:**

```bash
sudo cp deploy/ai-research-agent.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ai-research-agent
curl http://127.0.0.1:8000/health
```

Logs: `journalctl -u ai-research-agent -f`

**5. Open it.** For personal use, keep the server closed and connect through SSH. Nothing is exposed to the
internet, and the traffic is encrypted. Run this on your laptop, leave it open, and visit
<http://localhost:8501>. If the app is also running on your laptop, stop it first.

```powershell
ssh -i C:\path\to\key.key -N -L 8501:127.0.0.1:8501 ubuntu@SERVER_IP
```

<details>
<summary>Make it public instead (needs a domain name)</summary>

1. Set `APP_PASSWORD` in `.env`, then run `sudo systemctl restart ai-research-agent`.
2. Point your domain's DNS A record at the server's IP address.
3. In the Oracle console, add ingress rules for TCP ports 80 and 443 to the subnet's security list.
4. Oracle's Ubuntu images also have their own firewall. Open the ports there too:

   ```bash
   sudo iptables -I INPUT 1 -p tcp -m multiport --dports 80,443 -j ACCEPT
   sudo netfilter-persistent save
   ```

5. Install Caddy, which sets up HTTPS by itself:

   ```bash
   sudo apt install -y caddy
   echo 'research.example.com {
       reverse_proxy 127.0.0.1:8501
   }' | sudo tee /etc/caddy/Caddyfile
   sudo systemctl reload caddy
   ```

Leave `FRONTEND_HOST` at its default, so that the app can only be reached through Caddy's HTTPS.

</details>

## Troubleshooting

| Message | What to do |
| --- | --- |
| `GEMINI_API_KEY is not set` | Add it to `.env`, then restart the app |
| Gemini is overloaded | Google is busy. The app already tried two models, so wait a few minutes |
| Gemini rate limit or daily quota | Wait a minute. If it persists, the free daily quota is used up |
| Tavily search limit | Add `TAVILY_API_KEY`, or check your usage at app.tavily.com |
| The Gemini model is not available | Set `GEMINI_MODEL` to a model from <https://ai.google.dev/gemini-api/docs/models> |
| Port 8000 or 8501 already in use | Set `BACKEND_PORT` or `PORT` in `.env` |
