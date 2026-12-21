# Deploying SourceMind on AWS (EC2, low cost)

One EC2 instance running the production Docker stack (`docker-compose.prod.yml`):
Caddy (HTTPS) → nginx (app + `/api` proxy) → FastAPI, plus the ingestion
worker, Postgres, Qdrant and the backup service. No domain needed: the server
gets a free hostname from [sslip.io](https://sslip.io) (`13-234-5-6.sslip.io`
resolves to `13.234.5.6`), and Caddy gets a real Let's Encrypt certificate for it.

Built for learning and demos on the AWS Free plan's credits, not for real traffic.

## Cost

| Item | Choice | Notes |
|---|---|---|
| Instance | **m7i-flex.large** (2 vCPU, 8 GB) | Free-tier eligible on accounts created after 15 Jul 2025; billed against credits. ~$0.10/hour. |
| Disk | 30 GiB gp3 | The free-tier maximum. |
| Public IP | auto-assigned | Changes on every stop/start (re-run `setup.sh`, see below). No Elastic IP, which would bill while the instance is stopped. |

Running 24/7 costs about $70/month of credit. **Stop the instance after each
session**: a stopped instance bills only its disk (cents a day). Set a **zero-spend
budget** (Billing → Budgets → template) before launching anything.

## 1. Launch the instance

EC2 → pick your region (top right) → **Launch instance**:

- **Name** `sourcemind` · **AMI** Ubuntu Server 24.04 LTS (64-bit x86) · **Type** m7i-flex.large
- **Key pair**: create one (RSA, `.pem`), keep the file safe, never share it
- **Network**: create a security group allowing **SSH from My IP** only, plus **HTTP** and **HTTPS** from the internet
- **Storage**: 30 GiB gp3

## 2. Connect

From Windows PowerShell (the key must be readable only by you, or `ssh` refuses it):

```powershell
icacls "$env:USERPROFILE\.ssh\sourcemind-key.pem" /inheritance:r /grant:r "$($env:USERNAME):R"
ssh -i "$env:USERPROFILE\.ssh\sourcemind-key.pem" ubuntu@<PUBLIC-IP>
```

Or use **EC2 → Instances → Connect → EC2 Instance Connect** in the browser.

## 3. Install and start

On the server:

```bash
curl -fsSL https://raw.githubusercontent.com/Ravi-Ratna-66/SourceMind/main/deploy/aws/setup.sh -o setup.sh
bash setup.sh
```

[`deploy/aws/setup.sh`](../deploy/aws/setup.sh) adds swap, installs Docker,
clones the repo to `~/SourceMind`, and writes `.env` with generated secrets
(Postgres password, JWT key, an invite code), invite-only sign-up, auto-eval off,
JSON logs and `SITE_ADDRESS=<ip>.sslip.io`. It asks for your **Groq API key**
(hidden input), then builds and starts the stack. The first build takes 10–15 minutes.
At the end it prints the URL and the invite code to register with.

## 4. Day to day

```bash
cd ~/SourceMind
docker compose -f docker-compose.prod.yml ps                  # health of every service
docker compose -f docker-compose.prod.yml logs -f backend worker
docker compose -f docker-compose.prod.yml logs backend | grep <request_id>
free -h; df -h /                                               # memory and disk
```

- **Stop for the day**: EC2 console → Instance state → **Stop** (not Terminate).
- **Start again**: Instance state → Start. The containers come back on their own,
  but the **public IP is new**, so the old hostname no longer points here. SSH to
  the new IP and run `bash ~/SourceMind/deploy/aws/setup.sh`: it keeps your secrets
  and data and only updates the hostname (Caddy fetches a certificate for it).
- **Update to the latest code**: `bash ~/SourceMind/deploy/aws/setup.sh` (it runs `git pull` and rebuilds).

## 5. Tear down

EC2 → Instance state → **Terminate** deletes the instance and its disk, including
all data. Download a backup first if you want one (`./backups/` on the server,
e.g. with `scp`).
