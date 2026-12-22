#!/usr/bin/env bash
# One-time (and re-runnable) setup of SourceMind on a fresh Ubuntu 24.04 EC2
# instance. Run it ON the server, as the default `ubuntu` user:
#
#   curl -fsSL https://raw.githubusercontent.com/Ravi-Ratna-66/SourceMind/main/deploy/aws/setup.sh -o setup.sh
#   bash setup.sh
#
# What it does (each step is skipped if already done, so re-running is safe):
#   1. adds a 4 GB swap file (headroom for the image build and model loading)
#   2. installs Docker Engine + the compose plugin from Docker's apt repo
#   3. clones (or updates) the repo into ~/SourceMind
#   4. creates ~/SourceMind/.env from .env.example with generated secrets,
#      production settings, and an HTTPS hostname for this server's public IP
#      (<ip-with-dashes>.sslip.io -- a free DNS name, so Caddy can get a real
#      Let's Encrypt certificate without buying a domain)
#   5. asks for your Groq API key (hidden input) if .env doesn't have one yet
#   6. builds and starts the production stack (docker-compose.prod.yml)
#
# Secrets are generated here and stay in ~/SourceMind/.env on the server
# (chmod 600). Nothing is sent anywhere.
#
# Unattended runs (the GitHub Actions deploy, via SSM -- docs/DEPLOY_AWS.md
# section 7) set SETUP_SKIP_PULL=1, because the caller has already checked
# out the exact commit CI tested. With no terminal attached the script never
# prompts, and never prints the invite code: deploy output ends up in GitHub
# Actions logs, which are public for a public repo.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/Ravi-Ratna-66/SourceMind.git}"
APP_DIR="${APP_DIR:-$HOME/SourceMind}"
COMPOSE="docker compose -f docker-compose.prod.yml"

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

# --- 1. swap ----------------------------------------------------------------
if ! swapon --show | grep -q /swapfile; then
  say "Adding a 4 GB swap file"
  sudo fallocate -l 4G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile >/dev/null
  sudo swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
else
  say "Swap already present"
fi

# --- 2. Docker --------------------------------------------------------------
if ! command -v docker >/dev/null 2>&1; then
  say "Installing Docker Engine"
  sudo apt-get update -qq
  sudo apt-get install -y -qq ca-certificates curl git
  sudo install -m 0755 -d /etc/apt/keyrings
  sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  sudo chmod a+r /etc/apt/keyrings/docker.asc
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
    | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update -qq
  sudo apt-get install -y -qq docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  sudo usermod -aG docker "$USER"
else
  say "Docker already installed"
fi
# The group change only applies to new logins; use sudo for this run.
if docker info >/dev/null 2>&1; then DOCKER_SUDO=""; else DOCKER_SUDO="sudo"; fi

# --- 3. code ----------------------------------------------------------------
if [ -d "$APP_DIR/.git" ] && [ "${SETUP_SKIP_PULL:-0}" = "1" ]; then
  say "Using the checked-out commit $(git -C "$APP_DIR" rev-parse --short HEAD) (SETUP_SKIP_PULL=1)"
elif [ -d "$APP_DIR/.git" ]; then
  say "Updating $APP_DIR"
  git -C "$APP_DIR" pull --ff-only
else
  say "Cloning $REPO_URL into $APP_DIR"
  git clone "$REPO_URL" "$APP_DIR"
fi
cd "$APP_DIR"

# --- 4. .env ----------------------------------------------------------------
set_env() {  # set_env KEY VALUE -- replace the KEY= line (comment included) or append it
  local key="$1" value="$2"
  if grep -qE "^${key}=" .env; then
    # | as the sed delimiter: none of our values contain it
    sed -i -E "s|^${key}=.*|${key}=${value}|" .env
  else
    printf '%s=%s\n' "$key" "$value" >> .env
  fi
}
get_env() { grep -E "^$1=" .env | head -1 | cut -d= -f2- | sed -E 's/[[:space:]]+#.*$//; s/[[:space:]]+$//'; }

# Public IPv4 from the instance metadata service (IMDSv2).
TOKEN=$(curl -fsS -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
PUBLIC_IP=$(curl -fsS -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/public-ipv4)
REGION=$(curl -fsS -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
HOSTNAME_SSLIP="${PUBLIC_IP//./-}.sslip.io"

if [ ! -f .env ]; then
  say "Creating .env with generated secrets"
  cp .env.example .env
  chmod 600 .env
  set_env POSTGRES_PASSWORD "$(openssl rand -hex 24)"
  set_env SECRET_KEY "$(openssl rand -hex 32)"
  INVITE="$(openssl rand -hex 6)"
  set_env SIGNUP_MODE invite
  set_env SIGNUP_INVITE_CODE "$INVITE"
  set_env AUTO_EVAL_AFTER_INGEST false
  set_env WHISPER_MODEL base          # small is slow on 2 vCPUs; base is fine for a demo
  set_env LOG_FORMAT json
  set_env BACKEND_CORS_ORIGINS "https://$HOSTNAME_SSLIP"
  set_env VITE_API_URL ""
else
  say ".env exists -- keeping its secrets"
fi

# The public IP changes after a stop/start (no Elastic IP), so always refresh
# the hostname -- Caddy then fetches a certificate for the new name.
if [ "$(get_env SITE_ADDRESS)" != "$HOSTNAME_SSLIP" ]; then
  set_env SITE_ADDRESS "$HOSTNAME_SSLIP"
  set_env BACKEND_CORS_ORIGINS "https://$HOSTNAME_SSLIP"
fi

# The off-site backup's bucket lives in the instance's region (docs/DEPLOY_AWS.md).
[ -n "$(get_env BACKUP_S3_REGION)" ] || set_env BACKUP_S3_REGION "$REGION"
[ -n "$(get_env CLOUDWATCH_REGION)" ] || set_env CLOUDWATCH_REGION "$REGION"

# --- 5. LLM key ---------------------------------------------------------------
if [ -z "$(get_env GROQ_API_KEY)" ]; then
  [ -t 0 ] || { echo "GROQ_API_KEY is missing from .env -- run this script once by hand to enter it." >&2; exit 1; }
  say "Paste your Groq API key (input is hidden), then press Enter"
  read -rs GROQ_KEY; echo
  [ -n "$GROQ_KEY" ] || { echo "No key given -- re-run this script when you have one." >&2; exit 1; }
  set_env GROQ_API_KEY "$GROQ_KEY"
  unset GROQ_KEY
fi

# --- 6. start ---------------------------------------------------------------
# Container logs to CloudWatch (deploy/aws/cloudwatch.yml) once a log group is
# configured -- docs/DEPLOY_AWS.md, section 6.
if [ -n "$(get_env CLOUDWATCH_LOG_GROUP)" ]; then
  COMPOSE="$COMPOSE -f deploy/aws/cloudwatch.yml"
  say "Container logs go to CloudWatch log group $(get_env CLOUDWATCH_LOG_GROUP)"
fi
say "Building and starting the stack (the first build takes ~10-15 minutes)"
$DOCKER_SUDO $COMPOSE up -d --build

say "Waiting for the backend to become healthy"
healthy=0
for _ in $(seq 1 60); do
  # "(healthy)", not just "healthy": "unhealthy" contains it too.
  if $DOCKER_SUDO $COMPOSE ps backend --format '{{.Status}}' | grep -q '(healthy)'; then healthy=1; break; fi
  sleep 5
done
$DOCKER_SUDO $COMPOSE ps --format 'table {{.Service}}\t{{.Status}}'
if [ "$healthy" != 1 ]; then
  echo "The backend did not become healthy within 5 minutes -- see: $COMPOSE logs backend" >&2
  exit 1
fi

# Decided out here: inside $( ) stdout is always a pipe, so -t 1 would be false.
case "$(get_env SIGNUP_MODE)" in
  open)   INVITE_LINE="Sign-up is open: anyone can register (daily quotas cap the cost)." ;;
  closed) INVITE_LINE="Sign-up is closed: no new accounts." ;;
  *) if [ -t 1 ]; then
       INVITE_LINE="Sign-up is invite-only. Your invite code:   $(get_env SIGNUP_INVITE_CODE)"
     else
       INVITE_LINE="Sign-up is invite-only (the code is in .env; not printed without a terminal)."
     fi ;;
esac

cat <<EOF

SourceMind should now be live at:   https://$HOSTNAME_SSLIP
(the HTTPS certificate is fetched on the first visit; give it a minute)

$INVITE_LINE

Useful commands (run in $APP_DIR):
  $COMPOSE ps                      # status of every service
  $COMPOSE logs -f backend worker  # follow the logs
  bash deploy/aws/setup.sh         # after a stop/start (new IP) or to update
EOF
