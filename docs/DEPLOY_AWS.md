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

## 5. Off-site backups to S3 (IAM role, no keys)

The `backup` service writes a Postgres dump + Qdrant snapshot to `./backups/`
daily. That's on the instance's own disk, so it's lost with the instance. With
`BACKUP_S3_BUCKET` set, every backup is also copied to S3
([`backup/offsite.sh`](../backup/offsite.sh)); a backup only counts as
successful (healthcheck green) once it's there, and one that failed to upload
is retried on the next run.

**No access keys anywhere.** The instance gets an **IAM role**; the AWS CLI in
the container fetches short-lived credentials for it from the instance
metadata service. The role may only *put* objects under one prefix: it can't
list, read, or delete, so even a fully compromised server can't destroy the
backups already in S3. Versioning covers the remaining hole (overwriting a
file under the same name): an overwrite becomes a new version and the old one
stays. Cost: a few MB of storage, i.e. effectively $0.

### a. Bucket (S3 console, same region as the instance)

1. **Create bucket** → General purpose → name e.g. `sourcemind-backups-<your account id>` (names are global).
2. Leave **Block all public access** ON. Set **Bucket Versioning: Enable**. Default encryption (SSE-S3) is fine. Create.
3. Bucket → **Management → Create lifecycle rule**: name `expire-backups`, scope *all objects*, then tick
   - *Expire current versions of objects*: **30** days
   - *Permanently delete noncurrent versions*: **30** days
   - *Delete expired object delete markers or incomplete multipart uploads*: incomplete uploads after **7** days

### b. Policy + role (IAM console)

1. **Policies → Create policy → JSON**, replacing the bucket name:
   ```json
   {
     "Version": "2012-10-17",
     "Statement": [{
       "Sid": "PutBackupsOnly",
       "Effect": "Allow",
       "Action": ["s3:PutObject", "s3:AbortMultipartUpload"],
       "Resource": "arn:aws:s3:::sourcemind-backups-<your account id>/sourcemind/*"
     }]
   }
   ```
   Name it `SourceMindBackupPutOnly`.
2. **Roles → Create role** → Trusted entity *AWS service*, use case **EC2** → attach `SourceMindBackupPutOnly` → name `sourcemind-ec2`.

### c. Attach it to the instance (EC2 console, instance selected)

1. **Actions → Security → Modify IAM role** → `sourcemind-ec2` → Update.
2. **Actions → Instance settings → Modify instance metadata options** → IMDSv2 **Required**, **Metadata response hop limit: 2** → Save.
   The hop limit matters: a container is one network hop further from the
   metadata service than the host, and with the default of 1 the CLI inside
   the container can't get the role's credentials.

### d. Turn it on (on the server)

```bash
cd ~/SourceMind && git pull
nano .env        # set BACKUP_S3_BUCKET=sourcemind-backups-<your account id>
bash deploy/aws/setup.sh                                   # fills BACKUP_S3_REGION, rebuilds
docker compose -f docker-compose.prod.yml exec backup backup.sh   # one backup now
```

It should end with `off-site copy done`, and the files appear in the bucket
under `sourcemind/<timestamp>/`. Then check the role really is put-only (both
must fail with **AccessDenied**):

```bash
docker compose -f docker-compose.prod.yml exec backup aws s3 ls s3://<bucket>/sourcemind/
docker compose -f docker-compose.prod.yml exec backup aws s3 rm s3://<bucket>/sourcemind/<timestamp>/manifest.json
```

**Restoring from S3**: download a `sourcemind/<timestamp>/` folder from the S3
console (you, unlike the server, can read it) into `~/SourceMind/backups/` on
the server, then follow README → Backups → restore.

## 6. Logs in CloudWatch

Every container's output goes to one CloudWatch log group, one stream per
service (`backend`, `worker`, `caddy`, ...). The backend and worker write JSON
lines with `request_id`, `user_id`, `job_id` and `source_id`, so CloudWatch Logs
Insights can filter and group on those fields. Shipping is done by Docker's
`awslogs` driver ([`deploy/aws/cloudwatch.yml`](../deploy/aws/cloudwatch.yml))
with the instance role, no keys; it's non-blocking, so a CloudWatch outage
drops log lines instead of stalling the app. `docker compose logs` keeps
working on the server.

Cost: well inside CloudWatch's free 5 GB/month of ingestion at this app's
volume; 7-day retention keeps storage near zero.

### a. Log group (CloudWatch console, same region)

**CloudWatch → Logs → Log groups → Create log group**: name `/sourcemind`,
**Retention: 1 week** → Create. (Create it yourself, with retention: the
driver isn't allowed to, so logs can never pile up forever by accident.)

### b. Permission (IAM console)

**Policies → Create policy → JSON**, with your region and account id:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Sid": "WriteSourceMindLogs",
    "Effect": "Allow",
    "Action": ["logs:CreateLogStream", "logs:PutLogEvents"],
    "Resource": "arn:aws:logs:ap-south-1:<your account id>:log-group:/sourcemind:*"
  }]
}
```

Name it `SourceMindWriteLogs`. Then **Roles → `sourcemind-ec2` → Add
permissions → Attach policies** → tick `SourceMindWriteLogs` → Add. (Write-only
again: the server can't read or delete its own logs.)

### c. Turn it on (on the server)

```bash
cd ~/SourceMind && git pull
nano .env                  # set CLOUDWATCH_LOG_GROUP=/sourcemind
bash deploy/aws/setup.sh   # fills CLOUDWATCH_REGION, recreates the containers
```

The script prints `Container logs go to CloudWatch log group /sourcemind`.
From then on, always apply changes with `setup.sh`: a hand-typed
`docker compose -f docker-compose.prod.yml up` leaves the overlay out and
switches back to local logs (`ps`, `logs` and `exec` are fine by hand).

**If containers won't start** with `failed to initialize logging driver`
(missing permission, wrong group name or region), go back to local logs:
empty `CLOUDWATCH_LOG_GROUP` in `.env` and re-run `setup.sh`. Then fix the
policy or group and try again.

### d. Use it

**CloudWatch → Logs → Log groups → `/sourcemind`** shows a stream per
service. **Logs Insights** (select `/sourcemind`, paste a query, **Run query**):

Every error in the selected time range:
```
fields @timestamp, @logStream, logger, msg
| filter level = "ERROR"
| sort @timestamp desc
```

Everything one request did (the id is in the response's `X-Request-ID` header):
```
fields @timestamp, @logStream, logger, msg
| filter request_id = "<request id>"
| sort @timestamp asc
```

Slowest API endpoints:
```
filter ispresent(duration_ms)
| stats count(*) as requests, avg(duration_ms) as avg_ms, max(duration_ms) as max_ms by path
| sort avg_ms desc
```

## 7. Continuous deployment (GitHub Actions → SSM)

After CI passes for a push to `main`, [`.github/workflows/deploy.yml`](../.github/workflows/deploy.yml)
deploys exactly that commit to the instance and checks `/health`.

- **No SSH from GitHub.** GitHub's runners have thousands of changing IPs, so
  SSH-based deploys need port 22 open to the world. Instead the workflow asks
  **AWS Systems Manager** to run a command; the SSM agent on the instance
  connects *out* to AWS, so no inbound port is opened.
- **No AWS keys in GitHub.** The workflow signs in with **OIDC**: AWS trusts
  short-lived tokens that GitHub issues for this repo's `production`
  environment, and nothing else.
- **Least privilege.** GitHub's role can run exactly one command document,
  [`SourceMind-Deploy`](../deploy/aws/ssm-deploy-document.json), on exactly
  one instance. Its only parameter is a commit SHA, constrained to 40 hex
  characters, so even a hijacked workflow can't run arbitrary commands.
- If the instance is **stopped**, the deploy is skipped with a notice. After
  starting it, run `setup.sh` by hand as usual (that also updates the code).
- The repo is public, so deploy logs are public: `setup.sh` never prints
  the invite code without a terminal.

All free: SSM Run Command and IAM/OIDC cost nothing.

### a. Let SSM manage the instance

1. IAM → **Roles → `sourcemind-ec2` → Add permissions → Attach policies** →
   tick **`AmazonSSMManagedInstanceCore`** (AWS-managed) → Add.
2. **Systems Manager → Fleet Manager** (same region): within ~5 minutes the
   instance should be listed as a managed node, **Online**. If not, on the
   server: `sudo snap restart amazon-ssm-agent`.

### b. The deploy command document

**Systems Manager → Documents → Create document → Command or Session**:
name **`SourceMind-Deploy`**, content **JSON**, paste
[`deploy/aws/ssm-deploy-document.json`](../deploy/aws/ssm-deploy-document.json) → Create document.

### c. Trust GitHub (IAM → Identity providers → Add provider)

**OpenID Connect**, provider URL `https://token.actions.githubusercontent.com`,
audience `sts.amazonaws.com` → Add provider.

### d. The deploy role

1. **Policies → Create policy → JSON** (your region, account id, instance id):
   ```json
   {
     "Version": "2012-10-17",
     "Statement": [
       {
         "Sid": "RunTheDeployDocumentOnOurInstanceOnly",
         "Effect": "Allow",
         "Action": "ssm:SendCommand",
         "Resource": [
           "arn:aws:ec2:<region>:<account id>:instance/<instance id>",
           "arn:aws:ssm:<region>:<account id>:document/SourceMind-Deploy"
         ]
       },
       {
         "Sid": "ReadResultsAndInstanceState",
         "Effect": "Allow",
         "Action": ["ssm:GetCommandInvocation", "ec2:DescribeInstances"],
         "Resource": "*"
       }
     ]
   }
   ```
   Name it `SourceMindGitHubDeploy`.
2. **Roles → Create role → Custom trust policy**, paste:
   ```json
   {
     "Version": "2012-10-17",
     "Statement": [{
       "Effect": "Allow",
       "Principal": {"Federated": "arn:aws:iam::<account id>:oidc-provider/token.actions.githubusercontent.com"},
       "Action": "sts:AssumeRoleWithWebIdentity",
       "Condition": {
         "StringEquals": {
           "token.actions.githubusercontent.com:aud": "sts.amazonaws.com",
           "token.actions.githubusercontent.com:sub": "repo:<github user>/<repo>:environment:production"
         }
       }
     }]
   }
   ```
   → Next → attach `SourceMindGitHubDeploy` → name **`sourcemind-github-deploy`** → Create role.
   Copy its **ARN** from the role's page.

   **If the Deploy run fails with "Not authorized to perform
   sts:AssumeRoleWithWebIdentity"**, the `sub` doesn't match what GitHub
   sends. Newer repositories get IDs in it, e.g.
   `repo:<user>@<user id>/<repo>@<repo id>:environment:production`, which
   also stops a re-created account or repo with the same name from using the
   role. The workflow's first step, *Show the OIDC claims AWS will check*,
   prints the exact `sub` (decoded claims only, never the token): copy it
   into the trust policy as is.

### e. Tell the workflow (GitHub repo → Settings → Secrets and variables → Actions → **Variables**)

| Name | Value |
|---|---|
| `AWS_DEPLOY_ROLE_ARN` | the role ARN from d |
| `AWS_REGION` | e.g. `ap-south-1` |
| `EC2_INSTANCE_ID` | e.g. `i-0123…` (EC2 → Instances) |

Variables, not secrets: none of these grant access by themselves.

### f. Try it

With the instance running: GitHub → **Actions → Deploy → Run workflow**.
The log shows the SSM command, the tail of `setup.sh`'s output, and the
`/health` answer. From then on every green CI run on `main` deploys itself.

## 8. Tear down

EC2 → Instance state → **Terminate** deletes the instance and its disk, including
all data. Download a backup first if you want one (`./backups/` on the server,
e.g. with `scp`).
