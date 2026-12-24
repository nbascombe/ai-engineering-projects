# ADR 0009: Deploy through a keyless pipeline that smoke-tests a no-traffic candidate first

- **Status:** Accepted
- **Date:** 2026-12
- **Scope:** `.github/workflows/rag-chatbot-deploy.yml`, the Workload Identity Federation pool and provider, the service accounts `github-deployer` and `tennis-bot-build`, the Artifact Registry cleanup policy. The service being deployed is ADR 0008.

## Context

Deploys were a manual `gcloud` command from my laptop. It uploaded the working folder rather than a reviewed commit, and a broken build went straight to users. Automating it from GitHub Actions meant giving GitHub some way into Google Cloud, and the usual way, a service-account key stored as a GitHub secret, is a long-lived credential to leak and rotate. Any check run on every deploy also had to stay off the free-tier Gemini quota of about 20 calls a day.

## Decision

- **Deploy on every merge to main that changes the app,** or by hand: the workflow runs for `rag_chatbot/**`, `Dockerfile`, `.dockerignore`, `requirements.txt`, `.gcloudignore` or the workflow itself, ignores Markdown, and a `concurrency` group stops two deploys overlapping. It runs the offline `check_validator` first.
- **Sign in with Workload Identity Federation, not a key.** GitHub's short-lived OIDC token is exchanged for 5-minute Google credentials, and nothing secret is stored in GitHub (the provider name and account emails are repository variables). The identity provider accepts only tokens whose repository and owner *numeric IDs* match (names can be re-registered by someone else), from `refs/heads/main`, and from this workflow file.
- **Three service accounts, each with one job.** `github-deployer` deploys (`roles/run.sourceDeveloper` and `roles/serviceusage.serviceUsageConsumer`, and it may act as the other two accounts only). `tennis-bot-build` runs the build with only `roles/run.builder`, instead of the project's default build account, which has far broader roles. `tennis-bot-run` runs the app (ADR 0008).
- **No traffic until the smoke test passes.** The new revision is deployed with `--no-traffic --tag candidate`, which gives it its own URL. The smoke test checks that `/health` is 200, `/` is a 307 to the chat page, the chat page is 200 and a 9 KB POST is 413, so it never calls Gemini. Only then does 100% of traffic move, by revision name, and the live `/health` is checked. If anything fails, the candidate tag is removed and the run summary says whether traffic had moved.
- **Keep the 2 newest images** in Artifact Registry with a cleanup policy.

## Evidence

From `rag_chatbot/README.md` section 14, "Automatic deploys" (December 2026).

- **A merge deploys itself.** The first merge took 220 s from start to live: install 31 s, build and deploy 155 s, smoke test 1 s, traffic move 4 s. The new revision passed all four checks and took 100% of traffic; the live `/health` returned 200.
- **A broken build doesn't take traffic.** The failure drill (`break_smoke_test`) built and deployed a candidate with no traffic, the smoke test got 404 for 93 s, the traffic step was skipped, and the failure step removed the tag. Traffic stayed on the previous revision, and the candidate URL now returns 404.
- **Keyless sign-in works, and each account did its own job.** Both runs signed in with Workload Identity Federation in under 1 s. Cloud Run's audit log shows every change made by `github-deployer`, and both builds ran as `tennis-bot-build`.
- **Docker CI passed on the PR,** including the check that the committed index is byte-for-byte unchanged inside the running containers.
- **Cost:** about £0 a month at this deploy rate. Each deploy uses about 3 of the 2,500 free Cloud Build minutes a month, and two images of about 207 MB each (compressed, as the pipeline pushes them) fit the 0.5 GB Artifact Registry allowance (three would not). Expected, not a measured bill.

## Tradeoffs accepted

- **The deployer's role is broader than a deploy needs.** `roles/run.sourceDeveloper` is Google's documented role for source deploys, but its 278 permissions also allow deleting services and revisions, SSH into instances, and Pub/Sub and Eventarc changes. Google maintains it as gcloud changes, and the identity provider limits its use to one workflow on main.
- **Anyone who can merge to main can read the app's secrets,** by deploying code that runs as `tennis-bot-run`. True of any deployer, and the reason main needs a pull request.
- **The smoke test touches neither Redis nor Gemini.** A bad Redis secret would pass it, because `/health` doesn't check Redis (ADR 0008).
- **No automatic rollback after the traffic move.** If the live check fails afterwards, the job fails and its summary gives the rollback command.
- **Rollback reaches only the newest 2 images,** and a drill or failed deploy takes one of those places.
- **Traffic is pinned to a named revision,** so a manual `gcloud run deploy` takes no traffic unless `--to-latest` is added.
- **The candidate URL is public while the smoke test runs.** It's removed when the test fails, and moves to the next candidate on the next deploy.

## Alternatives considered

| Alternative | Why not (now) |
|---|---|
| **A stored service-account key in GitHub** | A long-lived secret to leak and rotate. Workload Identity Federation gives 5-minute credentials and stores nothing secret in GitHub. |
| **Trust the repository by name** | Names can be re-registered after a deletion; the numeric IDs can't. |
| **Build as the project's default build account** | Far broader roles than a build needs. A dedicated account with `roles/run.builder` does the job. |
| **Deploy straight to 100%** | A broken build reaches users. The drill showed the candidate approach keeps traffic on the previous revision. |
| **A custom role for the deployer** | Tighter than `run.sourceDeveloper`, but I'd have to maintain it as gcloud changes. The next hardening step. |
| **Real-Gemini evals or a real question in the smoke test** | Each deploy would spend free-tier quota (about 20 calls a day) and the demo's daily cap. Real-Gemini evals stay manual. |
| **Automatic rollback after a failed live check** | Not built: the smoke test runs before the traffic move, so a failure after it is unlikely, and I'd rather decide by hand. Reasoning, not measured. |
| **Keep more images** | More rollback targets, but three images would pass the 0.5 GB free allowance. |

## What would change my mind

- **More people merging to main.** The deployer role would move to a custom role, and branch protection would need required reviews.
- **A Redis or Gemini failure getting past the smoke test.** Then `/health` should check Redis, or the smoke test should include one cached question.
- **Frequent rollbacks.** Keeping more images, at a small Artifact Registry cost, would be worth it.
- **A failed live check after a traffic move.** That would justify an automatic rollback step.

## Consequences

- Manual deploys need `--to-latest` or `update-traffic`, because traffic follows revision names now.
- GitHub's access can be revoked by deleting the provider or removing the `roles/iam.workloadIdentityUser` binding from `github-deployer`; the commands, rollback and the failure drill are in `rag_chatbot/README.md`, "Automatic deploys: one-time setup".
- The failure drill (`break_smoke_test`) stays in the workflow, so the no-traffic guarantee can be re-checked at any time.
