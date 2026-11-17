# Project Harness Demo

A demo project for an agent/test harness.

## Setup

1. Copy the env template and add your own keys:
   ```bash
   cp .env.example .env
   ```
2. Fill in `.env`. It is git-ignored and will never be pushed.

## Secrets policy

- Real keys live only in `.env` (or other ignored files such as `*.key`, `*.pem`, `secrets.*`).
- Only `.env.example`, with empty values, is committed.
- Before committing, check with `git status` that no secret file is staged.
