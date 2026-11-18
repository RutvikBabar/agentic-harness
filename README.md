# Project Harness Demo

> **About:** a private sandbox by Rutvik Babar for trying out a Claude Code harness:
> secrets-safe repo setup, hooks, and an Obsidian-based project memory that carries
> context between sessions.
>
> **Status:** scaffolding only (no application code yet).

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
