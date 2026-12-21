#!/bin/sh
cd "$(dirname "$0")"
pip install -r backend/requirements.txt && python3 run.py
