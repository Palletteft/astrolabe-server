#!/bin/bash
# 一键运行脚本

set -e

echo "🚀 Starting Astrolabe Server..."

# 检查 uv 是否存在
if ! command -v uv >/dev/null 2>&1; then
  echo "⚠️  uv not found, installing via pip..."
  pip install uv
else
  echo "✅ uv found"
fi

echo "📦 Installing dependencies..."
uv sync

echo "🔧 Starting server..."
uv run python ./main.py
