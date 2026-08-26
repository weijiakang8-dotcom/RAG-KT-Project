#!/usr/bin/env bash
# 构建 React 前端（web/ → web/dist），并同步到 runtime 目录执行 npm install/build。
# 说明：node_modules 与构建产物放在 runtime（避免 iCloud 大文件问题）；
#       构建产物 dist 复制回仓库提交，用户 clone 后无需 npm install 即可使用。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUNTIME="${AURADERM_RUNTIME_DIR:-$HOME/auraderm-runtime}"

echo "==> [1/3] 同步 web 源码到 runtime（排除 node_modules/dist）"
mkdir -p "$RUNTIME/web"
rsync -a --delete --exclude node_modules --exclude dist "$ROOT/web/" "$RUNTIME/web/"

echo "==> [2/3] npm install + build（在 runtime 执行）"
cd "$RUNTIME/web"
if [ ! -d node_modules ]; then
  npm install --no-audit --no-fund
fi
npm run build

echo "==> [3/3] 构建产物复制回仓库 web/dist"
mkdir -p "$ROOT/web/dist"
rsync -a --delete "$RUNTIME/web/dist/" "$ROOT/web/dist/"
echo "✅ 构建完成：$ROOT/web/dist（$(du -sh "$ROOT/web/dist" | cut -f1)）"
