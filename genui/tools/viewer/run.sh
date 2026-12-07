#!/bin/sh
# Uso: sh run.sh [-n 50] [--seed 0]   (PORT=8000 por padrão)
set -e
cd "$(dirname "$0")"
python3 sample.py "$@"
NODE_PATH=../openui/node_modules ../openui/node_modules/.bin/esbuild app.jsx \
  --bundle --minify --jsx=automatic --outfile=dist/app.js --log-level=warning \
  --define:process.env.NODE_ENV='"production"' \
  --loader:.woff=file --loader:.woff2=file --loader:.ttf=file --loader:.svg=file --loader:.png=file
echo "Abra http://localhost:${PORT:-8000}  (Ctrl+C para parar)"
exec python3 -m http.server "${PORT:-8000}" --bind 127.0.0.1
