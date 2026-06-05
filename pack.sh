#!/bin/bash

if [ -d "dist" ]; then
    rm -rf dist
fi

mkdir dist

if [ -f "requirements.txt" ]; then
    pip install --target ./deps -r requirements.txt
fi

artifacts=(
    "cn-plugin-granite-embedding.py"
    "requirements.txt"
    "manifest.json" "__init__.py"
    "model"
)

if [ -d "deps" ]; then
    artifacts+=("deps")
fi

zip -r -9 "dist/cn-plugin-granite-embedding.zip" "${artifacts[@]}"
