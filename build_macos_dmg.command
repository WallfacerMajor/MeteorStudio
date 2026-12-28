#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"
version="${1:-0.1.0}"

./build_macos.command
./create_macos_dmg.command "$version"

