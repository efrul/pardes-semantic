#!/usr/bin/env bash
# The comparison of models (harness/Compare.kt), built the first time and run: one search in several packs at once,
# side by side, at http://127.0.0.1:8765/ (README.md, השוואת מודלים).
#
#   compare.sh LIBRARY name=PACK [name=PACK ...] [--port N]
#   compare.sh LIBRARY name=PACK [name=PACK ...] --batch queries.txt out.html [--mode page|meaning|both] [--scope auto|base|all] [--n N] [--words]
#
# LIBRARY is the library's folder (seforim.db, seforim.db.lucene, lexical.db); each PACK a folder holding a pack's
# pardes-model/ and pardes.vec.lucene/ (its pardes-model.zip and pardes.vec.lucene.zip unpacked in it). Built by
# build.sh into OUT (build/compare in this repository) the first time, and again with REBUILD=1; PARDES and JAVA as
# build.sh takes them.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
out="${OUT:-$here/../build/compare}"
JAVA="${JAVA:-java}"
if [ "${REBUILD:-0}" = 1 ] || [ ! -f "$out/classes/CompareKt.class" ]; then
    JAVA="$JAVA" bash "$here/build.sh" "$out"
fi
# The page as it is now, without building again
cp "$here/harness/compare.html" "$out/classes/"
exec "$JAVA" -Xmx3g --add-modules jdk.incubator.vector -cp "$(cat "$out/classpath.txt")" CompareKt "$@"
