command -v uv >/dev/null 2>&1 || exit 0

files=$(git ls-files -co --exclude-standard)
for hook in end-of-file-fixer trailing-whitespace mixed-line-ending pycln isort black; do
    uv run --quiet pre-commit run "$hook" --files $files >/dev/null 2>&1
done
true
