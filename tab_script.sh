for f in $(grep -lP '\t' *.py); do
	expand -i -t 4 "$f" > "$f.tmp" && mv "$f.tmp" "$f"
done
