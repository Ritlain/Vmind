import sys

with open("app.py", "r", encoding="utf-8") as f:
    lines = f.readlines()

out = []
unindenting = False

for line in lines:
    if "# ── Main Panel: Chat Area ── #" in line:
        unindenting = True
        out.append(line)
        continue
    
    if unindenting:
        # If the line has at least 8 spaces, strip 4.
        # But wait, what block is `save_sessions` in?
        # `save_sessions` had 16 spaces inside `for msg in active_messages`?
        # No, `save_sessions` was inside `with col_mid:` -> 8 spaces.
        if line.startswith("        "):
            out.append(line[4:])
        elif line.startswith("\t\t"):
            out.append(line[1:])
        else:
            out.append(line)
            
        if "save_sessions(" in line:
            unindenting = False
    else:
        out.append(line)

with open("app.py", "w", encoding="utf-8") as f:
    f.writelines(out)
