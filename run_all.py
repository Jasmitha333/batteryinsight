"""Runs exploration, training and explanations in order."""
import subprocess, sys
from pathlib import Path
here = Path(__file__).resolve().parent
for script in ["eda.py", "train.py", "explain.py"]:
    print(f"\n===== {script} =====", flush=True)
    subprocess.run([sys.executable, str(here / script)], cwd=here, check=True)
print("\nAll done. Start the website with:  python -m streamlit run app.py")
